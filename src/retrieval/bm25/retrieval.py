
import json
import logging
import re
import time

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from collections import OrderedDict
from copy import copy
from threading import RLock



logger = logging.getLogger(__name__)

BM25_K = 100

def bm25_tokenize(text: str) -> list[str]:
    """Tokenize text for BM25."""
    return re.findall(r"\w+", text.lower())

def build_bm25_retriever(discovery_db) -> BM25Retriever:
    """Build BM25 once from the complete Discovery collection."""

    start_time = time.perf_counter()

    try:
        data = discovery_db.get(
            include=["documents", "metadatas"],
        )

        documents = [
            Document(
                page_content=content,
                metadata=metadata or {},
            )
            for content, metadata in zip(
                data["documents"],
                data["metadatas"],
            )
            if content
        ]

        if not documents:
            raise ValueError(
                "Discovery collection contains no documents."
            )

        retriever = BM25Retriever.from_documents(
            documents,
            k=min(BM25_K, len(documents)),
            preprocess_func=bm25_tokenize,
        )

        logger.info(
            "BM25 index built | documents=%d | latency=%.4fs",
            len(documents),
            time.perf_counter() - start_time,
        )

        return retriever

    except Exception:
        logger.exception("BM25 index initialization failed.")
        raise

def _normalize_states(value) -> list[str]:
    """Normalize Chroma state metadata into a list."""

    if isinstance(value, list):
        return [str(item).strip() for item in value]

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        try:
            parsed = json.loads(value)

            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed]

        except json.JSONDecodeError:
            pass

        return [value]

    return []

def _matches_geography(
    metadata: dict,
    user_state: str,
) -> bool:
    """Allow Central schemes and schemes from the user's state."""

    level = str(metadata.get("level") or "").strip().lower()

    if level == "central":
        return True

    if level != "state":
        return False

    states = _normalize_states(metadata.get("states"))

    return any(
        state.casefold() == user_state.strip().casefold()
        for state in states
    )

STATE_BM25_CACHE_SIZE = 8

_state_bm25_cache = OrderedDict()
_state_bm25_lock = RLock()

def get_state_bm25_retriever(
    bm25_retriever: BM25Retriever,
    user_state: str,
) -> tuple[BM25Retriever, float]:

    state = user_state.strip().casefold()
    cache_key = (id(bm25_retriever), state)

    with _state_bm25_lock:
        if cache_key in _state_bm25_cache:
            _state_bm25_cache.move_to_end(cache_key)
            return _state_bm25_cache[cache_key], 0.0

        start_time = time.perf_counter()

        filtered_docs = [
            doc
            for doc in bm25_retriever.docs
            if _matches_geography(doc.metadata, user_state)
        ]

        if not filtered_docs:
            raise ValueError(f"No BM25 documents found for state: {user_state}")

        index = BM25Retriever.from_documents(
            filtered_docs,
            k=len(filtered_docs),
            preprocess_func=bm25_tokenize,
        )

        build_ms = (time.perf_counter() - start_time) * 1000

        _state_bm25_cache[cache_key] = index

        if len(_state_bm25_cache) > STATE_BM25_CACHE_SIZE:
            _state_bm25_cache.popitem(last=False)

        logger.info(
            "Built BM25 index for state=%s | documents=%d | build_ms=%.2f",
            user_state,
            len(filtered_docs),
            build_ms,
        )

        return index, build_ms

def retrieve_bm25_schemes(
    query: str,
    bm25_retriever: BM25Retriever,
    user_state: str,
    user_category: str | None = None,
    user_occupation: str | None = None,
    k: int = BM25_K,
) -> dict:
    """Retrieve geographically eligible schemes using cached state BM25 index."""

    start_time = time.perf_counter()

    try:
        if not query or not query.strip():
            raise ValueError("BM25 query cannot be empty.")

        if not user_state or not user_state.strip():
            raise ValueError("User state is required for BM25 retrieval.")

        if k <= 0:
            raise ValueError("BM25 k must be greater than zero.")

        # Get cached state-specific index.
        profile_retriever, build_ms = get_state_bm25_retriever(
            bm25_retriever=bm25_retriever,
            user_state=user_state,
        )

        # Copy prevents concurrent requests from modifying shared k.
        request_retriever = copy(profile_retriever)
        request_retriever.k = min(k, len(request_retriever.docs))

        # Execute BM25 query.
        results = request_retriever.invoke(query)

        # Deduplicate chunks by scheme_id.
        retrieved_schemes = []
        seen_scheme_ids = set()

        for chunk_rank, doc in enumerate(results, start=1):
            scheme_id = doc.metadata.get("scheme_id")

            if scheme_id and scheme_id not in seen_scheme_ids:
                seen_scheme_ids.add(scheme_id)

                retrieved_schemes.append({
                    "scheme_id": scheme_id,
                    "rank": len(retrieved_schemes) + 1,
                    "chunk_rank": chunk_rank,
                    "section": doc.metadata.get("child_type"),
                })

        latency = time.perf_counter() - start_time

        logger.info(
            "BM25 retrieval completed | state=%s | category_context=%s | "
            "occupation_context=%s | indexed=%d | retrieved_chunks=%d | "
            "schemes=%d | build_ms=%.2f | latency=%.4fs",
            user_state,
            user_category,
            user_occupation,
            len(profile_retriever.docs),
            len(results),
            len(retrieved_schemes),
            build_ms,
            latency,
        )

        return {
            "query": query,
            "retrieved_chunks": len(results),
            "retrieved_schemes": retrieved_schemes,
            "latency": latency,
            "index_build_ms": build_ms,
        }

    except Exception:
        logger.exception(
            "BM25 retrieval failed | query=%s",
            query,
        )
        raise
