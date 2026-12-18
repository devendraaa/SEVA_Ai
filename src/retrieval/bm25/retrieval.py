
import json
import logging
import re
import time

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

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


def retrieve_bm25_schemes(
    query: str,
    bm25_retriever: BM25Retriever,
    user_state: str,
    user_category: str | None = None,
    user_occupation: str | None = None,
    k: int = BM25_K,
) -> dict:
    """Retrieve geographically eligible schemes using BM25."""

    start_time = time.perf_counter()

    try:
        if not query or not query.strip():
            raise ValueError("BM25 query cannot be empty.")

        if not user_state or not user_state.strip():
            raise ValueError("User state is required for BM25 retrieval.")

        # Only geographic filtering is applied here.
        # Category and occupation remain relevance context,
        # not strict metadata eligibility filters.
        filtered_documents = [
            doc
            for doc in bm25_retriever.docs
            if _matches_geography(
                metadata=doc.metadata,
                user_state=user_state,
            )
        ]

        if not filtered_documents:
            logger.warning(
                "BM25 found no geographically eligible documents | "
                "state=%s | indexed_documents=%d",
                user_state,
                len(bm25_retriever.docs),
            )

            return {
                "query": query,
                "retrieved_chunks": 0,
                "retrieved_schemes": [],
                "latency": time.perf_counter() - start_time,
            }

        profile_retriever = BM25Retriever.from_documents(
            filtered_documents,
            k=min(k, len(filtered_documents)),
            preprocess_func=bm25_tokenize,
        )

        results = profile_retriever.invoke(query)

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
            "occupation_context=%s | indexed=%d | geographically_filtered=%d | "
            "retrieved_chunks=%d | schemes=%d | latency=%.4fs",
            user_state,
            user_category,
            user_occupation,
            len(bm25_retriever.docs),
            len(filtered_documents),
            len(results),
            len(retrieved_schemes),
            latency,
        )

        return {
            "query": query,
            "retrieved_chunks": len(results),
            "retrieved_schemes": retrieved_schemes,
            "latency": latency,
        }

    except Exception:
        logger.exception(
            "BM25 retrieval failed | query=%s",
            query,
        )
        raise
