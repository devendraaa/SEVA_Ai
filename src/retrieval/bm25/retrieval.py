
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
        raise ValueError("Discovery collection contains no documents.")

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


def _matches_profile(
    metadata: dict,
    user_state: str,
    user_category: str | None = None,
    user_occupation: str | None = None,
) -> bool:
    """Check whether a document matches the user's compact metadata."""

    level = metadata.get("level")

    # Geographic eligibility: Central + user's State
    geographic_match = (
        level == "Central"
        or (
            level == "State"
            and user_state in (metadata.get("states") or [])
        )
    )

    if not geographic_match:
        return False

    # Social category eligibility
    if user_category:
        categories = metadata.get("social_categories") or []

        if user_category.upper() not in categories:
            return False

    # Occupation eligibility
    if user_occupation:
        occupations = metadata.get("occupation") or []

        if user_occupation.lower() not in occupations:
            return False

    return True


def retrieve_bm25_schemes(
    query: str,
    bm25_retriever: BM25Retriever,
    user_state: str,
    user_category: str | None = None,
    user_occupation: str | None = None,
    k: int = BM25_K,
) -> dict:
    """Retrieve profile-filtered schemes from the BM25 index."""

    start_time = time.perf_counter()

    try:
        if not user_state or not user_state.strip():
            raise ValueError("user_state is required for BM25 retrieval.")

        # Filter the already indexed documents for this user profile.
        filtered_documents = [
            doc
            for doc in bm25_retriever.docs
            if _matches_profile(
                metadata=doc.metadata,
                user_state=user_state.strip(),
                user_category=user_category,
                user_occupation=user_occupation,
            )
        ]

        if not filtered_documents:
            logger.info(
                "BM25 retrieval found no profile matches | "
                "state=%s | category=%s | occupation=%s",
                user_state,
                user_category,
                user_occupation,
            )

            return {
                "query": query,
                "retrieved_chunks": 0,
                "retrieved_schemes": [],
                "latency": time.perf_counter() - start_time,
            }

        # Create a temporary profile-specific retriever.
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
            "BM25 retrieval completed | state=%s | category=%s | "
            "occupation=%s | filtered_chunks=%d | retrieved_chunks=%d | "
            "schemes=%d | latency=%.4fs",
            user_state,
            user_category,
            user_occupation,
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
        logger.exception("BM25 retrieval failed | query=%s", query)
        raise
