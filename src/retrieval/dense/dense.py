
import logging
import time

from langchain_chroma import Chroma
from retrieval.metadata_filter import build_scheme_metadata_filter

logger = logging.getLogger(__name__)

RETRIEVAL_K = 30


def retrieve_dense_schemes(
    query: str,
    discovery_db: Chroma,
    user_state: str,
    user_category: str | None = None,
    user_occupation: str | None = None,
    k: int = RETRIEVAL_K,
) -> dict:
    """Retrieve profile-filtered schemes using dense search."""

    start_time = time.perf_counter()

    try:
        metadata_filter = build_scheme_metadata_filter(
            user_state=user_state,
            user_category=user_category,
            user_occupation=user_occupation,
            query=query,
        )

        results = discovery_db.similarity_search_with_score(
            query=query,
            k=k,
            filter=metadata_filter,
        )

        ranked_schemes = []
        seen_scheme_ids = set()

        for chunk_rank, (doc, score) in enumerate(results, start=1):
            scheme_id = doc.metadata.get("scheme_id")

            if scheme_id and scheme_id not in seen_scheme_ids:
                seen_scheme_ids.add(scheme_id)

                ranked_schemes.append({
                    "scheme_id": scheme_id,
                    "rank": len(ranked_schemes) + 1,
                    "chunk_rank": chunk_rank,
                    "distance": float(score),
                    "section": doc.metadata.get("child_type"),
                })

        latency = time.perf_counter() - start_time

        logger.info(
            "Dense retrieval completed | state=%s | category=%s | "
            "occupation=%s | chunks=%d | schemes=%d | latency=%.4fs",
            user_state,
            user_category,
            user_occupation,
            len(results),
            len(ranked_schemes),
            latency,
        )

        return {
            "query": query,
            "retrieved_chunks": len(results),
            "retrieved_schemes": ranked_schemes,
            "latency": latency,
        }

    except Exception:
        logger.exception("Dense retrieval failed | query=%s", query)
        raise
