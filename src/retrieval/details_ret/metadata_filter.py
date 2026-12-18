import logging
import time

from langchain_chroma import Chroma

logger = logging.getLogger(__name__)


def retrieve_scheme_details(
    scheme_id: str,
    detail_db: Chroma,
    query: str,
    k: int = 8,
) -> dict:
    """Retrieve the most relevant detail chunks for one selected scheme.

    The metadata filter is mandatory: semantic similarity can rank chunks
    only inside the selected scheme, never across other schemes.
    """

    start_time = time.perf_counter()

    try:
        if not scheme_id or not isinstance(scheme_id, str):
            raise ValueError("A valid scheme_id is required.")

        if not query or not query.strip():
            raise ValueError("A non-empty detail retrieval query is required.")

        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")

        matches = detail_db.similarity_search_with_score(
            query=query.strip(),
            k=k,
            filter={"scheme_id": scheme_id},
        )

        documents = [
            {
                "page_content": document.page_content,
                "metadata": document.metadata or {},
                "distance": float(distance),
            }
            for document, distance in matches
            if document.page_content
        ]

        latency = time.perf_counter() - start_time

        logger.info(
            "Question-specific scheme detail retrieval completed | "
            "scheme_id=%s | query=%s | chunks=%d | k=%d | latency=%.4fs",
            scheme_id,
            query,
            len(documents),
            k,
            latency,
        )

        return {
            "scheme_id": scheme_id,
            "query": query,
            "retrieved_chunks": len(documents),
            "documents": documents,
            "latency": latency,
        }

    except Exception:
        logger.exception(
            "Question-specific scheme detail retrieval failed | scheme_id=%s",
            scheme_id,
        )
        raise
