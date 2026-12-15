import logging
import re
import time

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from retrieval.metadata_filter import build_scheme_metadata_filter

logger = logging.getLogger(__name__)

BM25_K = 100


def bm25_tokenize(text: str) -> list[str]:
    """Tokenize text for BM25."""
    return re.findall(r"\w+", text.lower())


def build_bm25_retriever(discovery_db, metadata_filter: dict) -> BM25Retriever:
    """Build BM25 from the same metadata-filtered Chroma documents as Dense."""

    data = discovery_db.get(
        # where=metadata_filter,
        include=["documents", "metadatas"],
    )

    documents = [
        Document(page_content=content, metadata=metadata or {})
        for content, metadata in zip(
            data["documents"],
            data["metadatas"],
        )
        if content and metadata
    ]

    if not documents:
        raise ValueError("No overview documents matched the metadata filter.")

    return BM25Retriever.from_documents(
        documents,
        k=min(BM25_K, len(documents)),
        preprocess_func=bm25_tokenize,
    )


def retrieve_bm25_schemes(
    query: str,
    discovery_db,
    user_state: str,
    user_category: str | None = None,
) -> dict:
    """Retrieve schemes from the same eligible overview set used by Dense."""

    start_time = time.perf_counter()

    try:
        metadata_filter = build_scheme_metadata_filter(
            user_state=user_state,
            user_category=user_category,
            query=query,
        )
        bm25_retriever = build_bm25_retriever(
            discovery_db=discovery_db,
            metadata_filter=metadata_filter,
        )
        results = bm25_retriever.invoke(query)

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
            "BM25 retrieval completed | state=%s | category=%s | chunks=%d | schemes=%d | latency=%.4fs",
            user_state,
            user_category,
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
