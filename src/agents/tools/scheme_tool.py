import json
import logging
import os

import cohere
from dotenv import load_dotenv
from langchain_core.tools import tool

from indexing import load_vectorstores
from retrieval.bm25.retrieval import build_bm25_retriever
from retrieval.hybrid.retrieval import retrieve_hybrid_schemes

logger = logging.getLogger(__name__)

_resources = None

def get_retrieval_resources():
    global _resources

    try:
        if _resources is None:
            load_dotenv()

            api_key = os.getenv("COHERE_API_KEY")
            if not api_key:
                raise ValueError("COHERE_API_KEY is missing.")

            discovery_db, detail_db = load_vectorstores()

            bm25_retriever = build_bm25_retriever(discovery_db)
            cohere_client = cohere.ClientV2(api_key=api_key)

            _resources = (
                discovery_db,
                detail_db,
                bm25_retriever,
                cohere_client,
            )

            logger.info("Retrieval resources initialized.")

        return _resources

    except Exception:
        logger.exception("Retrieval resource initialization failed.")
        raise


def get_detail_db():
    """Return the cached detail vector store."""
    return get_retrieval_resources()[1]


@tool
def search_schemes(query: str) -> str:
    """Search government schemes using hybrid retrieval."""

    try:
        logger.info("Scheme search started | query=%s", query)

        discovery_db, _, bm25_retriever, cohere_client = (
            get_retrieval_resources()
        )

        result = retrieve_hybrid_schemes(
            query=query,
            discovery_db=discovery_db,
            bm25_retriever=bm25_retriever,
            cohere_client=cohere_client,
        )

        profiles = {
            item["scheme_id"]: item["text"]
            for item in result["scheme_profiles"]
        }

        schemes = []

        for item in result["retrieved_schemes"]:
            scheme_id = item["scheme_id"]

            schemes.append({
                "scheme_id": scheme_id,
                "rank": item["rank"],
                "relevance_score": item.get("relevance_score"),
                "rrf_score": item.get("rrf_score"),
                "profile": profiles.get(scheme_id, ""),
            })

        output = {
            "query": query,
            "retrieval_method": result["final_method"],
            "results": schemes,
        }

        logger.info(
            "Scheme search completed | results=%d | method=%s",
            len(schemes),
            result["final_method"],
        )

        return json.dumps(output, ensure_ascii=False, indent=2)

    except Exception:
        logger.exception("Scheme search tool failed.")
        raise