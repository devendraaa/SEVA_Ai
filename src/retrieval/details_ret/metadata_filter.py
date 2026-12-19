import logging
import re
import time

from langchain_chroma import Chroma

logger = logging.getLogger(__name__)


# Discovery and detail data are stored in separate Chroma collections.
FIELD_ROUTING = {
    "benefits": re.compile(
        r"\b(benefit|benefits|stipend|amount|financial|assistance|"
        r"money|fund|grant|subsidy|scholarship|how much|pay|payment)\b",
        re.IGNORECASE,
    ),
    "eligibility": re.compile(
        r"\b(eligib\w*|qualif\w*|criteria|who can|who is eligible|"
        r"caste|category|income limit|age limit)\b",
        re.IGNORECASE,
    ),
    "exclusions": re.compile(
        r"\b(exclu\w*|not eligible|cannot apply|ineligible)\b",
        re.IGNORECASE,
    ),
    "documents_required": re.compile(
        r"\b(document|documents|paper|papers|certificate|proof|"
        r"required document)\b",
        re.IGNORECASE,
    ),
    "application_process": re.compile(
        r"\b(apply|application|process|procedure|how to|where to apply|"
        r"application steps)\b",
        re.IGNORECASE,
    ),
    "overview": re.compile(
        r"\b(overview|about|purpose|objective|what is|tell me about)\b",
        re.IGNORECASE,
    ),
}


def _primary_collection(query: str) -> str:
    """Return the collection containing the field most relevant to a query."""
    for field, pattern in FIELD_ROUTING.items():
        if pattern.search(query):
            return (
                "detail"
                if field in {"documents_required", "application_process"}
                else "discovery"
            )
    return "discovery"


def _search_collection(
    db: Chroma,
    scheme_id: str,
    query: str,
    k: int,
    collection_name: str,
) -> list[dict]:
    """Search one collection, always constrained to the selected scheme."""
    matches = db.similarity_search_with_score(
        query=query,
        k=k,
        filter={"scheme_id": scheme_id},
    )

    documents = []
    for document, distance in matches:
        if not document.page_content:
            continue
        documents.append({
            "page_content": document.page_content,
            "metadata": document.metadata or {},
            "distance": float(distance),
            "collection": collection_name,
        })
    return documents


def retrieve_scheme_details(
    scheme_id: str,
    detail_db: Chroma,
    query: str,
    k: int = 8,
    discovery_db: Chroma | None = None,
) -> dict:
    """Retrieve selected-scheme evidence from the correct Chroma collections.

    Discovery contains overview, benefits, eligibility, beneficiaries and
    exclusions. Detail contains documents, application process and FAQs.
    Every search is restricted by scheme_id.
    """
    start_time = time.perf_counter()

    try:
        if not scheme_id or not isinstance(scheme_id, str):
            raise ValueError("A valid scheme_id is required.")
        if not query or not query.strip():
            raise ValueError("A non-empty detail retrieval query is required.")
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")
        if discovery_db is None:
            raise ValueError(
                "discovery_db is required to retrieve complete scheme details."
            )

        clean_query = query.strip()
        primary = _primary_collection(clean_query)
        secondary = "detail" if primary == "discovery" else "discovery"
        databases = {"discovery": discovery_db, "detail": detail_db}

        # Most results come from the collection that owns the requested field.
        secondary_k = max(2, k // 3)
        primary_documents = _search_collection(
            databases[primary], scheme_id, clean_query, k, primary
        )
        secondary_documents = _search_collection(
            databases[secondary], scheme_id, clean_query, secondary_k, secondary
        )

        # Keep primary evidence first and append supplementary context.
        documents = []
        seen = set()
        for document in primary_documents + secondary_documents:
            metadata = document["metadata"]
            identity = (
                metadata.get("child_id")
                or metadata.get("chunk_id")
                or document["page_content"]
            )
            if identity in seen:
                continue
            seen.add(identity)
            documents.append(document)

        latency = time.perf_counter() - start_time
        source_counts = {}
        for document in documents:
            metadata = document["metadata"]
            source_field = (
                metadata.get("source_field")
                or metadata.get("child_type")
                or metadata.get("section")
                or "unknown"
            )
            source_counts[source_field] = source_counts.get(source_field, 0) + 1

        logger.info(
            "Selected scheme retrieval completed | scheme_id=%s | "
            "primary_collection=%s | primary_chunks=%d | "
            "supplementary_chunks=%d | total_chunks=%d | "
            "source_fields=%s | latency=%.4fs",
            scheme_id,
            primary,
            len(primary_documents),
            len(secondary_documents),
            len(documents),
            source_counts,
            latency,
        )

        return {
            "scheme_id": scheme_id,
            "query": clean_query,
            "primary_collection": primary,
            "retrieved_chunks": len(documents),
            "source_field_counts": source_counts,
            "documents": documents,
            "latency": latency,
        }

    except Exception:
        logger.exception(
            "Question-specific scheme detail retrieval failed | scheme_id=%s",
            scheme_id,
        )
        raise
