import json
import logging
import os
from pathlib import Path
from datetime import datetime, timedelta, timezone
from unittest import result
from langchain_chroma import Chroma
import cohere
from dotenv import load_dotenv
from langchain_core.tools import tool
import uuid
from indexing.stores.chroma_store import load_vectorstores
from retrieval.hybrid.retrieval import retrieve_hybrid_schemes
from retrieval.bm25.retrieval import build_bm25_retriever
from observability.tracing import trace_span

logger = logging.getLogger(__name__)

_resources = None

_verified_updates_db = None

def get_retrieval_resources():
    global _resources

    try:
        if _resources is None:
            load_dotenv()

            api_key = os.getenv("COHERE_API_KEY")
            if not api_key:
                raise ValueError("COHERE_API_KEY is missing.")

            discovery_db, detail_db = load_vectorstores()

            logger.info("Building BM25 index from Discovery collection...")
            bm25_retriever = build_bm25_retriever(discovery_db)

            cohere_client = cohere.ClientV2(api_key=api_key)

            _resources = (
                discovery_db,
                detail_db,
                bm25_retriever,
                cohere_client,
            )

            logger.info(
                "Retrieval resources initialized | "
                "BM25 documents=%d",
                len(bm25_retriever.docs),
            )

        return _resources

    except Exception:
        logger.exception("Retrieval resource initialization failed.")
        raise

def get_detail_db():
    """Return the cached detail vector store."""
    return get_retrieval_resources()[1]

def get_discovery_db():
    """Return the cached discovery vector store."""
    return get_retrieval_resources()[0]

def get_verified_updates_db():
    """Return the cached verified scheme updates collection."""
    global _verified_updates_db

    try:
        if _verified_updates_db is None:
            detail_db = get_detail_db()

            if detail_db is None:
                raise RuntimeError("Detail vector store is unavailable.")

            project_root = Path(__file__).resolve().parents[3]

            persist_dir = (
                project_root
                / "artifacts"
                / "indexing"
                / "vectorstores"
                / "verified_updates"
            )

            persist_dir.mkdir(parents=True, exist_ok=True)

            _verified_updates_db = Chroma(
                collection_name="seva_verified_updates_v1",
                persist_directory=str(persist_dir),
                embedding_function=detail_db._embedding_function,
            )

            logger.info(
                "Verified updates collection initialized | path=%s",
                persist_dir,
            )

        return _verified_updates_db

    except Exception:
        logger.exception(
            "Failed to initialize verified updates collection."
        )
        raise

def get_scheme_verification(scheme_id: str) -> dict:
    """Check whether a complete 30-day verification snapshot is valid."""
    try:
        if not scheme_id or not isinstance(scheme_id, str):
            raise ValueError("A valid scheme_id is required.")

        db = get_verified_updates_db()
        record_id = f"{scheme_id}__verification"

        result = db.get(
            ids=[record_id],
            include=["metadatas"],
        )

        if not result.get("ids"):
            logger.info(
                "No verification snapshot found | scheme_id=%s",
                scheme_id,
            )
            return {
                "exists": False,
                "valid": False,
            }

        metadata = result["metadatas"][0] or {}
        expires_at_text = metadata.get("expires_at")

        if not expires_at_text:
            logger.warning(
                "Snapshot expiry is missing | scheme_id=%s",
                scheme_id,
            )
            return {
                "exists": True,
                "valid": False,
                "metadata": metadata,
            }

        expires_at = datetime.fromisoformat(expires_at_text)

        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(
                tzinfo=timezone.utc
            )

        snapshot_status = metadata.get("snapshot_status")

        # Only complete verified snapshots can be used as cache hits.
        is_valid = (
            snapshot_status == "verified"
            and datetime.now(timezone.utc) < expires_at
        )

        logger.info(
            "Verification snapshot checked | scheme_id=%s | "
            "status=%s | valid=%s",
            scheme_id,
            snapshot_status,
            is_valid,
        )

        return {
            "exists": True,
            "valid": is_valid,
            "metadata": metadata,
        }

    except Exception:
        logger.exception(
            "Failed to check scheme verification | scheme_id=%s",
            scheme_id,
        )
        raise

def upsert_verified_scheme_facts(
    scheme_id: str,
    facts: list[dict],
    snapshot_status: str = "verified",
) -> None:
    """Store verified scheme facts and their 30-day snapshot."""

    try:
        if not scheme_id or not isinstance(scheme_id, str):
            raise ValueError("A valid scheme_id is required.")

        if not isinstance(facts, list) or not facts:
            raise ValueError(
                "Cannot save an empty or invalid verification snapshot."
            )

        if snapshot_status not in ("verified", "partial_verified"):
            raise ValueError(f"Invalid snapshot status: {snapshot_status}")

        verified_at = datetime.now(timezone.utc)
        expiry_days = 30 if snapshot_status == "verified" else 7
        expires_at = verified_at + timedelta(days=expiry_days)

        snapshot_id = (
            f"{scheme_id}_{verified_at.strftime('%Y%m%d%H%M%S')}"
        )

        ids = []
        documents = []
        metadatas = []
        seen_fields = set()

        for fact in facts:
            if not isinstance(fact, dict):
                raise ValueError("Each fact must be a dictionary.")

            field = fact.get("field")
            value = fact.get("value")

            if not isinstance(field, str) or not field.strip():
                raise ValueError("Every fact must contain a valid field.")

            if value is None:
                raise ValueError(
                    f"Verified value is missing for field: {field}"
                )

            field = field.strip()

            if field in seen_fields:
                raise ValueError(
                    f"Duplicate fact field found: {field}"
                )

            seen_fields.add(field)

            value_text = (
                value if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False)
            )

            updated = str(fact.get("updated", "No"))

            if updated not in ("Yes", "No"):
                raise ValueError(
                    f"Invalid updated value for field {field}: {updated}"
                )

            ids.append(f"{scheme_id}__{field}")
            documents.append(f"{field}: {value_text}")

            metadata = {
                "scheme_id": scheme_id,
                "record_type": "fact",
                "snapshot_id": snapshot_id,
                "field": field,
                "original_value": str(
                    fact.get("original_value", "not_available")
                ),
                "verified_value": value_text,
                "updated": updated,
                "verification_status": "verified",
                "verified_at": verified_at.isoformat(),
                "expires_at": expires_at.isoformat(),
            }

            for key in (
                "source_url",
                "evidence_quote",
                "effective_date",
            ):
                if fact.get(key) is not None:
                    metadata[key] = str(fact[key])

            metadatas.append(metadata)

        # Add the parent snapshot only after validating all facts.
        ids.append(f"{scheme_id}__verification")

        documents.append(
            f"Complete verified snapshot for scheme {scheme_id}"
        )

        metadatas.append({
            "scheme_id": scheme_id,
            "record_type": "snapshot",
            "snapshot_id": snapshot_id,
            "snapshot_status": snapshot_status,
            "verified_at": verified_at.isoformat(),
            "expires_at": expires_at.isoformat(),
            "verification_period_days": expiry_days,
            "facts_count": len(facts),
        })

        db = get_verified_updates_db()

        # Store facts and parent snapshot in one upsert operation.
        db.add_texts(
            texts=documents,
            metadatas=metadatas,
            ids=ids,
        )

        logger.info(
            "Verified scheme snapshot stored successfully | "
            "scheme_id=%s | snapshot_id=%s | facts=%d",
            scheme_id,
            snapshot_id,
            len(facts),
        )

    except ValueError:
        logger.exception(
            "Invalid verified scheme facts | scheme_id=%s",
            scheme_id,
        )
        raise

    except Exception:
        logger.exception(
            "Failed to store verified scheme snapshot | scheme_id=%s",
            scheme_id,
        )
        raise

def extract_scheme_overview(profile: str) -> str:
    """Extract overview or brief description from a scheme profile."""
    try:
        lines = profile.splitlines()

        for section in ("overview", "brief_description"):
            for index, line in enumerate(lines):
                if line.strip().lower() == f"section: {section}":
                    content = []

                    for next_line in lines[index + 1:]:
                        if next_line.strip().lower().startswith("section:"):
                            break
                        content.append(next_line)

                    return "\n".join(content).strip()

        return ""

    except Exception:
        logger.exception("Scheme overview extraction failed.")
        return ""

@tool
def search_schemes(
    query: str,
    user_state: str,
    user_category: str = "",
    user_occupation: str = "",
) -> str:
    """Search schemes using geographic hybrid retrieval."""

    try:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not user_state or not user_state.strip():
            raise ValueError("User state is required.")

        logger.info(
            "Scheme search started | state=%s | query=%s",
            user_state,
            query,
        )

        discovery_db, _, bm25_retriever, cohere_client = (
            get_retrieval_resources()
        )

        with trace_span(
            name="scheme-search",
            input_data={
                "query": query,
                "user_state": user_state,
                "category_filter": None,
                "occupation_filter": None,
            },
            metadata={"retrieval_method": "hybrid"},
        ) as span:

            try:
                result = retrieve_hybrid_schemes(
                    query=query,
                    user_state=user_state,
                    discovery_db=discovery_db,
                    bm25_retriever=bm25_retriever,
                    cohere_client=cohere_client,
                    user_category=user_category or None,
                    user_occupation=user_occupation or None,
                )

                profile_map = {
                    item["scheme_id"]: item
                    for item in result["scheme_profiles"]
                }

                schemes = []

                for item in result["retrieved_schemes"]:
                    scheme_id = item["scheme_id"]
                    profile_data = profile_map.get(scheme_id, {})
                    profile = profile_data.get("text", "")

                    scheme_name = (
                        profile.splitlines()[0]
                        .replace("Scheme:", "")
                        .strip()
                        if profile else ""
                    )

                    schemes.append({
                        "scheme_id": scheme_id,
                        "scheme_name": scheme_name,
                        "overview": extract_scheme_overview(profile),
                        "rank": item["rank"],
                        "relevance_score": item.get("relevance_score"),
                        "rrf_score": item.get("rrf_score"),
                        "profile": profile,
                        "application_urls": profile_data.get(
                            "application_urls", []
                        ),
                    })

                output = {
                    "query": query,
                    "user_state": user_state,
                    "retrieval_method": result["final_method"],
                    "results": schemes,
                }

                if span:
                    span.update(output={
                        "candidate_count": len(schemes),
                        "scheme_ids": [
                            item["scheme_id"] for item in schemes
                        ],
                        "retrieval_method": result["final_method"],
                    })

                logger.info(
                    "Scheme search completed | state=%s | "
                    "candidates=%d | method=%s",
                    user_state,
                    len(schemes),
                    result["final_method"],
                )

                return json.dumps(output, ensure_ascii=False)

            except Exception as exc:
                if span:
                    span.update(output={
                        "status": "failed",
                        "error": str(exc),
                    })
                raise

    except Exception:
        logger.exception(
            "Scheme search tool failed | state=%s | query=%s",
            user_state,
            query,
        )
        raise