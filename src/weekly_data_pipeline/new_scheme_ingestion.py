
import json
import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from indexing import load_vectorstores

logger = logging.getLogger(__name__)

BATCH_SIZE = 500

DISCOVERY_FIELDS = {
    "overview": "brief_description",
    "benefits": "benefits",
    "beneficiaries": "target_beneficiaries",
    "eligibility": "eligibility",
    "exclusions": "exclusions",
}


def _load_json(path: str | Path) -> Any:
    try:
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")

        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except json.JSONDecodeError as exc:
        logger.exception("Invalid JSON in file: %s", path)
        raise ValueError(f"Invalid JSON file: {path}") from exc

    except (OSError, ValueError):
        logger.exception("Unable to load JSON file: %s", path)
        raise

    except Exception:
        logger.exception("Unexpected error while reading: %s", path)
        raise


def _normalize_id(value: Any) -> str | None:
    if value is None:
        return None

    value = str(value).strip()
    return value or None


def _load_old_scheme_ids(old_dataset_path: str | Path) -> set[str]:
    try:
        old_data = _load_json(old_dataset_path)

        if isinstance(old_data, dict):
            old_data = old_data.get(
                "schemes",
                old_data.get("data", [])
            )

        if not isinstance(old_data, list):
            raise ValueError(
                "Old dataset must contain a list of schemes."
            )

        old_ids = set()

        for scheme in old_data:
            if not isinstance(scheme, dict):
                continue

            scheme_id = scheme.get("scheme_id")

            if scheme_id is not None:
                old_ids.add(str(scheme_id).strip())

        logger.info("Loaded %d existing scheme IDs.", len(old_ids))

        return old_ids

    except Exception:
        logger.exception("Failed to load existing scheme IDs.")
        raise


def _extract_new_schemes(
    comparison_report_path: str | Path,
    old_scheme_ids: set[str]
) -> list[dict]:

    try:
        report = _load_json(comparison_report_path)

        # Support both verified scheme lists and comparison reports.
        if isinstance(report, list):
            candidates = report

        elif isinstance(report, dict):
            candidates = report.get("added", [])

            if not isinstance(candidates, list):
                raise ValueError(
                    "Comparison report 'added' field must be a list."
                )

        else:
            raise ValueError(
                "Input must be a list of verified schemes "
                "or a comparison report containing 'added'."
            )

        verified_schemes = []
        seen_ids = set()

        for candidate in candidates:
            try:
                if not isinstance(candidate, dict):
                    logger.warning("Skipping invalid scheme record.")
                    continue

                # Comparison reports may contain nested new_record.
                scheme = candidate.get("new_record", candidate)

                if not isinstance(scheme, dict):
                    logger.warning("Skipping invalid new_record.")
                    continue

                scheme_id = (
                    candidate.get("scheme_id")
                    or scheme.get("scheme_id")
                )

                if scheme_id is None or not str(scheme_id).strip():
                    logger.warning("Skipping scheme with missing scheme_id.")
                    continue

                scheme_id = str(scheme_id).strip()

                # Never ingest IDs already present in old dataset.
                if scheme_id in old_scheme_ids:
                    logger.warning(
                        "Skipping existing scheme: %s", scheme_id
                    )
                    continue

                # Prevent duplicate IDs within this input.
                if scheme_id in seen_ids:
                    logger.warning(
                        "Skipping duplicate scheme: %s", scheme_id
                    )
                    continue

                scheme["scheme_id"] = scheme_id

                verified_schemes.append(scheme)
                seen_ids.add(scheme_id)

            except Exception:
                logger.exception(
                    "Failed to validate one scheme. Skipping it."
                )
                continue

        logger.info(
            "Successfully verified %d new schemes from %d records.",
            len(verified_schemes),
            len(candidates)
        )

        return verified_schemes

    except Exception:
        logger.exception("Failed to extract new schemes.")
        raise


def _make_metadata(scheme: dict, **extra) -> dict:
    """Create Chroma-compatible metadata."""

    metadata = {
        "scheme_id": str(scheme["scheme_id"]),
        "categories": json.dumps(
            scheme.get("categories") or [],
            ensure_ascii=False,
        ),
        "states": json.dumps(
            scheme.get("states") or [],
            ensure_ascii=False,
        ),
        "level": str(scheme.get("level") or ""),
        "language": "en",
    }

    metadata.update(extra)
    return metadata


def _create_discovery_documents(scheme: dict) -> list[Document]:
    """Create discovery documents using the existing notebook structure."""

    documents = []
    scheme_id = str(scheme["scheme_id"])
    scheme_name = scheme.get("name", "")

    for child_type, source_field in DISCOVERY_FIELDS.items():

        value = scheme.get(source_field)

        if child_type == "beneficiaries":
            if isinstance(value, list):
                content = "; ".join(
                    str(item["label"])
                    for item in value
                    if isinstance(item, dict) and item.get("label")
                )
            else:
                content = ""

        else:
            content = value.strip() if isinstance(value, str) else ""

        if not content:
            continue

        parent_id = f"{scheme_id}_{child_type.upper()}_001"

        documents.append(
            Document(
                page_content=(
                    f"Scheme: {scheme_name}\n"
                    f"Section: {child_type}\n"
                    f"{content}"
                ),
                metadata=_make_metadata(
                    scheme,
                    parent_id=parent_id,
                    child_id=parent_id,
                    child_type=child_type,
                    source_field=source_field,
                ),
            )
        )

    return documents


def _create_detail_documents(scheme: dict) -> list[Document]:
    """Create detail documents using the existing notebook structure."""

    documents = []

    scheme_id = str(scheme["scheme_id"])
    scheme_name = scheme.get("name", "")

    # 1. Documents required
    required_documents = [
        item.strip()
        for item in (scheme.get("documents_required") or [])
        if isinstance(item, str) and item.strip()
    ]

    if required_documents:

        parent_id = f"{scheme_id}_DOCUMENTS_REQUIRED_001"

        documents.append(
            Document(
                page_content=(
                    f"Scheme: {scheme_name}\n"
                    f"Section: Documents Required\n"
                    + "\n".join(
                        f"- {item}" for item in required_documents
                    )
                ),
                metadata=_make_metadata(
                    scheme,
                    parent_id=parent_id,
                    child_id=parent_id,
                    child_type="documents_required",
                    source_field="documents_required",
                ),
            )
        )

    # 2. Application process
    for index, process in enumerate(
        scheme.get("application_process") or [],
        start=1,
    ):

        if not isinstance(process, dict):
            continue

        mode = process.get("mode", "")
        steps = process.get("steps")

        if isinstance(steps, list):
            steps_text = "\n".join(
                f"- {step}" for step in steps if step
            )
        elif isinstance(steps, str):
            steps_text = steps.strip()
        else:
            steps_text = str(steps) if steps is not None else ""

        if not mode and not steps_text:
            continue

        parent_id = (
            f"{scheme_id}_APPLICATION_PROCESS_{index:03d}"
        )

        documents.append(
            Document(
                page_content=(
                    f"Scheme: {scheme_name}\n"
                    f"Section: Application Process\n"
                    f"Mode: {mode}\n"
                    f"Steps:\n{steps_text}"
                ),
                metadata=_make_metadata(
                    scheme,
                    parent_id=parent_id,
                    child_id=parent_id,
                    child_type="application_process",
                    source_field="application_process",
                    process_index=index,
                    application_mode=str(mode),
                ),
            )
        )

    # 3. FAQs: keep question and answer together
    for index, faq in enumerate(
        scheme.get("faqs") or [],
        start=1,
    ):

        if not isinstance(faq, dict):
            continue

        question = str(faq.get("question") or "").strip()
        answer = str(faq.get("answer") or "").strip()

        if not question and not answer:
            continue

        parent_id = f"{scheme_id}_FAQ_{index:03d}"

        documents.append(
            Document(
                page_content=(
                    f"Scheme: {scheme_name}\n"
                    f"Question: {question}\n"
                    f"Answer: {answer}"
                ),
                metadata=_make_metadata(
                    scheme,
                    parent_id=parent_id,
                    child_id=parent_id,
                    child_type="faq",
                    source_field="faqs",
                    faq_index=index,
                ),
            )
        )

    return documents


def _generate_chunks(
    documents: list[Document],
    splitter: RecursiveCharacterTextSplitter,
) -> list[Document]:
    """Generate deterministic child chunks."""

    chunks = []

    for document in documents:

        parent_id = document.metadata["parent_id"]

        if len(document.page_content) <= 800:
            split_documents = [document]
        else:
            split_documents = splitter.split_documents([document])

        for index, chunk in enumerate(split_documents, start=1):

            chunk.metadata["parent_id"] = parent_id
            chunk.metadata["child_id"] = parent_id
            chunk.metadata["chunk_index"] = index
            chunk.metadata["chunk_id"] = (
                f"{parent_id}_CHUNK_{index:03d}"
            )

            chunks.append(chunk)

    return chunks


def _insert_missing_chunks(
    documents: list[Document],
    vectorstore,
    batch_size: int = 500
) -> dict:

    result = {
        "attempted": len(documents),
        "inserted": 0,
        "skipped_existing": 0,
        "failed": 0,
    }

    if not documents:
        return result

    try:
        for start in range(0, len(documents), batch_size):
            batch = documents[start:start + batch_size]

            try:
                ids = [
                    doc.metadata["chunk_id"]
                    for doc in batch
                ]

                existing = vectorstore.get(
                    ids=ids,
                    include=[]
                )

                existing_ids = set(existing.get("ids", []))

                new_documents = []
                new_ids = []

                for doc in batch:
                    chunk_id = doc.metadata["chunk_id"]

                    if chunk_id in existing_ids:
                        result["skipped_existing"] += 1
                        continue

                    new_documents.append(doc)
                    new_ids.append(chunk_id)

                if not new_documents:
                    continue

                vectorstore.add_documents(
                    documents=new_documents,
                    ids=new_ids
                )

                # Verify that the newly inserted IDs exist.
                verification = vectorstore.get(
                    ids=new_ids,
                    include=[]
                )

                inserted_ids = set(verification.get("ids", []))

                inserted_count = len(inserted_ids)
                result["inserted"] += inserted_count

                if inserted_count != len(new_ids):
                    missing_ids = set(new_ids) - inserted_ids

                    logger.error(
                        "Chroma verification failed for IDs: %s",
                        list(missing_ids)[:10]
                    )

                    result["failed"] += len(missing_ids)

            except Exception:
                failed_count = len(batch)
                result["failed"] += failed_count

                logger.exception(
                    "Chroma batch insertion failed at position %d.",
                    start
                )

        return result

    except Exception:
        logger.exception("Unexpected Chroma insertion error.")
        raise


def ingest_new_schemes(
    comparison_report_path: str | Path,
    old_dataset_path: str | Path,
    discovery_db=None,
    detail_db=None,
) -> dict:

    result = {
        "success": False,
        "status": "failed",
        "new_schemes_found": 0,
        "new_schemes_processed": 0,
        "discovery_chunks": {
            "attempted": 0,
            "inserted": 0,
            "skipped_existing": 0,
            "failed": 0,
        },
        "detail_chunks": {
            "attempted": 0,
            "inserted": 0,
            "skipped_existing": 0,
            "failed": 0,
        },
        "error": None,
    }

    try:
        logger.info("Starting new scheme ingestion.")

        # 1. Load existing Chroma stores if not provided.
        if discovery_db is None or detail_db is None:
            try:
                discovery_db, detail_db = load_vectorstores()

                logger.info("Chroma vector stores loaded.")

            except Exception:
                logger.exception("Unable to load Chroma vector stores.")
                raise

        # 2. Load IDs from the previous dataset.
        old_scheme_ids = _load_old_scheme_ids(old_dataset_path)

        # 3. Read only the added schemes.
        new_schemes = _extract_new_schemes(
            comparison_report_path,
            old_scheme_ids
        )

        result["new_schemes_found"] = len(new_schemes)

        if not new_schemes:
            result.update({
                "success": True,
                "status": "completed",
            })

            logger.info("No new schemes found.")
            return result

        # 4. Initialize the same chunking configuration.
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            add_start_index=True
        )

        discovery_documents = []
        detail_documents = []

        # 5. Create discovery and detail parent documents.
        for scheme in new_schemes:
            try:
                discovery_documents.extend(
                    _create_discovery_documents(scheme)
                )

                detail_documents.extend(
                    _create_detail_documents(scheme)
                )

                result["new_schemes_processed"] += 1

            except Exception:
                logger.exception(
                    "Document creation failed for scheme: %s",
                    scheme.get("scheme_id")
                )

        # 6. Generate child chunks.
        try:
            discovery_chunks = _generate_chunks(
                discovery_documents,
                splitter
            )

            detail_chunks = _generate_chunks(
                detail_documents,
                splitter
            )

        except Exception:
            logger.exception("Chunk generation failed.")
            raise

        # 7. Insert discovery chunks.
        result["discovery_chunks"] = _insert_missing_chunks(
            discovery_chunks,
            discovery_db
        )

        # 8. Insert detail chunks.
        result["detail_chunks"] = _insert_missing_chunks(
            detail_chunks,
            detail_db
        )

        # 9. Determine final status.
        total_inserted = (
            result["discovery_chunks"]["inserted"]
            + result["detail_chunks"]["inserted"]
        )

        total_failed = (
            result["discovery_chunks"]["failed"]
            + result["detail_chunks"]["failed"]
        )

        if total_failed > 0:
            result["status"] = "partially_completed"
            result["success"] = False
            result["error"] = f"{total_failed} chunks failed."

        elif total_inserted == 0:
            result["status"] = "already_up_to_date"
            result["success"] = True

        else:
            result["status"] = "completed_with_new_chunks"
            result["success"] = True

        return result

    except Exception as exc:
        logger.exception("New scheme ingestion failed.")

        result["success"] = False
        result["status"] = "failed"
        result["error"] = str(exc)

        return result