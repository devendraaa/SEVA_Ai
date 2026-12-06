import json
import logging
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

OLD_FILE = Path(
    r"G:\SEVA_Ai\Seva_ai_data\vs_data\Raw\all_schemes\all_schemes.json"
)

CANDIDATE_DIR = PROJECT_DIR / "src" / "scraping" / "artifacts" / "candidates"
NEW_FILE = CANDIDATE_DIR / "latest.json"

CHANGE_REPORT_DIR = (
    PROJECT_DIR / "src" / "scraping" / "artifacts" / "change_reports"
)
REPORT_FILE = CHANGE_REPORT_DIR / "scheme_change_report.json"

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IGNORE_FIELDS = {
    "fetched_on",
    "apply_url_status",
}

NOT_EXTRACTED_FIELDS = {
    "ministry",
    "department",
    "status",
    "close_date",
}

# Level is excluded from this comparison run because the candidate
# currently changes "State" to "State/ UT" across many schemes.
# Re-enable after the scraper's level extraction is corrected.
NOT_COMPARABLE_FIELDS = {
    "level",
}

UNAVAILABLE_SLUGS = {
    "visvasi",
    "vpby",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


# --------------------------------------------------
# FILE LOADING
# --------------------------------------------------

def load_json(path):
    logger.info("Loading dataset: %s", path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def get_scheme_key(record):
    return str(record.get("scheme_id") or "").strip()


def get_slug(record):
    return str(record.get("slug") or "").strip().lower()


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_text(value):
    if value is None:
        return None

    if isinstance(value, (dict, list)):
        return value

    value = str(value)
    value = re.sub(r"\*\*(.*?)\*\*", r"\1", value)
    value = re.sub(r"\*(.*?)\*", r"\1", value)
    value = re.sub(r"__(.*?)__", r"\1", value)
    value = re.sub(r"_(.*?)_", r"\1", value)
    value = value.replace("`", "")
    value = re.sub(r"^\s*#+\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def normalize_url(value):
    """Normalize scheme-less URLs and insignificant URL formatting."""

    if not value:
        return None

    value = str(value).strip().rstrip("*").strip()

    if not value:
        return None

    # Treat protocol-relative and scheme-less URLs consistently.
    if value.startswith("//"):
        value = "https:" + value
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "https://" + value

    try:
        parsed = urlsplit(value)

        return urlunsplit((
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/"),
            parsed.query,
            parsed.fragment,
        ))
    except ValueError:
        return value


def normalize_categories(value):
    if not value:
        return []

    if not isinstance(value, list):
        value = [value]

    result = []

    for item in value:
        if isinstance(item, dict):
            item = item.get("label") or item.get("name") or item.get("value")

        if item is not None:
            result.append(normalize_text(item).lower())

    return sorted(set(result))


def normalize_links(value):
    if not value:
        return []

    if not isinstance(value, list):
        value = [value]

    result = []

    for item in value:
        if isinstance(item, dict):
            url = item.get("url") or item.get("link")
        else:
            url = item

        normalized = normalize_url(url)

        if normalized:
            result.append(normalized)

    return sorted(set(result))


def is_document_heading(text):
    """Ignore obvious section labels, not actual document requirements."""

    value = text.strip().lower()

    if not value.endswith(":"):
        return False

    # These words indicate that the line may name an actual requirement.
    document_terms = (
        "document", "certificate", "proof", "form", "passbook",
        "identity", "photo", "photograph", "record", "receipt",
        "statement", "card",
    )

    if any(term in value for term in document_terms):
        return False

    if value.startswith((
        "for ",
        "in case",
        "where ",
        "if ",
        "applicable ",
    )):
        return True

    return value in {
        "following:",
        "documents required:",
        "required documents:",
        "supporting documents:",
    }


def normalize_documents(value):
    if not value:
        return []

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        value = [value]

    result = []

    for item in value:
        if isinstance(item, dict):
            item = (
                item.get("name")
                or item.get("document")
                or item.get("title")
                or str(item)
            )

        text = normalize_text(item)

        if not text:
            continue

        text = re.sub(r"^[\s>*#\-]+", "", text).strip()

        # Filter only recognizable section headings ending in a colon.
        if is_document_heading(text):
            continue

        text = re.sub(r"\s+", " ", text)
        text = text.strip(" .:-")

        if text:
            result.append(text.lower())

    return sorted(set(result))


def normalize_list(value):
    if value is None:
        return []

    if not isinstance(value, list):
        value = [value]

    result = []

    for item in value:
        if isinstance(item, dict):
            item = (
                item.get("label")
                or item.get("name")
                or item.get("value")
                or str(item)
            )

        if item is not None:
            result.append(normalize_text(item).lower())

    return sorted(set(result))


def normalize_value(field, value):
    if field == "categories":
        return normalize_categories(value)

    if field in {"apply_links", "official_links"}:
        return normalize_links(value)

    if field == "apply_url":
        return normalize_url(value)

    if field == "documents_required":
        return normalize_documents(value)

    if isinstance(value, str):
        return normalize_text(value)

    if isinstance(value, list):
        return normalize_list(value)

    return value


# --------------------------------------------------
# FIELD COMPARISON
# --------------------------------------------------

def compare_records(old_record, new_record):
    field_changes = {}
    normalized_equivalent = []
    not_comparable = []

    fields = set(old_record) | set(new_record)

    for field in sorted(fields):
        if field in IGNORE_FIELDS:
            continue

        if field in NOT_COMPARABLE_FIELDS:
            not_comparable.append(field)
            continue

        old_value = old_record.get(field)
        new_value = new_record.get(field)

        if field in NOT_EXTRACTED_FIELDS and new_value is None:
            not_comparable.append(field)
            continue

        # A failed apply_url extraction must not look like a deletion.
        if (
            field == "apply_url"
            and new_record.get("apply_url_status") != "extracted"
        ):
            not_comparable.append(field)
            continue

        normalized_old = normalize_value(field, old_value)
        normalized_new = normalize_value(field, new_value)

        if normalized_old == normalized_new:
            if old_value != new_value:
                normalized_equivalent.append(field)
            continue

        change = {
            "old_value": old_value,
            "new_value": new_value,
            "proceed": "no",
        }

        if field in {"apply_links", "official_links"}:
            old_links = set(normalized_old or [])
            new_links = set(normalized_new or [])
            change["added"] = sorted(new_links - old_links)
            change["removed"] = sorted(old_links - new_links)

        elif field == "documents_required":
            old_docs = set(normalized_old or [])
            new_docs = set(normalized_new or [])
            change["added"] = sorted(new_docs - old_docs)
            change["removed"] = sorted(old_docs - new_docs)

        field_changes[field] = change

    return field_changes, normalized_equivalent, not_comparable


# --------------------------------------------------
# MAIN COMPARISON
# --------------------------------------------------

def compare_schemes(old_data, new_data):
    old_map = {}
    new_map = {}

    for record in old_data:
        key = get_scheme_key(record)
        if key:
            if key in old_map:
                raise ValueError(f"Duplicate scheme_id in previous dataset: {key}")
            old_map[key] = record

    for record in new_data:
        key = get_scheme_key(record)
        if key:
            if key in new_map:
                raise ValueError(f"Duplicate scheme_id in candidate dataset: {key}")
            new_map[key] = record

    logger.info("Comparing scheme records...")

    added = []
    modified = []
    unchanged = []
    missing = []
    unavailable = []

    field_change_counts = {}
    normalized_equivalent_counts = {}
    not_comparable_counts = {}

    for scheme_id, new_record in new_map.items():
        if scheme_id not in old_map:
            added.append({
                "scheme_id": scheme_id,
                "scheme_name": new_record.get("name"),
                "slug": new_record.get("slug"),
                "new_record": new_record,
                "proceed": "no",
            })
            continue

        old_record = old_map[scheme_id]

        field_changes, equivalent, not_comparable = compare_records(
            old_record, new_record
        )

        for field in field_changes:
            field_change_counts[field] = field_change_counts.get(field, 0) + 1

        for field in equivalent:
            normalized_equivalent_counts[field] = (
                normalized_equivalent_counts.get(field, 0) + 1
            )

        for field in not_comparable:
            not_comparable_counts[field] = (
                not_comparable_counts.get(field, 0) + 1
            )

        if field_changes:
            modified.append({
                "scheme_id": scheme_id,
                "scheme_name": new_record.get("name"),
                "slug": new_record.get("slug"),
                "field_changes": field_changes,
                "proceed": "no",
            })
        else:
            unchanged.append({
                "scheme_id": scheme_id,
                "scheme_name": new_record.get("name"),
            })

    for scheme_id, old_record in old_map.items():
        if scheme_id in new_map:
            continue

        slug = get_slug(old_record)
        item = {
            "scheme_id": scheme_id,
            "scheme_name": old_record.get("name"),
            "slug": slug,
        }

        if slug in UNAVAILABLE_SLUGS:
            unavailable.append(item)
        else:
            missing.append({**item, "proceed": "no"})

    report = {
        "summary": {
            "previous_schemes": len(old_map),
            "new_schemes": len(new_map),
            "matched": len(old_map.keys() & new_map.keys()),
            "added": len(added),
            "modified": len(modified),
            "unchanged": len(unchanged),
            "missing": len(missing),
            "unavailable": len(unavailable),
        },
        "diagnostics": {
            "field_change_counts": field_change_counts,
            "normalized_equivalent_counts": normalized_equivalent_counts,
            "not_comparable_counts": not_comparable_counts,
        },
        "added": added,
        "changes": modified,
        "unchanged": unchanged,
        "missing": missing,
        "unavailable": unavailable,
    }

    return report


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

def save_report(report):
    CHANGE_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    temp_file = REPORT_FILE.with_suffix(".json.tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    temp_file.replace(REPORT_FILE)
    logger.info("Comparison report saved: %s", REPORT_FILE)


# --------------------------------------------------
# DISPLAY SUMMARY
# --------------------------------------------------

def display_summary(report):
    summary = report["summary"]
    diagnostics = report["diagnostics"]

    print("\nSCHEME COMPARISON COMPLETED")
    print("-" * 55)

    for key, value in summary.items():
        print(f"{key.replace('_', ' ').title():20}: {value}")

    print("\nMOST CHANGED FIELDS:")
    for field, count in sorted(
        diagnostics["field_change_counts"].items(),
        key=lambda item: item[1],
        reverse=True,
    )[:15]:
        print(f"  {field}: {count}")

    print("\nFIELDS NOT EXTRACTED / NOT COMPARABLE:")
    for field, count in sorted(
        diagnostics["not_comparable_counts"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"  {field}: {count}")

    print("\nDIFFERENCES TREATED AS FORMATTING/STRUCTURE ONLY:")
    for field, count in sorted(
        diagnostics["normalized_equivalent_counts"].items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        print(f"  {field}: {count}")

    print("\nAll proposed changes default to proceed='no'.")


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

def main():
    try:
        old_data = load_json(OLD_FILE)
        new_data = load_json(NEW_FILE)

        if not isinstance(old_data, list):
            raise ValueError("Previous dataset must be a JSON list.")

        if not isinstance(new_data, list):
            raise ValueError("Candidate dataset must be a JSON list.")

        report = compare_schemes(old_data, new_data)
        save_report(report)
        display_summary(report)

        logger.info("Comparison completed successfully.")
        logger.info("Production dataset was not modified.")

    except Exception:
        logger.exception("Scheme comparison failed.")
        raise


if __name__ == "__main__":
    main()
