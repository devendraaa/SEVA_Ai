
import csv
import json
import logging
from pathlib import Path

from src.scraping.config import EXPORT_DIR

logger = logging.getLogger(__name__)


def format_labels(value):
    """Convert lists and dictionaries into readable CSV values."""
    if not value:
        return ""

    if isinstance(value, list):
        return "; ".join(
            text
            for text in (format_labels(item) for item in value)
            if text
        )

    if isinstance(value, dict):
        return str(value.get("label") or value.get("name") or "")

    return str(value)


def merge_records(existing_records, new_records):
    """
    Merge records using scheme_id.

    Existing non-empty values are preserved when the new scrape
    returns None, an empty string, an empty list, or an empty dict.
    """

    merged = {}
    inserted = 0
    updated = 0

    # Load existing records and remove duplicates.
    for record in existing_records:
        scheme_id = record.get("scheme_id")

        if not scheme_id:
            logger.warning("Existing record without scheme_id was skipped.")
            continue

        if scheme_id in merged:
            merged[scheme_id] = {
                **merged[scheme_id],
                **{
                    key: value
                    for key, value in record.items()
                    if value not in (None, "", [], {})
                },
            }
        else:
            merged[scheme_id] = record.copy()

    # Insert new schemes or update existing ones.
    for record in new_records:
        scheme_id = record.get("scheme_id")

        if not scheme_id:
            logger.warning(
                "Incoming record without scheme_id was skipped: %s",
                record.get("name"),
            )
            continue

        if scheme_id not in merged:
            merged[scheme_id] = record.copy()
            inserted += 1
            continue

        previous = merged[scheme_id].copy()

        for key, value in record.items():
            if value not in (None, "", [], {}):
                merged[scheme_id][key] = value

        if merged[scheme_id] != previous:
            updated += 1

    return list(merged.values()), inserted, updated


def save_all(
    records: list[dict],
    out_dir: Path = EXPORT_DIR,
    name: str = "schemes",
) -> None:

    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{name}.json"

    # Do not overwrite the dataset when scraping returns no records.
    if not records:
        logger.warning("No new records received. Existing exports were not changed.")
        return

    # Load the previously consolidated dataset.
    existing_records = []

    if json_path.exists():
        try:
            existing_records = json.loads(
                json_path.read_text(encoding="utf-8")
            )

            if not isinstance(existing_records, list):
                raise ValueError("Existing schemes JSON must contain a list.")

        except (json.JSONDecodeError, ValueError):
            logger.exception(
                "Could not read existing dataset: %s",
                json_path,
            )
            raise

    # Merge old and new records.
    all_records, inserted, updated = merge_records(
        existing_records,
        records,
    )

    # 1. Complete JSON dataset.
    json_path.write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. JSONL dataset.
    jsonl_path = out_dir / f"{name}.jsonl"

    with open(jsonl_path, "w", encoding="utf-8") as file:
        for record in all_records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # 3. Scheme overview CSV.
    columns = [
        "scheme_id",
        "internal_id",
        "name",
        "short_title",
        "level",
        "ministry",
        "nodal_department",
        "department",
        "states",
        "categories",
        "tags",
        "target_beneficiaries",
        "status",
        "open_date",
        "close_date",
        "brief_description",
        "faq_count",
        "doc_count",
        "apply_url",
        "myscheme_url",
    ]

    csv_path = out_dir / f"{name}.csv"

    with open(
        csv_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in all_records:
            row = {
                key: record.get(key)
                for key in columns
            }

            row["faq_count"] = len(record.get("faqs") or [])
            row["doc_count"] = len(
                record.get("documents_required") or []
            )

            for key in (
                "states",
                "categories",
                "tags",
                "target_beneficiaries",
            ):
                row[key] = format_labels(row[key])

            writer.writerow(row)

    # 4. FAQ CSV - one row per FAQ.
    faq_path = out_dir / f"{name}_faqs_long.csv"

    with open(
        faq_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "scheme_id",
            "name",
            "url",
            "question",
            "answer",
        ])

        for record in all_records:
            for faq in record.get("faqs") or []:
                writer.writerow([
                    record.get("scheme_id"),
                    record.get("name"),
                    record.get("myscheme_url"),
                    faq.get("question"),
                    faq.get("answer"),
                ])

    # 5. Application links CSV.
    links_path = out_dir / f"{name}_application_links.csv"

    with open(
        links_path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "scheme_id",
            "name",
            "label",
            "url",
        ])

        for record in all_records:
            for link in record.get("apply_links") or []:
                writer.writerow([
                    record.get("scheme_id"),
                    record.get("name"),
                    link.get("label"),
                    link.get("url"),
                ])

    print("\n[export] Consolidated dataset updated")
    print(f"[export] New schemes: {inserted}")
    print(f"[export] Updated schemes: {updated}")
    print(f"[export] Total schemes: {len(all_records)}")
    print(f"[export] Directory: {out_dir.resolve()}")
    print("[export] Created:")
    print(f"  - {json_path.name}")
    print(f"  - {jsonl_path.name}")
    print(f"  - {csv_path.name}")
    print(f"  - {faq_path.name}")
    print(f"  - {links_path.name}")
