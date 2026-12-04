
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from src.scraping.config import (
    CANDIDATE_DIR,
    CHANGE_REPORT_DIR,
    EXPORT_DIR,
)

logger = logging.getLogger(__name__)

OLD_FILE = "G:\\SEVA_Ai\\Seva_ai_data\\vs_data\\Raw\\all_schemes\\all_schemes.json"
NEW_FILE = CANDIDATE_DIR / "monitor_checkpoint.json"

REPORT_FILE = CHANGE_REPORT_DIR / "scheme_change_report.json"

# These schemes were discovered but their detail APIs returned data=null.
# Do not classify them as removed from myScheme.
UNAVAILABLE_SLUGS = {"visvasi", "vpby"}

# Ignore fields that change on every scraping run.
IGNORE_FIELDS = {"fetched_on"}


def load_schemes(path):
    """Load scheme records and index them by scheme_id."""

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")

    schemes = {}

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"Invalid record at index {index} in {path}"
            )

        scheme_id = record.get("scheme_id")

        if not scheme_id:
            raise ValueError(
                f"Missing scheme_id at index {index} in {path}"
            )

        if scheme_id in schemes:
            raise ValueError(
                f"Duplicate scheme_id '{scheme_id}' in {path}"
            )

        schemes[scheme_id] = record

    return schemes


def compare_schemes(old, new):
    """Compare old and new records using scheme_id."""

    old_ids = set(old)
    new_ids = set(new)

    changes = []
    missing_ids = []
    unavailable_schemes = []

    for scheme_id in sorted(new_ids):
        new_record = new[scheme_id]
        old_record = old.get(scheme_id)

        # New scheme
        if old_record is None:
            changes.append({
                "scheme_id": scheme_id,
                "scheme_name": new_record.get("name"),
                "change_type": "added",
                "proceed": "no",
                "field_changes": {
                    "record": {
                        "old_value": None,
                        "new_value": new_record,
                    }
                },
            })
            continue

        # Existing scheme: compare all fields except ignored fields.
        field_changes = {}

        fields = (
            set(old_record.keys()) | set(new_record.keys())
        ) - IGNORE_FIELDS

        for field in sorted(fields):
            old_value = old_record.get(field)
            new_value = new_record.get(field)

            if old_value != new_value:
                field_changes[field] = {
                    "old_value": old_value,
                    "new_value": new_value,
                }

        if field_changes:
            changes.append({
                "scheme_id": scheme_id,
                "scheme_name": new_record.get("name"),
                "change_type": "modified",
                "proceed": "no",
                "field_changes": field_changes,
            })

    # Schemes in the old dataset but absent from the new dataset.
    for scheme_id in sorted(old_ids - new_ids):
        old_record = old[scheme_id]
        slug = (old_record.get("slug") or "").lower()

        if slug in UNAVAILABLE_SLUGS:
            unavailable_schemes.append({
                "scheme_id": scheme_id,
                "scheme_name": old_record.get("name"),
                "slug": slug,
                "status": "detail_data_unavailable",
            })
        else:
            missing_ids.append(scheme_id)

    return changes, missing_ids, unavailable_schemes


def main():
    parser = argparse.ArgumentParser(
        description="Compare previous and newly scraped scheme datasets."
    )

    parser.add_argument("--old", type=Path, default=OLD_FILE)
    parser.add_argument("--new", type=Path, default=NEW_FILE)

    args = parser.parse_args()

    try:
        logger.info("Loading previous dataset: %s", args.old)
        old = load_schemes(args.old)

        logger.info("Loading new dataset: %s", args.new)
        new = load_schemes(args.new)

        logger.info("Comparing scheme records...")

        changes, missing_ids, unavailable = compare_schemes(
            old,
            new,
        )

        added = sum(
            item["change_type"] == "added"
            for item in changes
        )

        modified = sum(
            item["change_type"] == "modified"
            for item in changes
        )

        matched_total = len(set(old) & set(new))
        unchanged = matched_total - modified

        report = {
            "generated_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "baseline_file": str(args.old),
            "candidate_file": str(args.new),
            "summary": {
                "baseline_total": len(old),
                "candidate_total": len(new),
                "added": added,
                "modified": modified,
                "unchanged": unchanged,
                "missing_from_candidate": len(missing_ids),
                "unavailable": len(unavailable),
            },
            "missing_scheme_ids": missing_ids,
            "unavailable_schemes": unavailable,
            "changes": changes,
        }

        CHANGE_REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        REPORT_FILE.write_text(
            json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\n" + "=" * 55)
        print("SCHEME COMPARISON COMPLETED")
        print("=" * 55)
        print(f"Previous schemes : {len(old)}")
        print(f"New schemes      : {len(new)}")
        print(f"Added            : {added}")
        print(f"Modified         : {modified}")
        print(f"Unchanged        : {unchanged}")
        print(f"Missing          : {len(missing_ids)}")
        print(f"Unavailable      : {len(unavailable)}")
        print("-" * 55)
        print(f"Change report: {REPORT_FILE}")
        print("=" * 55)

        if changes:
            print("\nChanges detected. Review the report before approval.")
        else:
            print("\nNo additions or modifications detected.")

    except Exception:
        logger.exception("Scheme comparison failed")
        raise


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
