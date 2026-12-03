
import argparse
import json
from datetime import datetime
from pathlib import Path

from src.scraping.config import CANDIDATE_DIR, CHANGE_REPORT_DIR, EXPORT_DIR

# Default comparison baseline. We can change this once the production
# dataset used by your ingestion pipeline is confirmed.
OLD_FILE = EXPORT_DIR / "schemes.json"
NEW_FILE = CANDIDATE_DIR / "latest.json"

IGNORE_FIELDS = {"fetched_on"}


def load_schemes(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")

    result = {}

    for record in records:
        scheme_id = record.get("scheme_id")
        if scheme_id:
            result[scheme_id] = record

    return result


def compare_schemes(old, new):
    old_ids = set(old)
    new_ids = set(new)

    changes = []

    for scheme_id in sorted(new_ids):
        new_record = new[scheme_id]
        old_record = old.get(scheme_id)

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

    return changes, sorted(old_ids - new_ids)


def main():
    parser = argparse.ArgumentParser(
        description="Compare scheme baseline with monitoring candidates."
    )
    parser.add_argument("--old", type=Path, default=OLD_FILE)
    parser.add_argument("--new", type=Path, default=NEW_FILE)
    args = parser.parse_args()

    old = load_schemes(args.old)
    new = load_schemes(args.new)

    changes, missing_ids = compare_schemes(old, new)

    added = sum(c["change_type"] == "added" for c in changes)
    modified = sum(c["change_type"] == "modified" for c in changes)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "baseline_file": str(args.old),
        "candidate_file": str(args.new),
        "summary": {
            "baseline_total": len(old),
            "candidate_total": len(new),
            "added": added,
            "modified": modified,
            "unchanged": len(old) - len(set(c["scheme_id"] for c in changes) & set(old)),
            "missing_from_candidate": len(missing_ids),
        },
        "missing_scheme_ids": missing_ids,
        "changes": changes,
    }

    CHANGE_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = CHANGE_REPORT_DIR / "scheme_change_report.json"

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nScheme comparison completed")
    print(f"Added: {added}")
    print(f"Modified: {modified}")
    print(f"Missing from candidate: {len(missing_ids)}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
