
import argparse
import json
from pathlib import Path


OLD_FILE = Path(r"G:\SEVA_Ai\SEVA_Ai\notebooks\data\analysis\all_schemes.json")
NEW_FILE = Path(r"G:\SEVA_Ai\SEVA_Ai\src\scraping\artifacts\exports\schemes.json")
REPORT_DIR = Path(r"G:\SEVA_Ai\SEVA_Ai\src\scraping\artifacts\change_reports")

IGNORE_FIELDS = {"fetched_on"}


def load_schemes(path):
    with open(path, "r", encoding="utf-8") as file:
        records = json.load(file)

    return {
        record["scheme_id"]: record
        for record in records
        if record.get("scheme_id")
    }


def compare_schemes(old, new, mode="partial"):
    old_ids = set(old)
    new_ids = set(new)

    added_ids = new_ids - old_ids
    common_ids = old_ids & new_ids

    modified = []
    unchanged = []

    for scheme_id in common_ids:
        old_record = {
            k: v for k, v in old[scheme_id].items()
            if k not in IGNORE_FIELDS
        }
        new_record = {
            k: v for k, v in new[scheme_id].items()
            if k not in IGNORE_FIELDS
        }

        if old_record != new_record:
            modified.append(scheme_id)
        else:
            unchanged.append(scheme_id)

    missing_ids = sorted(old_ids - new_ids) if mode == "full" else None

    return {
        "mode": mode,
        "previous_total": len(old),
        "current_total": len(new),
        "added": len(added_ids),
        "modified": len(modified),
        "unchanged": len(unchanged),
        "missing_from_current": len(missing_ids) if missing_ids is not None else None,
        "added_scheme_ids": sorted(added_ids),
        "modified_scheme_ids": sorted(modified),
        "unchanged_scheme_ids": sorted(unchanged),
        "missing_scheme_ids": missing_ids,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare previous and current scheme datasets")
    parser.add_argument(
        "--mode",
        choices=["partial", "full"],
        default="partial",
        help="partial: ignore missing schemes; full: check missing schemes",
    )
    args = parser.parse_args()

    old = load_schemes(OLD_FILE)
    new = load_schemes(NEW_FILE)

    report = compare_schemes(old, new, args.mode)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "scheme_comparison.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nScheme comparison completed")
    for key in (
        "mode",
        "previous_total",
        "current_total",
        "added",
        "modified",
        "unchanged",
        "missing_from_current",
    ):
        print(f"{key}: {report[key]}")

    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
