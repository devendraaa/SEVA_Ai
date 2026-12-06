import json
from pathlib import Path

old_file =  r"G:\SEVA_Ai\SEVA_Ai\notebooks\data\analysis\all_schemes.json"
new_file =  r"G:\SEVA_Ai\SEVA_Ai\src\scraping\artifacts\change_reports\scheme_change_report.json"
output_file = r"G:\SEVA_Ai\SEVA_Ai\artifacts\weekly_scheme_data\verified_new_schemes.json"

def load_schemes(file_path, dataset_type):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if dataset_type == "old":
        # Old dataset is expected to be a list of scheme records
        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            return data.get("schemes", data.get("data", []))

    elif dataset_type == "new":
        # New comparison report contains candidate records in "added"
        if isinstance(data, dict):
            return data.get("added", [])

    raise ValueError(f"Unexpected {dataset_type} dataset structure")


def extract_scheme_ids(schemes):
    return {
        str(scheme["scheme_id"]).strip()
        for scheme in schemes
        if scheme.get("scheme_id") is not None
    }



def normalize_id(value):
    if value is None:
        return None
    value = str(value).strip()
    return value if value else None


def find_genuinely_new_schemes():
    # new_file = Path("YOUR_NEW_COMPARISON_FILE.json")

    # output_file = Path(
    #     "artifacts/weekly_scheme_data/verified_new_schemes.json"
    # )
    # output_file.parent.mkdir(parents=True, exist_ok=True)

    old_schemes = load_schemes(old_file, "old")
    candidate_schemes = load_schemes(new_file, "new")

    old_ids = {
        normalize_id(scheme.get("scheme_id"))
        for scheme in old_schemes
        if normalize_id(scheme.get("scheme_id"))
    }

    genuinely_new = []
    missing_ids = []

    for candidate in candidate_schemes:
        # Candidate records contain the complete record inside new_record
        scheme = candidate.get("new_record", candidate)

        scheme_id = normalize_id(
            candidate.get("scheme_id") or scheme.get("scheme_id")
        )

        if not scheme_id:
            missing_ids.append(candidate)
            continue

        if scheme_id not in old_ids:
            genuinely_new.append(scheme)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(genuinely_new, f, ensure_ascii=False, indent=2)

    print("\n========== NEW SCHEME DETECTION ==========")
    print(f"Previous schemes: {len(old_schemes)}")
    print(f"Candidate added schemes: {len(candidate_schemes)}")
    print(f"Verified new schemes: {len(genuinely_new)}")
    print(f"Already existing: {len(candidate_schemes) - len(genuinely_new) - len(missing_ids)}")
    print(f"Missing scheme IDs: {len(missing_ids)}")
    # print(f"Output saved: {output_file.resolve()}")

    return genuinely_new

if __name__ == "__main__":
    find_genuinely_new_schemes()