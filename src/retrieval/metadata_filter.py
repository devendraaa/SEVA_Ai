import json
import re

SOCIAL_CATEGORY_KEYS = {
    "SC", "ST", "OBC", "EWS", "MINORITY", "GENERAL", "BC",
    "VJNT", "NT", "SBC", "MBC", "DNC", "OPEN", "PVTG",
}

BENEFICIARY_KEYS = {
    "women": (r"\bwomen\b", r"\bwoman\b", r"\bfemale\b", r"महिला", r"महिलाएं", r"महिलाओं"),
    "girl_child": (r"\bgirl\b", r"\bgirls\b", r"\bgirl child\b", r"\bdaughter\b"),
    "boy_child": (r"\bboy\b", r"\bboys\b", r"\bboy child\b", r"\bson\b"),
    "widow": (r"\bwidow\b", r"\bwidows\b"),
    "divorced": (r"\bdivorced\b", r"\bdivorcee\b"),
}


def build_scheme_metadata_filter(
    user_state: str,
    user_category: str | None = None,
    query: str = "",
) -> dict:
    """Build one shared filter for eligible overview chunks."""

    clauses = [
        {"child_type": {"$eq": "overview"}},
        {
            "$or": [
                {"states": {"$eq": ""}},
                {"states": {"$eq": '["All"]'}},
                {
                    "states": {
                        "$eq": json.dumps([user_state], ensure_ascii=False)
                    }
                },
            ]
        },
    ]

    category = (user_category or "").strip().upper()
    if category:
        if category not in SOCIAL_CATEGORY_KEYS:
            raise ValueError(f"Unsupported social category: {user_category}")
        clauses.append({f"social_{category}": {"$eq": True}})

    query_text = (query or "").lower()
    matched_beneficiaries = [
        key
        for key, patterns in BENEFICIARY_KEYS.items()
        if any(re.search(pattern, query_text) for pattern in patterns)
    ]
    if matched_beneficiaries:
        clauses.append({
            "$or": [
                {key: {"$eq": True}}
                for key in matched_beneficiaries
            ]
        })

    return {"$and": clauses}
