
import logging

logger = logging.getLogger(__name__)

SOCIAL_CATEGORY_KEYS = {
    "SC",
    "ST",
    "OBC",
    "EWS",
    "MINORITY",
    "GENERAL",
    "BC",
    "VJNT",
    "NT",
    "SBC",
    "MBC",
    "DNC",
    "OPEN",
    "PVTG",
}


def _normalize_value(value: str | None) -> str | None:
    """Normalize an optional metadata filter value."""

    if not value:
        return None

    normalized = value.strip()

    return normalized or None


def build_scheme_metadata_filter(
    user_state: str,
    user_category: str | None = None,
    query: str = "",
    user_occupation: str | None = None,
) -> dict:
    """
    Build a Chroma metadata filter for scheme discovery.

    Geographic eligibility:
        - Include every Central scheme.
        - Include State schemes only for the user's state.

    Optional profile filters:
        - Social category
        - Occupation

    Compact metadata uses native Chroma arrays.
    """

    state = _normalize_value(user_state)

    if not state:
        raise ValueError("user_state is required for scheme retrieval.")

    clauses = [
        {
            "$or": [
                {"level": {"$eq": "Central"}},
                {
                    "$and": [
                        {"level": {"$eq": "State"}},
                        {"states": {"$contains": state}},
                    ]
                },
            ]
        }
    ]

    # Social category filter
    category = _normalize_value(user_category)

    if category:
        category = category.upper()

        if category not in SOCIAL_CATEGORY_KEYS:
            raise ValueError(
                f"Unsupported social category: {user_category}"
            )

        clauses.append(
            {
                "social_categories": {
                    "$contains": category
                }
            }
        )

    # Occupation filter
    occupation = _normalize_value(user_occupation)

    if occupation:
        clauses.append(
            {
                "occupation": {
                    "$contains": occupation.lower()
                }
            }
        )

    metadata_filter = {"$and": clauses}

    logger.debug(
        "Discovery metadata filter built | state=%s | "
        "category=%s | occupation=%s",
        state,
        category,
        occupation,
    )

    return metadata_filter
