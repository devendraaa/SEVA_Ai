
import logging

logger = logging.getLogger(__name__)


def build_scheme_metadata_filter(
    user_state: str,
    user_category: str | None = None,
    query: str = "",
    user_occupation: str | None = None,
) -> dict:
    """
    Include all Central schemes and schemes from the user's state.
    """

    if not user_state or not user_state.strip():
        raise ValueError("user_state is required for scheme retrieval.")

    state = user_state.strip()

    metadata_filter = {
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

    logger.info(
        "DISCOVERY_METADATA_FILTER | state=%s | query=%s | filter=%s",
        state,
        query,
        metadata_filter,
    )

    return metadata_filter
