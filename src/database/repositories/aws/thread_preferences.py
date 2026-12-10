
import logging
import os
import time
from functools import lru_cache
from uuid import uuid4

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from observability.tracing import trace_span

logger = logging.getLogger(__name__)

TTL_SECONDS = 24 * 60 * 60


@lru_cache(maxsize=1)
def get_preferences_table():
    table_name = os.getenv("DYNAMODB_PREFERENCES_TABLE")
    if not table_name:
        raise RuntimeError("DYNAMODB_PREFERENCES_TABLE is not configured.")

    dynamodb = boto3.resource(
        "dynamodb",
        region_name=os.getenv("AWS_REGION", "ap-southeast-2"),
    )
    return dynamodb.Table(table_name)

def save_thread_preferences(
    state: str,
    category: str,
    occupation: str,
) -> str:
    """Create an anonymous thread and save its preferences for 24 hours."""

    thread_id = str(uuid4())
    now = int(time.time())

    try:
        with trace_span(
            name="save-thread-preferences",
            metadata={"operation": "dynamodb_put"},
        ) as span:
            get_preferences_table().put_item(
                Item={
                    "thread_id": thread_id,
                    "state": state,
                    "category": category,
                    "occupation": occupation,
                    "created_at": now,
                    "expires_at": now + TTL_SECONDS,
                }
            )

            if span:
                span.update(output={"saved": True})

        logger.info("Thread preferences saved successfully.")
        return thread_id

    except (ClientError, BotoCoreError):
        logger.exception("Failed to save thread preferences.")
        raise
    except Exception:
        logger.exception("Unexpected error saving thread preferences.")
        raise


def get_thread_preferences(thread_id: str) -> dict | None:
    """Return preferences only while the thread is valid."""

    try:
        with trace_span(
            name="get-thread-preferences",
            metadata={"operation": "dynamodb_get"},
        ) as span:
            response = get_preferences_table().get_item(
                Key={"thread_id": thread_id},
                ConsistentRead=True,
            )

            item = response.get("Item")

            if not item or item["expires_at"] <= int(time.time()):
                if span:
                    span.update(output={"found": False})
                return None

            if span:
                span.update(output={"found": True})

            return {
                "state": item["state"],
                "category": item["category"],
                "occupation": item["occupation"],
            }

    except (ClientError, BotoCoreError):
        logger.exception("Failed to retrieve thread preferences.")
        raise
    except Exception:
        logger.exception("Unexpected error retrieving thread preferences.")
        raise


def save_thread_scheme_ids(
    thread_id: str,
    scheme_ids: list[str],
) -> bool:
    """Save retrieved scheme IDs without changing user preferences or TTL."""

    try:
        with trace_span(
            name="save-thread-scheme-ids",
            metadata={"operation": "dynamodb_update"},
        ) as span:
            get_preferences_table().update_item(
                Key={"thread_id": thread_id},
                UpdateExpression="SET last_scheme_ids = :ids",
                ConditionExpression=(
                    "attribute_exists(thread_id) AND expires_at > :now"
                ),
                ExpressionAttributeValues={
                    ":ids": scheme_ids,
                    ":now": int(time.time()),
                },
            )

            if span:
                span.update(
                    output={
                        "selected_scheme_id": scheme_ids
                    }
                )

        logger.info("Scheme IDs saved for thread.")
        return True

    except (ClientError, BotoCoreError):
        logger.exception("Failed to save scheme IDs.")
        raise
    except Exception:
        logger.exception("Unexpected error saving scheme IDs.")
        raise


def save_thread_schemes(
    thread_id: str,
    schemes: list[dict],
) -> bool:
    """Save ranked scheme IDs for an existing anonymous session."""

    try:
        ranked_schemes = [
            {
                "rank": int(item["rank"]),
                "scheme_id": str(item["scheme_id"]),
            }
            for item in schemes
        ]

        with trace_span(
            name="save-thread-schemes",
            metadata={"operation": "dynamodb_update"},
        ) as span:
            get_preferences_table().update_item(
                Key={"thread_id": thread_id},
                UpdateExpression="SET last_schemes = :schemes",
                ConditionExpression=(
                    "attribute_exists(thread_id) AND expires_at > :now"
                ),
                ExpressionAttributeValues={
                    ":schemes": ranked_schemes,
                    ":now": int(time.time()),
                },
            )

            if span:
                span.update(
                    output={
                        "saved": True,
                        "schemes": ranked_schemes,
                    }
                )

        logger.info(
            "Ranked schemes saved | thread_id=%s | count=%d",
            thread_id,
            len(ranked_schemes),
        )
        return True

    except (ClientError, BotoCoreError):
        logger.exception("Failed to save ranked schemes.")
        raise
    except Exception:
        logger.exception("Unexpected error saving ranked schemes.")
        raise


def get_thread_schemes(thread_id: str) -> list[dict] | None:
    """Retrieve ranked schemes for a valid session."""

    try:
        with trace_span(
            name="get-thread-schemes",
            metadata={"operation": "dynamodb_get"},
        ) as span:
            response = get_preferences_table().get_item(
                Key={"thread_id": thread_id},
                ConsistentRead=True,
            )

            item = response.get("Item")

            if not item or item["expires_at"] <= int(time.time()):
                if span:
                    span.update(output={"found": False})
                return None

            schemes = item.get("last_schemes", [])

            if span:
                span.update(
                    output={
                        "found": bool(schemes),
                        "schemes": schemes,
                    }
                )

            return schemes

    except (ClientError, BotoCoreError):
        logger.exception("Failed to retrieve ranked schemes.")
        raise
    except Exception:
        logger.exception("Unexpected error retrieving ranked schemes.")
        raise
