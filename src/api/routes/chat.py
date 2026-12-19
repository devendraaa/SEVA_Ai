
import logging
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from src.security.pii.pii_anonymizer import PIIAnonymizer

from cloud.aws.postgres_ttl import (
    register_thread_ttl,
    protect_active_thread,
)
from api.schemas.chat import ChatRequest
from agents.graphs.graph import run_agent
from database.repositories.aws.thread_preferences import (
    get_thread_preferences,
)
from observability.langfuse_client import get_langfuse_client

logger = logging.getLogger(__name__)

pii_anonymizer = PIIAnonymizer()

router = APIRouter(tags=["Chat"])


@router.post("")
async def chat(request: ChatRequest):
    """Execute the SEVA LangGraph agent."""

    # query = request.query.strip()
    query = pii_anonymizer.anonymize(request.query.strip())
    thread_id = request.thread_id or str(uuid4())

    try:
        if not request.thread_id:
            await register_thread_ttl(thread_id)

        async with protect_active_thread(thread_id):

            preferences = None

            if request.thread_id:
                preferences = get_thread_preferences(thread_id)

                if preferences is None:
                    raise HTTPException(
                        status_code=404,
                        detail="Session expired or not found. Please create a new session.",
                    )

            logger.info(
                "Chat request received | thread_id=%s | profile_available=%s",
                thread_id,
                bool(preferences),
            )

            result = await run_agent(
                query=query,
                thread_id=thread_id,
                user_state=preferences.get("state") if preferences else None,
                user_category=preferences.get("category") if preferences else None,
                user_occupation=preferences.get("occupation") if preferences else None,
            )

        answer_data = result.get("answer_data")

        if isinstance(answer_data, dict) and "query" in answer_data:
            answer_data["query"] = query

        response = {
            "thread_id": thread_id,
            "query": query,
            "answer": result.get("answer", ""),
            "answer_data": answer_data,
        }

        logger.info(
            "Chat request completed | thread_id=%s",
            thread_id,
        )

        return response

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Chat request failed | thread_id=%s",
            thread_id,
        )

        raise HTTPException(
            status_code=500,
            detail="SEVA_Ai could not process your request. Please try again.",
        )

    finally:
        try:
            get_langfuse_client().flush()
        except Exception:
            logger.exception("Langfuse flush failed")
