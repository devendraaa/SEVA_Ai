
import logging
from uuid import uuid4

from fastapi import APIRouter, HTTPException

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

router = APIRouter(tags=["Chat"])


@router.post("")
async def chat(request: ChatRequest):
    """Execute the SEVA LangGraph agent."""

    query = request.query.strip()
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

            # Add saved user context to discovery queries.
            agent_query = query

            if preferences and not query.isdigit():
                agent_query = (
                    f"I am a {preferences['occupation']} from "
                    f"{preferences['state']}, belonging to the "
                    f"{preferences['category']} category. "
                    f"I want information about: {query}"
                )

            logger.info(
                "Chat request received | thread_id=%s | preferences_applied=%s",
                thread_id,
                bool(preferences and not query.isdigit()),
            )

            result = await run_agent(
                query=agent_query,
                thread_id=thread_id,
            )

        answer_data = result.get("answer_data")

        # Keep the original user query in the API response.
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
