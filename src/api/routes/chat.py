import logging
from uuid import uuid4
from cloud.aws.postgres_ttl import register_thread_ttl

from fastapi import APIRouter, HTTPException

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
            # Register automatically generated threads for 24-hour cleanup
    if not request.thread_id:
        await register_thread_ttl(thread_id)

    try:
        if request.thread_id:
            preferences = get_thread_preferences(thread_id)

            if preferences is None:
                raise HTTPException(
                    status_code=404,
                    detail="Session expired or not found. Please create a new session.",
                )

        logger.info(
            "Chat request received | thread_id=%s",
            thread_id,
        )

        result = await run_agent(
            query=query,
            thread_id=thread_id,
        )

        response = {
            "thread_id": thread_id,
            "query": query,
            "answer": result.get("answer", ""),
            "answer_data": result.get("answer_data"),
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