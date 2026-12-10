
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from database.repositories.aws.thread_preferences import save_thread_preferences
from cloud.aws.postgres_ttl import register_thread_ttl
from observability.langfuse_client import get_langfuse_client


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Session"])


class SessionRequest(BaseModel):
    state: str = Field(..., min_length=1, max_length=100)
    category: str = Field(..., min_length=1, max_length=100)
    occupation: str = Field(..., min_length=1, max_length=100)


class SessionResponse(BaseModel):
    thread_id: str


@router.post("/session", response_model=SessionResponse)
async def create_session(request: SessionRequest):
    """Create an anonymous session with 24-hour TTL."""

    try:
        thread_id = save_thread_preferences(
            state=request.state,
            category=request.category,
            occupation=request.occupation,
        )

        await register_thread_ttl(thread_id)

        logger.info(
            "Anonymous session created | thread_id=%s",
            thread_id,
        )

        return SessionResponse(thread_id=thread_id)

    except Exception:
        logger.exception("Anonymous session creation failed")

        raise HTTPException(
            status_code=500,
            detail="Could not create session. Please try again.",
        )

    finally:
        try:
            get_langfuse_client().flush()
        except Exception:
            logger.exception("Langfuse flush failed")
