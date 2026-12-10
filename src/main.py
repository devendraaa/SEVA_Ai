
import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from time import perf_counter

import cohere
from dotenv import load_dotenv
from fastapi import FastAPI

from SEVA_Ai.src.agents.tools.scheme_tool import get_retrieval_resources
from api.routes import health, chat, session
from cloud.aws.aws_db_connection import close_db_connection
from cloud.aws.postgres_ttl import (
    initialize_thread_ttl,
    cleanup_expired_threads,
)
from core.logging import setup_logging
from indexing import load_embedding_model, load_vectorstores
from retrieval.bm25.retrieval import build_bm25_retriever


load_dotenv()
logger = setup_logging()


async def postgres_ttl_cleanup_loop():
    """Run expired-thread cleanup every hour."""

    while True:
        try:
            await cleanup_expired_threads()
        except Exception:
            logger.exception("Scheduled PostgreSQL TTL cleanup failed")

        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    startup_time = perf_counter()
    ttl_task = None

    logger.info("Starting SEVA_Ai application...")

    try:

        # 1. Initialize PostgreSQL TTL registry
        await initialize_thread_ttl()

        # 2. Initialize shared retrieval resources
        discovery_db, detail_db, bm25_retriever, cohere_client = (
            get_retrieval_resources()
        )

        # 3. Start background TTL cleanup
        ttl_task = asyncio.create_task(postgres_ttl_cleanup_loop())

        logger.info(
            "SEVA_Ai startup completed | "
            "Discovery=%d | Detail=%d | Time=%.2fs",
            discovery_db._collection.count(),
            detail_db._collection.count(),
            perf_counter() - startup_time,
        )


        yield

    except Exception:
        logger.exception("SEVA_Ai application startup failed")
        raise

    finally:
        # Stop background cleanup
        if ttl_task:
            ttl_task.cancel()
            with suppress(asyncio.CancelledError):
                await ttl_task

        # Close PostgreSQL checkpointer connection
        try:
            await close_db_connection()
        except Exception:
            logger.exception("PostgreSQL connection shutdown failed")

        logger.info("SEVA_Ai application shutdown completed")


app = FastAPI(
    title="SEVA_Ai",
    description="AI-powered Government Scheme Discovery Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(chat.router, prefix="/api/v1/chat")
app.include_router(session.router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "message": "Welcome to SEVA_Ai",
        "status": "running",
    }
