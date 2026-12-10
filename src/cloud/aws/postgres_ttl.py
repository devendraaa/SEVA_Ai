
import logging

from cloud.aws.aws_db_connection import get_db_connection, get_checkpointer
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)

TTL_HOURS = 24
CLEANUP_LOCK_ID = 8242026


@asynccontextmanager
async def protect_active_thread(thread_id: str):
    """Prevent cleanup from deleting a thread during an active request."""

    connection = await get_db_connection()

    try:
        await connection.execute(
            "SELECT pg_advisory_lock(hashtextextended(%s, 0))",
            (thread_id,),
        )
        yield

    finally:
        try:
            await connection.execute(
                "SELECT pg_advisory_unlock(hashtextextended(%s, 0))",
                (thread_id,),
            )
        finally:
            await connection.close()

async def initialize_thread_ttl():
    """Create the PostgreSQL thread expiry registry."""

    connection = await get_db_connection()

    try:
        await connection.execute("""
            CREATE TABLE IF NOT EXISTS seva_thread_ttl (
                thread_id VARCHAR(255) PRIMARY KEY,
                expires_at TIMESTAMPTZ NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)

        await connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_seva_thread_ttl_expires_at
            ON seva_thread_ttl (expires_at)
        """)

        logger.info("PostgreSQL thread TTL registry initialized.")

    except Exception:
        logger.exception("Failed to initialize PostgreSQL TTL registry.")
        raise

    finally:
        await connection.close()


async def register_thread_ttl(thread_id: str):
    """Register a thread with a fixed 24-hour expiry."""

    connection = await get_db_connection()

    try:
        await connection.execute(
            """
            INSERT INTO seva_thread_ttl (thread_id, expires_at)
            VALUES (%s, NOW() + (%s * INTERVAL '1 hour'))
            ON CONFLICT (thread_id) DO NOTHING
            """,
            (thread_id, TTL_HOURS),
        )

        logger.info(
            "Thread TTL registered | thread_id=%s | ttl_hours=%d",
            thread_id,
            TTL_HOURS,
        )

    except Exception:
        logger.exception(
            "Failed to register thread TTL | thread_id=%s",
            thread_id,
        )
        raise

    finally:
        await connection.close()


async def cleanup_expired_threads():
    """Delete expired LangGraph checkpoints and their TTL records."""

    connection = await get_db_connection()

    try:
        lock_cursor = await connection.execute(
            "SELECT pg_try_advisory_lock(%s) AS acquired",
            (CLEANUP_LOCK_ID,),
        )
        lock_result = await lock_cursor.fetchone()

        if not lock_result["acquired"]:
            logger.info("Another process is running PostgreSQL TTL cleanup.")
            return

        cursor = await connection.execute(
            """
            SELECT thread_id
            FROM seva_thread_ttl
            WHERE expires_at <= NOW()
            """
        )

        expired_threads = await cursor.fetchall()

        if not expired_threads:
            logger.info("No expired PostgreSQL threads found.")
            return

        checkpointer = await get_checkpointer()

        deleted_count = 0

        for item in expired_threads:
            thread_id = item["thread_id"]

            lock_cursor = await connection.execute(
                """
                SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired
                """,
                (thread_id,),
            )

            lock_result = await lock_cursor.fetchone()

            if not lock_result["acquired"]:
                logger.info("Skipping active thread | thread_id=%s", thread_id)
                continue

            try:
                await checkpointer.adelete_thread(thread_id)

                await connection.execute(
                    "DELETE FROM seva_thread_ttl WHERE thread_id = %s",
                    (thread_id,),
                )

                deleted_count += 1

                logger.info("Expired thread deleted | thread_id=%s", thread_id)

            except Exception:
                logger.exception(
                    "Failed to delete expired thread | thread_id=%s",
                    thread_id,
                )

            finally:
                await connection.execute(
                    "SELECT pg_advisory_unlock(hashtextextended(%s, 0))",
                    (thread_id,),
                )

        logger.info(
            "PostgreSQL TTL cleanup completed | deleted=%d | found=%d",
            deleted_count,
            len(expired_threads),
        )

    except Exception:
        logger.exception("PostgreSQL TTL cleanup failed.")
        raise

    finally:
        try:
            await connection.execute(
                "SELECT pg_advisory_unlock(%s)",
                (CLEANUP_LOCK_ID,),
            )
        except Exception:
            pass

        await connection.close()
