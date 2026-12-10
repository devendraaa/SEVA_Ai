
import asyncio
import logging
from uuid import uuid4
import selectors

from cloud.aws.postgres_ttl import (
    initialize_thread_ttl,
    register_thread_ttl,
    cleanup_expired_threads,
)
from cloud.aws.aws_db_connection import get_db_connection, get_checkpointer
from cloud.aws.postgres_ttl import protect_active_thread

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_postgres_ttl():
    thread_id = f"ttl-test-{uuid4()}"

    try:
        # 1. Initialize TTL registry
        await initialize_thread_ttl()

        await test_active_thread_safeguard()

        # 2. Create a checkpoint for the test thread
        checkpointer = await get_checkpointer()

        await checkpointer.aput(
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}},
            {
                "v": 1,
                "id": str(uuid4()),
                "ts": "2026-12-10T00:00:00Z",
                "channel_values": {"test": "ttl"},
                "channel_versions": {},
                "versions_seen": {},
            },
            {"source": "input", "step": 1, "parents": {}},
            {},
        )

        # 3. Register thread
        await register_thread_ttl(thread_id)

        # 4. Force expiry for this test thread only
        connection = await get_db_connection()
        try:
            await connection.execute(
                """
                UPDATE seva_thread_ttl
                SET expires_at = NOW() - INTERVAL '1 minute'
                WHERE thread_id = %s
                """,
                (thread_id,),
            )
        finally:
            await connection.close()

        # 5. Run cleanup
        await cleanup_expired_threads()

        # 6. Verify registry and checkpoint deletion
        connection = await get_db_connection()
        try:
            cursor = await connection.execute(
                "SELECT thread_id FROM seva_thread_ttl WHERE thread_id = %s",
                (thread_id,),
            )
            assert await cursor.fetchone() is None, "TTL record still exists"

            cursor = await connection.execute(
                "SELECT thread_id FROM checkpoints WHERE thread_id = %s",
                (thread_id,),
            )
            assert await cursor.fetchone() is None, "Checkpoint still exists"

        finally:
            await connection.close()

        logger.info("TTL integration test passed | thread_id=%s", thread_id)

    except Exception:
        logger.exception("TTL integration test failed")
        raise

async def test_active_thread_safeguard():

    thread_id = f"active-test-{uuid4()}"

    await register_thread_ttl(thread_id)

    connection = await get_db_connection()
    try:
        await connection.execute(
            """
            UPDATE seva_thread_ttl
            SET expires_at = NOW() - INTERVAL '1 minute'
            WHERE thread_id = %s
            """,
            (thread_id,),
        )
    finally:
        await connection.close()

    async with protect_active_thread(thread_id):
        await cleanup_expired_threads()

        connection = await get_db_connection()
        try:
            cursor = await connection.execute(
                "SELECT thread_id FROM seva_thread_ttl WHERE thread_id = %s",
                (thread_id,),
            )
            assert await cursor.fetchone() is not None, (
                "Active thread was incorrectly deleted!"
            )
        finally:
            await connection.close()

    logger.info("Active thread safeguard test passed.")


if __name__ == "__main__":
    asyncio.run(
        test_postgres_ttl(),
        loop_factory=lambda: asyncio.SelectorEventLoop(
            selectors.SelectSelector()
        ),
    )
