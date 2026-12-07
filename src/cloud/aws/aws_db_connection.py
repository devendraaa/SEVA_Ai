
import asyncio
import logging
import subprocess

import psycopg
from psycopg.rows import dict_row
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


logger = logging.getLogger(__name__)

DB_HOST = "database-1-instance-1.cji6oiuw6q7k.ap-southeast-2.rds.amazonaws.com"
DB_PORT = 5432
DB_NAME = "postgres"
DB_USER = "postgres"
AWS_REGION = "ap-southeast-2"

_connection = None
_checkpointer = None

_connection_lock = asyncio.Lock()


async def generate_iam_token():
    """Generate AWS RDS IAM authentication token."""

    result = await asyncio.to_thread(
        subprocess.run,
        [
            "aws",
            "rds",
            "generate-db-auth-token",
            "--hostname", DB_HOST,
            "--port", str(DB_PORT),
            "--username", DB_USER,
            "--region", AWS_REGION,
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    token = result.stdout.strip()

    if not token.startswith(f"{DB_HOST}:{DB_PORT}/"):
        raise ValueError("Generated IAM token has an unexpected hostname.")

    return token


async def get_db_connection():
    """Create asynchronous PostgreSQL connection using AWS IAM."""

    try:
        logger.info("Generating AWS IAM authentication token...")

        token = await generate_iam_token()

        logger.info("IAM token generated. Connecting to PostgreSQL...")

        connection = await psycopg.AsyncConnection.connect(
            host=DB_HOST,
            port=DB_PORT,
            dbname=DB_NAME,
            user=DB_USER,
            password=token,
            sslmode="require",
            autocommit=True,
            row_factory=dict_row,
            prepare_threshold=0,
        )

        logger.info("Async PostgreSQL connection successful.")

        return connection

    except Exception:
        logger.exception("Async PostgreSQL connection failed.")
        raise


async def get_checkpointer():
    """Initialize and return persistent asynchronous LangGraph checkpointer."""

    global _connection, _checkpointer

    async with _connection_lock:
        try:
            if _connection is not None and not _connection.closed:
                try:
                    cursor = await _connection.execute("SELECT 1")
                    await cursor.fetchone()

                    return _checkpointer

                except psycopg.Error:
                    logger.warning(
                        "PostgreSQL connection is stale. Reconnecting..."
                    )

                    await _connection.close()
                    _connection = None
                    _checkpointer = None

            _connection = await get_db_connection()

            _checkpointer = AsyncPostgresSaver(_connection)

            await _checkpointer.setup()

            logger.info(
                "Async LangGraph PostgreSQL checkpointer initialized."
            )

            return _checkpointer

        except Exception:
            logger.exception("Async checkpointer initialization failed.")

            if _connection is not None and not _connection.closed:
                await _connection.close()

            _connection = None
            _checkpointer = None

            raise


async def reset_checkpointer():
    """Close the existing connection and reset checkpointer."""

    global _connection, _checkpointer

    async with _connection_lock:
        if _connection is not None and not _connection.closed:
            await _connection.close()

        _connection = None
        _checkpointer = None

        logger.info("PostgreSQL checkpointer reset.")


async def close_db_connection():
    """Close PostgreSQL connection during application shutdown."""

    await reset_checkpointer()


if __name__ == "__main__":

    async def test_connection():
        connection = await get_db_connection()

        try:
            cursor = await connection.execute(
                "SELECT current_database(), current_user"
            )

            logger.info("Database details: %s", await cursor.fetchone())

        finally:
            await connection.close()

    logging.basicConfig(level=logging.INFO)

    asyncio.run(test_connection())
