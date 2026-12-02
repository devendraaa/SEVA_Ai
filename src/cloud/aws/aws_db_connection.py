import logging
import subprocess

import psycopg
from psycopg.rows import dict_row
from langgraph.checkpoint.postgres import PostgresSaver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

DB_HOST = "database-1-instance-1.cji6oiuw6q7k.ap-southeast-2.rds.amazonaws.com"
DB_PORT = 5432
DB_NAME = "postgres"
DB_USER = "postgres"
AWS_REGION = "ap-southeast-2"

_connection = None
_checkpointer = None


def get_db_connection():
    """Create PostgreSQL connection using AWS IAM authentication."""

    try:
        logger.info("Generating AWS IAM authentication token...")

        result = subprocess.run(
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

        logger.info("IAM token generated. Connecting to PostgreSQL...")

        connection = psycopg.connect(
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

        logger.info("PostgreSQL connection successful.")
        return connection

    except Exception:
        logger.exception("PostgreSQL connection failed.")
        raise


def get_checkpointer():
    global _connection, _checkpointer

    try:
        if _connection is not None and not _connection.closed:
            try:
                _connection.execute("SELECT 1")
                return _checkpointer
            except psycopg.Error:
                logger.warning("PostgreSQL connection is stale. Reconnecting...")
                _connection.close()

        _connection = get_db_connection()
        _checkpointer = PostgresSaver(_connection)
        _checkpointer.setup()

        logger.info("LangGraph PostgreSQL checkpointer initialized.")
        return _checkpointer

    except Exception:
        logger.exception("Checkpointer initialization failed.")
        raise


if __name__ == "__main__":
    # Test the exact connection function used by LangGraph.
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database(), current_user")
            logger.info("Database details: %s", cursor.fetchone())
    finally:
        connection.close()

