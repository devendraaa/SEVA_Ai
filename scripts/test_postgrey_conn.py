
import logging
import subprocess
import sys

import psycopg

# Database configuration
DB_HOST = "database-1.cluster-cji6oiuw6q7k.ap-southeast-2.rds.amazonaws.com"
DB_PORT = 5432
DB_NAME = "postgres"
DB_USER = "postgres"
AWS_REGION = "ap-southeast-2"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


def generate_iam_token():
    """Generate a temporary AWS IAM authentication token."""
    try:
        result = subprocess.run(
            [
                "aws", "rds", "generate-db-auth-token",
                "--hostname", DB_HOST,
                "--port", str(DB_PORT),
                "--username", DB_USER,
                "--region", AWS_REGION,
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        return result.stdout.strip()

    except subprocess.CalledProcessError as exc:
        logger.exception("Failed to generate IAM authentication token")
        raise RuntimeError("AWS IAM token generation failed") from exc


def test_database_connection():
    """Connect to Aurora PostgreSQL and execute a test query."""
    connection = None

    try:
        logger.info("Generating AWS IAM authentication token...")
        token = generate_iam_token()

        logger.info("Connecting to Aurora PostgreSQL...")

        connection = psycopg.connect(
            host=DB_HOST,
            port=DB_PORT,
            dbname=DB_NAME,
            user=DB_USER,
            password=token,
            sslmode="require",
            connect_timeout=15,
        )

        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT current_database(), current_user, version();"
            )
            result = cursor.fetchone()

        logger.info("Database connection successful!")
        logger.info("Database: %s", result[0])
        logger.info("User: %s", result[1])
        logger.info("PostgreSQL version: %s", result[2])

    except Exception:
        logger.exception("Database connection failed")
        sys.exit(1)

    finally:
        if connection is not None:
            connection.close()
            logger.info("Database connection closed.")


if __name__ == "__main__":
    test_database_connection()
