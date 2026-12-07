
import logging
import os

from fastmcp import Client

logger = logging.getLogger(__name__)

MCP_SERVER_URL = os.getenv(
    "SEVA_MCP_SERVER_URL",
    "http://127.0.0.1:8000/mcp",
)


def get_mcp_client() -> Client:
    """Create an MCP client connected to the SEVA MCP server."""

    logger.info("Creating MCP client | server=%s", MCP_SERVER_URL)

    return Client(MCP_SERVER_URL)
