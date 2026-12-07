
import asyncio
import logging
import os

from fastmcp import FastMCP
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

mcp = FastMCP("SEVA Government Scheme MCP")


@mcp.tool()
async def search_scheme_web(
    question: str,
    rag_context: str = "",
) -> dict:
    """
    Search the web for current government scheme information.

    Args:
        question: User's question about the scheme.
        rag_context: Existing Chroma retrieval context.
    """

    try:
        api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            raise RuntimeError(
                "TAVILY_API_KEY is missing. Check your project .env file."
            )

        tavily = TavilyClient(api_key=api_key)

        logger.info("MCP web search started | question=%s", question)

        search_query = (
            f"{question} "
            "official government scheme eligibility benefits "
            "application latest guidelines India"
        )

        response = await asyncio.to_thread(
            tavily.search,
            query=search_query,
            search_depth="advanced",
            max_results=8,
            include_domains=["gov.in", "nic.in"],
        )

        results = []

        for item in response.get("results", []):
            results.append({
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
                "published_date": item.get("published_date"),
                "score": item.get("score"),
            })

        logger.info(
            "MCP web search completed | results=%d",
            len(results),
        )

        return {
            "query": search_query,
            "sources": results,
        }

    except Exception:
        logger.exception("MCP web search failed.")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8000,
    )
