import asyncio
import logging
import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from fastmcp import FastMCP
from tavily import TavilyClient

load_dotenv()
logger = logging.getLogger(__name__)
mcp = FastMCP("SEVA Government Scheme MCP")


def is_official_source(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname:
            return False
        host = parsed.hostname.lower().rstrip(".")
        if host.endswith(".gov.in") or host.endswith(".nic.in"):
            return True
        domains = [d.strip().lower().lstrip(".") for d in os.getenv("SEVA_TRUSTED_GOV_DOMAINS", "").split(",") if d.strip()]
        return any(host == d or host.endswith("." + d) for d in domains)
    except Exception:
        return False


@mcp.tool()
async def search_scheme_web(question: str, scheme_name: str, scheme_state: str = "", rag_context: str = "") -> dict:
    """Search current official web information for the exact selected scheme."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is missing. Check the project .env file.")
    if not scheme_name.strip():
        raise ValueError("scheme_name is required for scheme-specific search.")

    search_query = (
        f'"{scheme_name.strip()}" {scheme_state.strip()} {question.strip()} '
        "official government scheme guidelines notification benefits eligibility application latest India"
    ).strip()
    logger.info("MCP web search started | scheme=%s | state=%s | query=%s", scheme_name, scheme_state or "not specified", search_query)

    tavily = TavilyClient(api_key=api_key)
    # Do not restrict domains at search time: some state portals use state-specific
    # domains. The verifier filters results to HTTPS government/trusted domains.
    response = await asyncio.to_thread(
        tavily.search, query=search_query, search_depth="advanced",
        max_results=10, include_answer=False,
    )
    results = []
    for item in response.get("results", []):
        url = item.get("url", "")
        results.append({
            "title": item.get("title", ""), "url": url,
            "content": item.get("content", ""),
            "published_date": item.get("published_date"),
            "score": item.get("score"),
            "is_official_domain": is_official_source(url),
        })
    official_count = sum(1 for item in results if item["is_official_domain"])
    logger.info("MCP web search completed | total_results=%d | official_results=%d", len(results), official_count)
    for item in results:
        logger.info("MCP source | official=%s | title=%s | url=%s", item["is_official_domain"], item["title"], item["url"])
    return {"query": search_query, "total_results": len(results), "official_results": official_count, "sources": results}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mcp.run(transport="http", host="127.0.0.1", port=8000)
