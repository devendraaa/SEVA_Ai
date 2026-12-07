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
async def search_scheme_web(
    question: str,
    scheme_name: str,
    scheme_state: str = "",
    rag_context: str = "",
) -> dict:
    """Search official sources for comprehensive scheme-level updates."""

    try:
        api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            raise RuntimeError("TAVILY_API_KEY is missing.")

        if not scheme_name or not scheme_name.strip():
            raise ValueError("scheme_name is required.")

        research_topics = (
            "official government scheme guidelines notification latest changes; "
            "benefits assistance amount payment frequency; "
            "subsidy percentage maximum subsidy limit; "
            "loan minimum maximum amount repayment period interest rate "
            "interest subsidy; "
            "minimum maximum age eligibility; "
            "annual family income BPL criteria; "
            "application opening closing dates deadlines renewal dates; "
            "land property asset financial investment limits; "
            "documents required application process; "
            "other eligibility conditions thresholds and scheme restrictions"
        )

        search_query = (
            f'"{scheme_name.strip()}" '
            f'{scheme_state.strip()} '
            f'{research_topics} '
            f'government official notification India'
        ).strip()

        # Keep the user's question as supplementary search context.
        if question and question.strip():
            search_query += f' "{question.strip()}"'

        logger.info(
            "Scheme-wide web research started | scheme=%s | state=%s",
            scheme_name,
            scheme_state or "not specified",
        )

        tavily = TavilyClient(api_key=api_key)

        response = await asyncio.to_thread(
            tavily.search,
            query=search_query,
            search_depth="advanced",
            max_results=15,
            include_answer=False,
        )

        results = []

        for item in response.get("results", []):
            url = item.get("url", "")

            results.append({
                "title": item.get("title", ""),
                "url": url,
                "content": item.get("content", ""),
                "published_date": item.get("published_date"),
                "score": item.get("score"),
                "is_official_domain": is_official_source(url),
            })

        official_sources = [
            item for item in results
            if item["is_official_domain"]
        ]

        logger.info(
            "Scheme-wide research completed | scheme=%s | "
            "total_sources=%d | official_sources=%d",
            scheme_name,
            len(results),
            len(official_sources),
        )

        for source in official_sources:
            logger.info(
                "Official source | title=%s | url=%s",
                source["title"],
                source["url"],
            )

        return {
            "query": search_query,
            "total_results": len(results),
            "official_results": len(official_sources),
            "sources": results,
        }

    except ValueError:
        logger.exception(
            "Invalid scheme-wide search request | scheme=%s",
            scheme_name,
        )
        raise

    except Exception:
        logger.exception(
            "Scheme-wide web research failed | scheme=%s",
            scheme_name,
        )
        raise



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mcp.run(transport="http", host="127.0.0.1", port=8000)
