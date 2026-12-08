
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


def get_https_host(url: str) -> str:
    """Return hostname only for valid HTTPS URLs."""

    try:
        parsed = urlparse(str(url or "").strip())

        if parsed.scheme != "https" or not parsed.hostname:
            return ""

        return parsed.hostname.lower().rstrip(".")

    except Exception:
        logger.exception("Invalid URL encountered.")
        return ""


def is_official_source(
    url: str,
    trusted_domains: list[str] | None = None,
) -> bool:
    """Check government domains and the selected scheme's trusted domain."""

    try:
        host = get_https_host(url)

        if not host:
            return False

        domains = [
            domain.strip().lower().lstrip(".")
            for domain in os.getenv(
                "SEVA_TRUSTED_GOV_DOMAINS", ""
            ).split(",")
            if domain.strip()
        ]

        domains.extend(trusted_domains or [])

        if host.endswith(".gov.in") or host.endswith(".nic.in"):
            return True

        return any(
            host == domain or host.endswith("." + domain)
            for domain in domains
        )

    except Exception:
        logger.exception("Official source validation failed.")
        return False


@mcp.tool()
async def search_scheme_web(
    question: str,
    scheme_name: str,
    scheme_state: str = "",
    official_url: str = "",
) -> dict:
    """Find and extract current official evidence for a selected scheme."""

    try:
        api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            raise RuntimeError("TAVILY_API_KEY is missing.")

        if not scheme_name or not scheme_name.strip():
            raise ValueError("scheme_name is required.")

        scheme_name = scheme_name.strip()
        scheme_state = scheme_state.strip()

        seed_domain = get_https_host(official_url)

        trusted_domains = (
            [seed_domain] if seed_domain else []
        )

        if official_url and not seed_domain:
            logger.warning(
                "Ignoring invalid application URL | url=%s",
                official_url,
            )

        field_topics = (
            "latest benefit amount assistance amount subsidy amount; "
            "current interest rate; "
            "maximum and minimum loan amount and loan limit; "
            "application opening date; "
            "application deadline last date and closing date"
        )

        state_context = (
            f" {scheme_state}" if scheme_state else ""
        )

        search_specs = [
            (
                f'"{scheme_name}"{state_context} '
                "benefit amount subsidy assistance latest "
                "official notification",
                None,
            ),
            (
                f'"{scheme_name}"{state_context} '
                "interest rate loan amount maximum limit "
                "latest official guidelines",
                None,
            ),
            (
                f'"{scheme_name}"{state_context} '
                "application opening date deadline last date "
                "latest official notification",
                None,
            ),
        ]

        # Search the selected application's own domain too.
        if seed_domain:
            search_specs.insert(
                0,
                (
                    f'"{scheme_name}" {field_topics}',
                    [seed_domain],
                ),
            )

        logger.info(
            "Tavily scheme research started | scheme=%s | "
            "state=%s | application_domain=%s",
            scheme_name,
            scheme_state or "not specified",
            seed_domain or "not available",
        )

        tavily = TavilyClient(api_key=api_key)

        # Run focused searches concurrently.
        search_tasks = []

        for query, include_domains in search_specs:
            kwargs = {
                "query": query,
                "search_depth": "advanced",
                "max_results": 8,
                "include_answer": False,
                "include_raw_content": True,
            }

            if include_domains:
                kwargs["include_domains"] = include_domains

            search_tasks.append(
                asyncio.to_thread(tavily.search, **kwargs)
            )

        search_responses = await asyncio.gather(
            *search_tasks,
            return_exceptions=True,
        )

        search_results = []
        search_queries = []

        for index, response in enumerate(search_responses):
            if isinstance(response, Exception):
                logger.error(
                    "Tavily search failed | index=%d | error=%s",
                    index,
                    response,
                )
                continue

            search_queries.append(search_specs[index][0])

            search_results.extend(
                response.get("results", [])
            )

        # Deduplicate results by URL.
        unique_results = {}

        for item in search_results:
            url = str(item.get("url") or "").strip()

            if not url:
                continue

            existing = unique_results.get(url)

            if (
                existing is None
                or (item.get("score") or 0)
                > (existing.get("score") or 0)
            ):
                unique_results[url] = item

        official_results = [
            item
            for item in unique_results.values()
            if is_official_source(
                item.get("url", ""),
                trusted_domains,
            )
        ]

        official_results.sort(
            key=lambda item: item.get("score") or 0,
            reverse=True,
        )

        # Direct application URL gets extraction priority.
        extraction_urls = []

        if seed_domain and official_url:
            extraction_urls.append(official_url)

        for item in official_results:
            url = item["url"]

            if url not in extraction_urls:
                extraction_urls.append(url)

        extraction_urls = extraction_urls[:12]

        extracted_by_url = {}

        if extraction_urls:
            try:
                extraction_response = await asyncio.to_thread(
                    tavily.extract,
                    urls=extraction_urls,
                    extract_depth="advanced",
                    format="markdown",
                )

                for item in extraction_response.get("results", []):
                    url = item.get("url")
                    content = item.get("raw_content")

                    if url and content:
                        extracted_by_url[url] = str(content)

                logger.info(
                    "Tavily extraction completed | requested=%d | "
                    "extracted=%d | failed=%d",
                    len(extraction_urls),
                    len(extracted_by_url),
                    len(extraction_response.get("failed_results", [])),
                )

            except Exception:
                logger.exception(
                    "Tavily official page extraction failed."
                )

        # Include only actual extracted page content or raw page content.
        # Search snippets alone are never passed as verification evidence.
        sources = []

        result_by_url = {
            item["url"]: item
            for item in official_results
        }

        for url in extraction_urls:
            content = extracted_by_url.get(url)

            result_item = result_by_url.get(url, {})

            if not content:
                content = result_item.get("raw_content")

            if not content or not str(content).strip():
                logger.warning(
                    "No full page content available | url=%s",
                    url,
                )
                continue

            sources.append({
                "title": (
                    result_item.get("title")
                    or (
                        "Official scheme application page"
                        if url == official_url
                        else "Official scheme source"
                    )
                ),
                "url": url,
                "content": str(content)[:20000],
                "published_date": result_item.get("published_date"),
                "score": result_item.get("score"),
                "is_official_domain": True,
            })

        logger.info(
            "Tavily scheme research completed | scheme=%s | "
            "search_results=%d | official_results=%d | "
            "extracted_sources=%d",
            scheme_name,
            len(unique_results),
            len(official_results),
            len(sources),
        )

        return {
            "query": " | ".join(search_queries),
            "scheme_name": scheme_name,
            "official_url": official_url,
            "total_results": len(unique_results),
            "official_results": len(official_results),
            "extracted_sources": len(sources),
            "sources": sources,
        }

    except ValueError:
        logger.exception(
            "Invalid scheme search request | scheme=%s",
            scheme_name,
        )
        raise

    except Exception:
        logger.exception(
            "Tavily scheme research failed | scheme=%s",
            scheme_name,
        )
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8000,
    )
