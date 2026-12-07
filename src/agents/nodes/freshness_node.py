
import json
import logging
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from agents.state.agent_state import AgentState
from seva_mcp.clients.connection import get_mcp_client
from generation.llm.llm import invoke_llm
from observability.tracing import trace_span

logger = logging.getLogger(__name__)

PROMPT_DIR = Path(r"G:\SEVA_Ai\SEVA_Ai\src\agents\prompts")


def load_prompt(filename: str) -> str:
    try:
        return (PROMPT_DIR / filename).read_text(encoding="utf-8")
    except Exception:
        logger.exception("Prompt loading failed: %s", filename)
        raise


def extract_json(text: str) -> dict:
    """Extract JSON from an LLM or MCP text response."""

    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    return json.loads(text)


def extract_mcp_data(result) -> dict | list:
    """Extract structured data from an MCP CallToolResult."""

    if getattr(result, "isError", False):
        raise RuntimeError("MCP tool returned an error.")

    structured = getattr(result, "structuredContent", None)

    if structured is not None:
        return structured

    content = getattr(result, "content", [])

    text_parts = [
        item.text
        for item in content
        if hasattr(item, "text")
    ]

    if not text_parts:
        raise ValueError("MCP tool returned no readable content.")

    return extract_json("\n".join(text_parts))


def extract_llm_content(response) -> str:
    """Normalize LangChain LLM response content."""

    content = response.content

    if isinstance(content, list):
        content = "\n".join(
            block.get("text", str(block))
            if isinstance(block, dict)
            else str(block)
            for block in content
        )

    return str(content).strip()


def get_evidence_sources(web_data: dict | list) -> list[dict]:
    """Normalize the evidence records returned by web search."""

    if isinstance(web_data, list):
        return web_data

    if isinstance(web_data, dict):
        sources = (
            web_data.get("sources")
            or web_data.get("results")
            or web_data.get("evidence")
            or []
        )

        if isinstance(sources, list):
            return sources

    return []


def is_official_source(url: str) -> bool:
    """Check whether a URL belongs to an allowed government domain."""

    try:
        hostname = (urlparse(url).hostname or "").lower()

        if not hostname:
            return False

        configured_domains = os.getenv(
            "SEVA_TRUSTED_GOV_DOMAINS",
            "gov.in,nic.in",
        )

        trusted_domains = [
            domain.strip().lower()
            for domain in configured_domains.split(",")
            if domain.strip()
        ]

        return any(
            hostname == domain or hostname.endswith("." + domain)
            for domain in trusted_domains
        )

    except Exception:
        logger.exception("Source URL validation failed.")
        return False


def validate_updates(
    verification: dict,
    evidence_sources: list[dict],
) -> tuple[bool, list[dict]]:
    """Validate LLM findings and supporting official source URLs."""

    if not verification.get("discrepancy_found"):
        return False, []

    if verification.get("confidence") != "high":
        return False, []

    updates = verification.get("updates", [])

    if not isinstance(updates, list) or not updates:
        return False, []

    source_urls = verification.get("source_urls", [])

    if not isinstance(source_urls, list) or not source_urls:
        return False, []

    evidence_urls = {
        source.get("url")
        for source in evidence_sources
        if isinstance(source, dict) and source.get("url")
    }

    # Every cited URL must be present in the actual search results
    # and belong to an allowed government domain.
    valid_sources = [
        url for url in source_urls
        if (
            isinstance(url, str)
            and url in evidence_urls
            and is_official_source(url)
        )
    ]

    if len(valid_sources) != len(source_urls):
        logger.warning(
            "Update rejected: one or more supporting sources are not trusted."
        )
        return False, []

    return True, updates


async def scheme_freshness_node(state: AgentState) -> dict:
    """Verify existing Chroma context against current government web evidence."""

    scheme_id = state.get("selected_scheme_id")
    scheme_name = state.get("selected_scheme_name")
    query = state.get("query", "")

    # Use the context produced by the existing retrieval node.
    rag_context = state.get("detail_context", "")

    fallback = {
        "web_evidence": [],
        "verification_result": {},
        "verified_updates": [],
        "freshness_status": "verification_failed",
    }

    if not rag_context:
        logger.warning(
            "Freshness verification skipped: no retrieved detail context."
        )
        return {
            **fallback,
            "freshness_status": "skipped_no_rag_context",
        }

    try:
        with trace_span(
            name="scheme-freshness-node",
            input_data={
                "query": query,
                "scheme_id": scheme_id,
            },
            metadata={
                "verification_method": "rag_vs_official_web",
            },
        ) as span:

            logger.info(
                "Scheme freshness verification started | scheme_id=%s",
                scheme_id,
            )

            async with get_mcp_client() as client:

                # 1. Search the web using MCP.
                web_result = await client.call_tool(
                    "search_scheme_web",
                    {
                        "question": query,
                        "rag_context": rag_context,
                    },
                )

                web_data = extract_mcp_data(web_result)
                evidence_sources = get_evidence_sources(web_data)

                if not evidence_sources:
                    logger.warning(
                        "No web evidence returned | scheme_id=%s",
                        scheme_id,
                    )

                    return {
                        **fallback,
                        "freshness_status": "no_web_evidence",
                    }

                # 2. Compare existing RAG context with web evidence.
                prompt = load_prompt("freshness_node_v1.txt")

                prompt = (
                    prompt
                    .replace("{{SCHEME_ID}}", str(scheme_id or ""))
                    .replace("{{SCHEME_NAME}}", str(scheme_name or ""))
                    .replace("{{QUERY}}", query)
                    .replace("{{RAG_DATA}}", rag_context)
                    .replace(
                        "{{WEB_DATA}}",
                        json.dumps(web_data, ensure_ascii=False),
                    )
                )

                import asyncio

                response = await asyncio.to_thread(
                    invoke_llm,
                    prompt,
                )

                verification = extract_json(
                    extract_llm_content(response)
                )

                if not isinstance(verification, dict):
                    raise ValueError(
                        "LLM verification response must be a JSON object."
                    )

                # 3. Validate discrepancy and official supporting sources.
                should_update, updates = validate_updates(
                    verification,
                    evidence_sources,
                )

                update_result = None
                freshness_status = "checked"

                if should_update:
                    try:
                        update_result = await client.call_tool(
                            "update_scheme_chroma",
                            {
                                "scheme_id": scheme_id,
                                "updates": updates,
                                "sources": evidence_sources,
                            },
                        )

                        if getattr(update_result, "isError", False):
                            raise RuntimeError(
                                "MCP Chroma update tool returned an error."
                            )

                        freshness_status = "updated"

                        logger.info(
                            "Verified scheme updates submitted | scheme_id=%s",
                            scheme_id,
                        )

                    except Exception:
                        logger.exception(
                            "Verified update failed | scheme_id=%s",
                            scheme_id,
                        )
                        freshness_status = "update_failed"

                else:
                    logger.info(
                        "No eligible Chroma update | scheme_id=%s",
                        scheme_id,
                    )

                result = {
                    "web_evidence": evidence_sources,
                    "verification_result": verification,
                    "verified_updates": updates if should_update else [],
                    "freshness_status": freshness_status,
                }

                if span:
                    span.update(
                        output={
                            "freshness_status": freshness_status,
                            "evidence_count": len(evidence_sources),
                            "updates_count": len(result["verified_updates"]),
                        }
                    )

                return result

    except Exception:
        logger.exception(
            "Scheme freshness verification failed | scheme_id=%s",
            scheme_id,
        )

        # Preserve the original detail_context in graph state.
        # The answer node can continue using normal RAG information.
        return fallback
