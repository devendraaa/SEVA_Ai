import asyncio
import json
import logging
import os
import re
from pathlib import Path
from urllib.parse import urlparse

from agents.state.agent_state import AgentState
from generation.llm.llm import invoke_llm
from observability.tracing import trace_span
from seva_mcp.clients.connection import get_mcp_client

logger = logging.getLogger(__name__)
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


def load_prompt(filename: str) -> str:
    return (PROMPT_DIR / filename).read_text(encoding="utf-8")


def extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def extract_mcp_data(result) -> dict | list:
    if getattr(result, "isError", False):
        raise RuntimeError("MCP tool returned an error.")
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        return structured
    parts = [item.text for item in getattr(result, "content", []) if hasattr(item, "text")]
    if not parts:
        raise ValueError("MCP tool returned no readable content.")
    return extract_json("\n".join(parts))


def extract_llm_content(response) -> str:
    content = response.content
    if isinstance(content, list):
        content = "\n".join(
            block.get("text", str(block)) if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content).strip()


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


def validate_facts(facts: list, sources: list[dict]) -> list[dict]:
    by_url = {s.get("url"): s for s in sources if isinstance(s, dict) and s.get("url")}
    valid = []
    for fact in facts if isinstance(facts, list) else []:
        if not isinstance(fact, dict):
            continue
        url = fact.get("source_url")
        source = by_url.get(url)
        quote = str(fact.get("evidence_quote") or "").strip()
        if not source or not is_official_source(url) or not fact.get("field") or fact.get("value") in (None, "") or len(quote) < 12:
            continue
        valid.append({
            "field": str(fact["field"]), "value": str(fact["value"]),
            "source_title": str(source.get("title") or fact.get("source_title") or ""),
            "source_url": url, "evidence_quote": quote,
            "effective_date": fact.get("effective_date"),
        })
    return valid


def validate_updates(result: dict, sources: list[dict]) -> list[dict]:
    if result.get("discrepancy_found") is not True or str(result.get("confidence", "")).lower() != "high":
        return []
    updates, urls = result.get("updates"), result.get("source_urls")
    if not isinstance(updates, list) or not updates or not isinstance(urls, list) or not urls:
        return []
    returned = {s.get("url") for s in sources if isinstance(s, dict)}
    if not all(isinstance(u, str) and u in returned and is_official_source(u) for u in urls):
        return []
    return [u for u in updates if isinstance(u, dict) and u.get("field") and u.get("new_value") is not None]


async def scheme_freshness_node(state: AgentState) -> dict:
    scheme_id = state.get("selected_scheme_id")
    scheme_name = state.get("selected_scheme_name", "")
    scheme_state = state.get("selected_scheme_state", "")
    query = state.get("query", "")
    rag_context = state.get("detail_context", "")
    fallback = {
        "web_evidence": [], "web_search_query": "", "verification_result": {},
        "verified_facts": [], "verified_updates": [], "freshness_status": "verification_failed",
    }
    if not rag_context.strip():
        logger.warning("Freshness skipped: no Chroma context | scheme_id=%s", scheme_id)
        return {**fallback, "freshness_status": "skipped_no_rag_context"}

    try:
        with trace_span(
            name="scheme-freshness-node",
            input_data={"query": query, "scheme_id": scheme_id, "scheme_name": scheme_name},
            metadata={"verification_method": "chroma_vs_official_web"},
        ) as span:
            async with get_mcp_client() as client:
                result = await client.call_tool("search_scheme_web", {
                    "question": query, "scheme_name": scheme_name,
                    "scheme_state": scheme_state, "rag_context": rag_context,
                })
                web_data = extract_mcp_data(result)
                if not isinstance(web_data, dict):
                    raise ValueError("MCP search response must be an object.")
                all_sources = web_data.get("sources", [])
                official = [s for s in all_sources if isinstance(s, dict) and is_official_source(s.get("url", ""))]
                search_query = str(web_data.get("query", ""))
                logger.info(
                    "Freshness search | scheme_id=%s | query=%s | total=%d | official=%d",
                    scheme_id, search_query, len(all_sources), len(official),
                )
                for source in official:
                    logger.info("Official source | domain=%s | title=%s | url=%s",
                                urlparse(source["url"]).hostname, source.get("title", ""), source["url"])
                if not official:
                    return {**fallback, "web_search_query": search_query, "freshness_status": "no_official_sources"}

                prompt = load_prompt("freshness_node_v1.txt")
                prompt = (prompt.replace("{{SCHEME_ID}}", str(scheme_id or ""))
                    .replace("{{SCHEME_NAME}}", str(scheme_name or ""))
                    .replace("{{SCHEME_STATE}}", str(scheme_state or "Not specified"))
                    .replace("{{QUERY}}", query)
                    .replace("{{RAG_DATA}}", rag_context)
                    .replace("{{WEB_DATA}}", json.dumps(official, ensure_ascii=False)))
                response = await asyncio.to_thread(invoke_llm, prompt)
                verification = extract_json(extract_llm_content(response))
                if not isinstance(verification, dict):
                    raise ValueError("Verification response must be a JSON object.")

                scheme_match = verification.get("scheme_match") is True
                verifier_status = str(verification.get("verification_status", "")).lower()
                facts = validate_facts(verification.get("verified_facts", []), official) if scheme_match else []
                updates = validate_updates(verification, official) if scheme_match else []

                # A genuine unresolved conflict must take precedence over the
                # presence of extracted facts. Never pass those facts to the
                # answer node as verified when the verifier says sources conflict.
                if not scheme_match:
                    status = "scheme_match_not_confirmed"
                    facts = []
                    updates = []
                elif verifier_status == "conflict":
                    status = "conflicting_official_evidence"
                    facts = []
                    updates = []
                elif facts:
                    status = "verified_discrepancy" if updates else "verified_current_facts"
                else:
                    status = "insufficient_verified_evidence"

                logger.info("Verification outcome | scheme_id=%s | status=%s | facts=%d | update_proposals=%d | reason=%s",
                            scheme_id, status, len(facts), len(updates), verification.get("reason", ""))
                output = {
                    "web_evidence": official, "web_search_query": search_query,
                    "verification_result": verification, "verified_facts": facts,
                    # Proposals are exposed to the answer, but never overwrite Chroma here.
                    "verified_updates": updates, "freshness_status": status,
                }
                if span:
                    span.update(output={
                        "freshness_status": status, "total_source_count": len(all_sources),
                        "official_source_count": len(official), "verified_fact_count": len(facts),
                        "verified_update_count": len(updates),
                    })
                return output
    except Exception:
        logger.exception("Scheme freshness verification failed | scheme_id=%s", scheme_id)
        return fallback
