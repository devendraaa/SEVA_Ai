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
from agents.tools.scheme_tool import (
    get_scheme_verification,
    get_verified_updates_db,
    upsert_verified_scheme_facts,
)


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


def is_official_source(
    url: str,
    trusted_domains: list[str] | None = None,
) -> bool:
    """Validate government sources and the selected scheme's seed domain."""

    try:
        parsed = urlparse(url)

        if parsed.scheme != "https" or not parsed.hostname:
            return False

        host = parsed.hostname.lower().rstrip(".")

        if host.endswith(".gov.in") or host.endswith(".nic.in"):
            return True

        domains = [
            d.strip().lower().lstrip(".")
            for d in os.getenv(
                "SEVA_TRUSTED_GOV_DOMAINS", ""
            ).split(",")
            if d.strip()
        ]

        domains.extend(trusted_domains or [])

        return any(
            host == domain or host.endswith("." + domain)
            for domain in domains
        )

    except Exception:
        logger.exception("Official source validation failed.")
        return False


def validate_facts(facts: list, sources: list[dict]) -> list[dict]:
    """Validate dynamic facts independently against official source content."""
    allowed_fields = {
        "benefit_amount",
        "interest_rate",
        "loan_amount",
        "application_start_date",
        "application_deadline",
    }

    try:
        if not isinstance(facts, list) or not facts:
            raise ValueError("No verified facts were supplied.")

        if not isinstance(sources, list):
            raise ValueError("Sources must be supplied as a list.")

        by_url = {
            source.get("url"): source
            for source in sources
            if isinstance(source, dict) and source.get("url")
        }

        valid = []
        rejected = []
        seen_fields = set()

        def normalize(text: str) -> str:
            return " ".join(str(text).casefold().split())

        for index, fact in enumerate(facts):
            field = ""

            try:
                if not isinstance(fact, dict):
                    raise ValueError("Fact must be a dictionary.")

                field = str(fact.get("field") or "").strip()

                if field not in allowed_fields:
                    raise ValueError(
                        f"Unsupported dynamic field: {field}"
                    )

                if field in seen_fields:
                    raise ValueError(
                        f"Duplicate fact field: {field}"
                    )

                url = fact.get("source_url")
                source = by_url.get(url)

                value = fact.get("value")
                original_value = fact.get("original_value")
                updated = fact.get("updated")
                quote = str(
                    fact.get("evidence_quote") or ""
                ).strip()

                if not source or not is_official_source(url):
                    raise ValueError(
                        "No matching valid official source."
                    )

                if value is None or not str(value).strip():
                    raise ValueError("Verified value is missing.")

                if original_value is None:
                    raise ValueError(
                        "Original Chroma value is missing."
                    )

                original_text = str(original_value).strip()

                if (
                    not original_text
                    or original_text.casefold() == "not_available"
                ):
                    raise ValueError(
                        "Original value must come from Chroma."
                    )

                if updated not in ("Yes", "No"):
                    raise ValueError(
                        f"Invalid updated flag: {updated}"
                    )

                if not quote or len(quote) < 12:
                    raise ValueError(
                        "Evidence quote is missing or too short."
                    )

                source_content = str(
                    source.get("content") or ""
                )

                if normalize(quote) not in normalize(source_content):
                    raise ValueError(
                        "Evidence quote does not appear verbatim "
                        "in source content."
                    )

                value_text = str(value).strip()

                # Check that the updated flag agrees with the values.
                # values_differ = (
                #     normalize(original_text) != normalize(value_text)
                # )

                # expected_updated = "Yes" if values_differ else "No"

                # if updated != expected_updated:
                #     raise ValueError(
                #         "Updated flag does not match the original "
                #         "and verified values."
                #     )

                valid.append({
                    "field": field,
                    "original_value": original_text,
                    "value": value_text,
                    "updated": updated,
                    "source_title": str(
                        source.get("title")
                        or fact.get("source_title")
                        or ""
                    ),
                    "source_url": url,
                    "evidence_quote": quote,
                    "effective_date": fact.get("effective_date"),
                })

                seen_fields.add(field)

            except Exception as fact_error:
                rejected.append(field or f"index_{index}")

                logger.warning(
                    "Verified fact rejected | field=%s | reason=%s",
                    field or f"index_{index}",
                    fact_error,
                )

        logger.info(
            "Verified fact validation completed | "
            "received=%d | valid=%d | rejected=%d | fields=%s",
            len(facts),
            len(valid),
            len(rejected),
            [fact["field"] for fact in valid],
        )

        if rejected:
            logger.warning(
                "Some verified facts were rejected | fields=%s",
                rejected,
            )

        return valid

    except Exception:
        logger.exception(
            "Verified fact validation could not be completed."
        )
        raise


def validate_coverage(
    verification: dict,
    facts: list[dict],
) -> bool:
    """Validate coverage for only the applicable dynamic fields."""
    allowed_fields = {
        "benefit_amount",
        "interest_rate",
        "loan_amount",
        "application_start_date",
        "application_deadline",
    }

    try:
        if verification.get("coverage_complete") is not True:
            logger.warning(
                "Verifier reported incomplete scheme coverage."
            )
            return False

        coverage = verification.get("coverage")

        if not isinstance(coverage, list) or not coverage:
            logger.warning(
                "Verification coverage list is missing or empty."
            )
            return False

        if not str(
            verification.get("coverage_summary") or ""
        ).strip():
            logger.warning(
                "Verification coverage summary is missing."
            )
            return False

        seen_fields = set()
        verified_fields = set()

        for item in coverage:
            if not isinstance(item, dict):
                logger.warning("Invalid coverage entry.")
                return False

            field = str(item.get("field") or "").strip()
            status = item.get("status")
            reason = str(item.get("reason") or "").strip()

            if field not in allowed_fields:
                logger.warning(
                    "Unsupported coverage field | field=%s",
                    field,
                )
                return False

            if field in seen_fields:
                logger.warning(
                    "Duplicate coverage field | field=%s",
                    field,
                )
                return False

            seen_fields.add(field)

            if status not in (
                "verified",
                "not_applicable",
            ):
                logger.warning(
                    "Unverified coverage field | field=%s | status=%s",
                    field,
                    status,
                )
                return False

            if not reason:
                logger.warning(
                    "Coverage reason missing | field=%s",
                    field,
                )
                return False

            if status == "verified":
                verified_fields.add(field)

        fact_fields = {
            fact["field"]
            for fact in facts
        }

        # Every verified coverage entry must have a validated fact,
        # and every validated fact must have verified coverage.
        if fact_fields != verified_fields:
            logger.warning(
                "Coverage and verified facts do not match | "
                "coverage_fields=%s | fact_fields=%s",
                sorted(verified_fields),
                sorted(fact_fields),
            )
            return False

        if not verified_fields:
            logger.warning(
                "No dynamic fields were verified."
            )
            return False

        logger.info(
            "Scheme coverage validated | "
            "applicable_fields=%d | verified_fields=%d",
            len(coverage),
            len(verified_fields),
        )

        return True

    except Exception:
        logger.exception(
            "Scheme coverage validation failed."
        )
        return False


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

def load_cached_scheme_facts(
    scheme_id: str,
    snapshot_id: str,
) -> list[dict]:
    """Load facts belonging to one specific verification snapshot."""
    try:
        if not scheme_id or not snapshot_id:
            raise ValueError("scheme_id and snapshot_id are required.")

        db = get_verified_updates_db()

        result = db.get(
            where={
                "$and": [
                    {"scheme_id": scheme_id},
                    {"record_type": "fact"},
                    {"snapshot_id": snapshot_id},
                ]
            },
            include=["metadatas"],
        )

        facts = []

        for metadata in result.get("metadatas") or []:
            if not metadata:
                continue

            facts.append({
                "field": metadata.get("field", ""),
                "value": metadata.get("verified_value", ""),
                "original_value": metadata.get(
                    "original_value", "not_available"
                ),
                "updated": metadata.get("updated", "No"),
                "source_url": metadata.get("source_url", ""),
                "evidence_quote": metadata.get("evidence_quote", ""),
                "effective_date": metadata.get("effective_date"),
            })

        logger.info(
            "Cached snapshot facts loaded | scheme_id=%s | "
            "snapshot_id=%s | facts=%d",
            scheme_id, snapshot_id, len(facts),
        )

        return facts

    except Exception:
        logger.exception(
            "Failed to load cached snapshot facts | "
            "scheme_id=%s | snapshot_id=%s",
            scheme_id, snapshot_id,
        )
        raise

async def scheme_freshness_node(state: AgentState) -> dict:
    scheme_id = state.get("selected_scheme_id")
    scheme_name = state.get("selected_scheme_name", "")
    scheme_state = state.get("selected_scheme_state", "")
    official_url = state.get("selected_scheme_apply_url", "")
    trusted_domains = []

    if official_url:
        official_host = urlparse(official_url).hostname

        if official_host:
            trusted_domains.append(
                official_host.lower().rstrip(".")
            )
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
        # Check whether a valid 30-day verification snapshot exists.
        snapshot = await asyncio.to_thread(
            get_scheme_verification,
            scheme_id,
        )

        if snapshot.get("valid"):
            active_snapshot_id = (
                snapshot.get("metadata", {}).get("snapshot_id")
            )

            cached_facts = await asyncio.to_thread(
                load_cached_scheme_facts,
                scheme_id,
                active_snapshot_id,
            )

            if cached_facts:
                cached_updates = [
                    {
                        "field": fact["field"],
                        "old_value": fact["original_value"],
                        "new_value": fact["value"],
                    }
                    for fact in cached_facts
                    if fact.get("updated") == "Yes"
                ]

                logger.info(
                    "Using cached verification | scheme_id=%s | facts=%d",
                    scheme_id,
                    len(cached_facts),
                )

                return {
                    "web_evidence": [],
                    "web_search_query": "",
                    "verification_result": {
                        "verification_status": "verified",
                        "reason": "Using valid 30-day ChromaDB verification snapshot.",
                    },
                    "verified_facts": cached_facts,
                    "verified_updates": cached_updates,
                    "freshness_status": "cached_verified_facts",
                }

            logger.warning(
                "Valid snapshot has no stored facts; performing fresh search | "
                "scheme_id=%s",
                scheme_id,
            )

        else:
            logger.info(
                "No valid snapshot; performing fresh verification | scheme_id=%s",
                scheme_id,
            )

        with trace_span(

            name="scheme-freshness-node",
            input_data={"query": query, "scheme_id": scheme_id, "scheme_name": scheme_name},
            metadata={"verification_method": "chroma_vs_official_web"},
        ) as span:
            async with get_mcp_client() as client:
                result = await client.call_tool(
                    "search_scheme_web",
                    {
                        "question": query,
                        "scheme_name": scheme_name,
                        "scheme_state": scheme_state,
                        "official_url": official_url,
                    },
                )
                web_data = extract_mcp_data(result)
                if not isinstance(web_data, dict):
                    raise ValueError("MCP search response must be an object.")
                all_sources = web_data.get("sources", [])
                official = [
                            source
                            for source in all_sources
                            if (
                                isinstance(source, dict)
                                and is_official_source(
                                    source.get("url", ""),
                                    trusted_domains,
                                )
                                and source.get("content")
                            )
                        ]

                logger.info(
                    "Selected scheme | name=%s | application_url=%s",
                    state.get("selected_scheme_name"),
                    state.get("selected_scheme_apply_url"),
                )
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

                prompt = load_prompt("freshness_node_v2.txt")
                prompt = (
                    prompt
                    .replace("{{SCHEME_ID}}", str(scheme_id or ""))
                    .replace("{{SCHEME_NAME}}", str(scheme_name or ""))
                    .replace("{{SCHEME_STATE}}", str(scheme_state or "Not specified"))
                    .replace("{{QUERY}}", str(query or ""))
                    .replace("{{RAG_CONTEXT}}", rag_context)
                    .replace(
                        "{{WEB_DATA}}",
                        json.dumps(official, ensure_ascii=False),
                    )
                )
                response = await asyncio.to_thread(invoke_llm, prompt)
                verification = extract_json(extract_llm_content(response))
                if not isinstance(verification, dict):
                    raise ValueError("Verification response must be a JSON object.")


                scheme_match = verification.get("scheme_match") is True
                verifier_status = str(
                    verification.get("verification_status", "")
                ).lower()

                raw_facts = verification.get("verified_facts", [])

                facts = (
                    validate_facts(raw_facts, official)
                    if scheme_match and isinstance(raw_facts, list) and raw_facts
                    else []
                )

                coverage_complete = (
                    validate_coverage(verification, facts)
                    if scheme_match and verifier_status == "verified"
                    else False
                )

                updates = [
                    {
                        "field": fact["field"],
                        "old_value": fact["original_value"],
                        "new_value": fact["value"],
                    }
                    for fact in facts
                    if fact["updated"] == "Yes"
                ]

                if not scheme_match:
                    status = "scheme_match_not_confirmed"
                    facts = []
                    updates = []

                elif verifier_status == "conflict":
                    status = "conflicting_official_evidence"
                    facts = []
                    updates = []

                elif coverage_complete and facts:
                    status = (
                        "verified_discrepancy"
                        if updates
                        else "verified_current_facts"
                    )

                elif facts:
                    status = "partial_verified_facts"


                else:
                    status = "insufficient_verified_evidence"

                # Preserve the LLM's original verification claim.
                verification["model_verification_status"] = verifier_status

                # Expose only the application-validated outcome.
                verification["verification_status"] = (
                    "verified"
                    if status in (
                        "verified_discrepancy",
                        "verified_current_facts",
                    )
                    else status
                )

                verification["coverage_complete"] = coverage_complete
                verification["validated_fact_count"] = len(facts)

                logger.info(
                    "Verification outcome | scheme_id=%s | status=%s | "

                    "coverage_complete=%s | facts=%d | updates=%d | reason=%s",
                    scheme_id,
                    status,
                    coverage_complete,
                    len(facts),
                    len(updates),
                    verification.get("reason", ""),
                )


                snapshot_persisted = False

                if (
                    scheme_id
                    and scheme_match
                    and verifier_status == "verified"
                    and coverage_complete is True
                    and facts
                    and status in (
                        "verified_discrepancy",
                        "verified_current_facts",
                    )
                ):
                    try:
                        await asyncio.to_thread(
                            upsert_verified_scheme_facts,
                            scheme_id,
                            facts,
                        )

                        snapshot_persisted = True

                        logger.info(
                            "Complete verification snapshot persisted | "
                            "scheme_id=%s | facts=%d",
                            scheme_id,
                            len(facts),
                        )

                    except Exception:
                        # Current verified evidence can still answer this request,
                        # but a failed write must not be treated as a cached snapshot.
                        logger.exception(
                            "Failed to persist verification snapshot | scheme_id=%s",
                            scheme_id,
                        )
                else:
                    logger.info(
                        "Snapshot persistence skipped | scheme_id=%s | "
                        "status=%s | coverage_complete=%s | facts=%d",
                        scheme_id,
                        status,
                        coverage_complete,
                        len(facts),
                    )

                verification["snapshot_persisted"] = snapshot_persisted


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
