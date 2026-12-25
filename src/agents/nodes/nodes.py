import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage
from functools import lru_cache
from google import genai

from agents.state.agent_state import AgentState
from generation.llm.llm import invoke_llm
from agents.tools.scheme_tool import search_schemes, get_detail_db, get_discovery_db
from retrieval.details_ret.metadata_filter import retrieve_scheme_details
from src.agents.constants.assistance_categories import ASSISTANCE_CATEGORIES
from observability.tracing import trace_span
import os


logger = logging.getLogger(__name__)

PROMPT_DIR = Path(r"G:\SEVA_Ai\SEVA_Ai\src\agents\prompts")

class AnswerItem(BaseModel):
    label: str = ""
    value: str = ""
    details: str = ""

class AnswerSection(BaseModel):
    title: str
    type: Literal["list", "steps", "text"] = "list"
    items: list[AnswerItem] = Field(default_factory=list)
    content: str = ""

class SchemeAnswer(BaseModel):
    type: Literal[
        "eligibility", "benefits", "documents",
        "application_steps", "financial_details",
        "dates", "overview", "eligibility_assessment"
    ]
    title: str
    intro: str = ""
    sections: list[AnswerSection] = Field(default_factory=list)
    summary: str = ""

class AnswerSource(BaseModel):
    title: str = ""
    url: str
    evidence_quote: str = ""

class AnswerVerification(BaseModel):
    status: str
    message: str = ""
    checked_at: str | None = None
    sources: list[AnswerSource] = Field(default_factory=list)

class SchemeAnswerResponse(BaseModel):
    schema_version: str = "1.0"
    scheme: dict
    answer: SchemeAnswer
    verification: AnswerVerification
    data_provenance: dict

class SchemeCard(BaseModel):
    rank: int
    scheme_id: str
    name: str
    description: str = ""
    benefits: list[str] = Field(default_factory=list)
    eligibility: list[str] = Field(default_factory=list)
    application_url: str = ""

    classification: str = ""
    classification_reason: str = ""
    assistance_categories: list[str] = Field(default_factory=list)

class AssistanceCategoryCard(BaseModel):
    rank: int
    category_id: str
    name: str
    scheme_count: int

class SchemeDiscoveryResponse(BaseModel):
    schema_version: str = "1.0"
    query: str
    title: str = "Government Schemes"
    categories: list[AssistanceCategoryCard] = Field(default_factory=list)
    schemes: list[SchemeCard] = Field(default_factory=list)
    selection_stage: str = "category"
    selection_instruction: str = (
        "Reply with a category number to view schemes."
    )

def load_prompt(filename: str) -> str:
    try:
        return (PROMPT_DIR / filename).read_text(encoding="utf-8")
    except Exception:
        logger.exception("Prompt loading failed: %s", filename)
        raise

class IntentResult(BaseModel):
    intent: Literal[
        "scheme_discovery",
        "scheme_details",
        "eligibility_check",
        "scheme_comparison",
        "hospital_search",
        "general",
    ]

class QueryEntities(BaseModel):
    age: int | None = None
    occupation: str | None = None
    location: str | None = None
    scheme_name: str | None = None

class QueryUnderstanding(BaseModel):
    rewritten_query: str
    entities: QueryEntities
    missing_information: list[str] = Field(default_factory=list)

# --------------------------------------------------
# GEMINI DECISION 2
# --------------------------------------------------

DECISION_MODEL = "gemini-decision-2"

DECISION_CRITERIA = {
    "acknowledgement": (
        "Simple standalone acknowledgement or thanks, "
        "not an answer to a previous assistant question."
    ),
    "scheme_discovery": "User wants to discover government schemes.",
    "scheme_details": "User asks about government scheme details.",
    "eligibility_check": "User asks about scheme eligibility.",
    "scheme_comparison": "User wants to compare schemes.",
    "hospital_search": "User wants to find hospitals.",
    "general": "General conversation or other questions.",
}


@lru_cache(maxsize=1)
def get_decision_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

    return genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta"},
    )

def decision_intent_node(state: AgentState) -> dict:
    query = str(state.get("query", "")).strip()

    try:
        response = get_decision_client().decisions.create(
            model=DECISION_MODEL,
            input=query,
            questions={
                "intent": {
                    "type": "choice",
                    "instructions": (
                        "Classify the user's current message. "
                        "Use conversation context where available. "
                        "Do not classify an answer to a previous "
                        "assistant question as an acknowledgement."
                    ),
                    "criteria": DECISION_CRITERIA,
                }
            },
        )

        decision = (response.answers or {}).get("intent")

        if not decision:
            raise ValueError("Decision response is empty.")

        intent = decision.choice
        confidence = float(decision.confidence or 0)

        logger.info(
            "Gemini Decision | intent=%s | confidence=%.3f",
            intent,
            confidence,
        )

        if intent == "acknowledgement" and confidence >= 0.80:
            answer = "Got it! You can ask me whenever you're ready."

            return {
                "decision_route": "acknowledgement",
                "decision_intent": intent,
                "decision_confidence": confidence,
                "answer": answer,
                "messages": [AIMessage(content=answer)],
            }

        if intent not in DECISION_CRITERIA or confidence < 0.70:
            return {"decision_route": "fallback"}

        return {
            "decision_route": "continue",
            "decision_intent": intent,
            "decision_confidence": confidence,
            "intent": intent,
        }

    except Exception:
        logger.exception("Gemini Decision failed.")
        return {"decision_route": "fallback"}

def classify_intent(state: AgentState) -> dict:
    try:
        prompt = load_prompt("intent_classification_v1.txt")
        prompt = prompt.replace("{query}", state["query"])

        response = invoke_llm(prompt)
        result = IntentResult.model_validate_json(response.content)

        logger.info("Intent classified: %s", result.intent)

        return {"intent": result.intent}

    except Exception:
        logger.exception("Intent classification failed.")
        raise

def understand_query(state: AgentState) -> dict:
    try:
        prompt = load_prompt("query_understanding_v2.txt")

        profile = {
            "{user_state}": state.get("user_state") or "Not provided",
            "{user_category}": state.get("user_category") or "Not provided",
            "{user_occupation}": state.get("user_occupation") or "Not provided",
            "{intent}": state["intent"],
            "{query}": state["query"],
        }

        for key, value in profile.items():
            prompt = prompt.replace(key, str(value))

        # Add selected scheme context when available.
        if state.get("scheme_selected"):
            prompt = prompt.replace(
                "USER QUERY:",
                (
                    f"SELECTED SCHEME: {state['selected_scheme_name']}\n"
                    f"SELECTED SCHEME ID: {state['selected_scheme_id']}\n"
                    "USER QUERY:"
                ),
            )

        response = invoke_llm(prompt)
        result = QueryUnderstanding.model_validate_json(response.content)

        logger.info(
            "Query understanding completed | intent=%s | "
            "profile_applied=%s | rewritten_query=%s",
            state["intent"],
            any(state.get(key) for key in (
                "user_state",
                "user_category",
                "user_occupation",
            )),
            result.rewritten_query,
        )

        return {
            "rewritten_query": result.rewritten_query,
            "entities": result.entities.model_dump(),
            "missing_information": result.missing_information,
        }

    except Exception:
        logger.exception("Query understanding failed.")
        raise

def check_scheme_selection(state: AgentState) -> dict:
    """Handle category selection followed by scheme selection."""

    try:
        query = str(state.get("query", "")).strip()

        # Once a scheme is selected, treat every non-numeric message
        # as a question about that scheme. This bypasses discovery LLMs.
        if not query.isdigit():
            if state.get("scheme_selected") and state.get("selected_scheme_id"):
                return {
                    "selection_confirmed": False,
                    "selection_error": False,
                    "selected_scheme_question": query,
                }

            return {"selection_confirmed": False, "selection_error": False}

        rank = int(query)
        selection_stage = state.get("selection_stage", "")

        # --------------------------------------------------
        # STAGE 1: CATEGORY SELECTION
        # --------------------------------------------------
        if selection_stage == "category":

            categories = state.get(
                "available_assistance_categories", []
            )

            if not categories or rank < 1 or rank > len(categories):
                answer = (
                    f"Please select a valid category number "
                    f"between 1 and {len(categories)}."
                )

                return {
                    "selection_confirmed": False,
                    "selection_error": True,
                    "answer": answer,
                    "messages": [AIMessage(content=answer)],
                }

            selected_category = categories[rank - 1]

            category_name = selected_category.replace(
                "_", " "
            ).title()

            schemes = state.get("assistance_groups", {}).get(
                selected_category, []
            )

            logger.info(
                "Assistance category selected | category=%s | schemes=%d",
                selected_category,
                len(schemes),
            )

            answer = (
                f"You selected **{category_name}**.\n"
                f"Found {len(schemes)} relevant schemes.\n\n"
                "Here are the schemes available in this category:"
            )

            return {
                "selection_stage": "scheme",
                "selected_assistance_category": selected_category,
                "selection_confirmed": False,
                "selection_error": False,
                "answer": answer,
                "messages": [AIMessage(content=answer)],
            }

        # --------------------------------------------------
        # STAGE 2: SCHEME SELECTION
        # --------------------------------------------------
        if selection_stage == "scheme":

            data = json.loads(state.get("tool_result") or "{}")
            results = data.get("results", [])

            scheme = next(
                (
                    item for item in results
                    if item.get("rank") == rank
                ),
                None,
            )

            if not scheme:
                answer = (
                    f"Please select a valid scheme number "
                    f"between 1 and {len(results)}."
                )

                return {
                    "selection_confirmed": False,
                    "selection_error": True,
                    "answer": answer,
                    "messages": [AIMessage(content=answer)],
                }

            profile = scheme.get("profile", "")
            name = (
                scheme.get("scheme_name")
                or profile.split("\n")[0]
                .replace("Scheme: ", "")
            )

            application_urls = scheme.get("application_urls") or []

            selected_scheme_apply_url = next(
                (
                    url for url in application_urls
                    if isinstance(url, str)
                    and url.startswith("https://")
                ),
                "",
            )

            answer = (
                f"You selected **{name}**.\n"
                "You can now ask questions about this scheme."
            )

            logger.info(
                "Scheme selected | scheme_id=%s | category=%s",
                scheme["scheme_id"],
                state.get("selected_assistance_category"),
            )

            return {
                "selection_confirmed": True,
                "selection_error": False,
                "scheme_selected": True,
                "selection_stage": "details",
                "selected_scheme_id": scheme["scheme_id"],
                "selected_scheme_name": name,
                "selected_scheme_apply_url": selected_scheme_apply_url,
                "selected_scheme_question": (
                    "Give a brief overview of this selected government scheme. "
                    "Explain its main purpose and intended beneficiaries in a few sentences. "
                    "Do not provide detailed benefits, eligibility conditions, required documents, "
                    "or application steps. End by inviting the user to ask a question about the scheme."
                ),
                "answer": answer,
                "messages": [AIMessage(content=answer)],
                "tool_result": "",
            }

        return {
            "selection_confirmed": False,
            "selection_error": False,
        }

    except (ValueError, TypeError, KeyError) as exc:
        logger.warning("Invalid scheme selection: %s", exc)

        return {
            "selection_confirmed": False,
            "selection_error": False,
        }

    except Exception:
        logger.exception("Scheme selection failed.")
        raise

def route_intent(state: AgentState) -> str:
    try:
        # Do not run discovery again after a scheme has been selected.
        if state.get("scheme_selected"):
            return "selected_scheme_help"

        scheme_intents = {
            "scheme_discovery",
            "scheme_details",
            "eligibility_check",
            "scheme_comparison",
        }

        return (
            "scheme_search"
            if state["intent"] in scheme_intents
            else "general_help"
        )

    except Exception:
        logger.exception("Intent routing failed.")
        raise

def scheme_search_node(state: AgentState) -> dict:
    """Retrieve and deduplicate scheme candidates for classification."""

    try:
        query = state["query"]
        retrieval_query = state.get("rewritten_query") or query
        user_state = state["user_state"]

        logger.info(
            "Scheme retrieval started | state=%s | query=%s",
            user_state,
            retrieval_query,
        )

        # 1. Retrieve schemes using the existing search tool.
        result = json.loads(
            search_schemes.invoke({
                "query": retrieval_query,
                "user_state": user_state,
                "user_category": state.get("user_category") or "",
                "user_occupation": state.get("user_occupation") or "",
            })
        )

        # 2. Deduplicate by scheme_id while preserving retrieval order.
        unique_schemes = []
        seen_ids = set()

        for scheme in result.get("results", []):
            scheme_id = scheme.get("scheme_id")

            if not scheme_id or scheme_id in seen_ids:
                continue

            seen_ids.add(scheme_id)
            unique_schemes.append(scheme)

        # 3. Keep top 10 candidates.
        candidates = unique_schemes[:10]

        # 4. Assign consistent ranks.
        for rank, scheme in enumerate(candidates, start=1):
            scheme["rank"] = rank

        logger.info(
            "Scheme retrieval completed | retrieved=%d | "
            "unique=%d | candidates=%d",
            len(result.get("results", [])),
            len(unique_schemes),
            len(candidates),
        )

        # 5. Preserve the complete candidate data for numeric selection.
        result["results"] = candidates

        # 6. Return candidates for the classification node.
        return {
            "scheme_candidates": candidates,
            "tool_result": json.dumps(result, ensure_ascii=False),
            "classification_status": "pending",
            "classification_error": "",
        }

    except Exception:
        logger.exception("Scheme search failed.")
        raise

def selected_scheme_retrieval_node(state: AgentState) -> dict:
    """Retrieve question-relevant chunks, restricted to the selected scheme."""

    scheme_id = state["selected_scheme_id"]
    query = (
        state.get("selected_scheme_question")
        or state.get("query", "").strip()
        or f"Overview and details of {state.get('selected_scheme_name', 'the selected scheme')}"
    )

    try:
        logger.info(
            "Selected scheme query retrieval started | scheme_id=%s | query=%s",
            scheme_id,
            query,
        )

        detail_db = get_detail_db()
        discovery_db = get_discovery_db()

        with trace_span(
            name="scheme-detail-retrieval",
            input_data={
                "scheme_id": scheme_id,
                "query": query,
                "top_k": 8,
            },
            metadata={
                "retrieval_method": "dual_collection_scheme_filtered_similarity_search",
                "experiment_version": os.getenv(
                    "SEVA_EXPERIMENT_VERSION", "baseline"
                ),
            },
        ) as span:

            result = retrieve_scheme_details(
                scheme_id=scheme_id,
                detail_db=detail_db,
                discovery_db=discovery_db,
                query=query,
                k=8,
            )

            detail_documents = result["documents"]

            context = "\n\n".join(
                (
                    f"Section: "
                    f"{doc['metadata'].get('source_field') or doc['metadata'].get('child_type') or doc['metadata'].get('section') or 'General'}\n"
                    f"{doc['page_content']}"
                )
                for doc in detail_documents
            )

            if span:
                span.update(
                    output={
                        "chunk_count": len(detail_documents),
                        "primary_collection": result["primary_collection"],
                        "source_field_counts": result["source_field_counts"],
                        "retrieval_latency_seconds": result["latency"],
                        "scheme_id_filter": scheme_id,
                    }
                )

        logger.info(
            "Selected scheme query retrieval completed | "
            "scheme_id=%s | chunks=%d | latency=%.4fs",
            scheme_id,
            len(detail_documents),
            result["latency"],
        )

        return {
            "selected_scheme_question": query,
            "detail_retrieval_query": query,
            "detail_context": context,
            "detail_documents": detail_documents,
        }

    except Exception:
        logger.exception(
            "Selected scheme query retrieval failed | scheme_id=%s",
            scheme_id,
        )
        raise


def format_scheme_answer(answer_data: dict) -> str:
    """Render the structured scheme answer as readable Markdown for chat."""

    answer = answer_data.get("answer") or {}
    if not isinstance(answer, dict):
        return str(answer)

    lines = [f"## {answer.get('title') or 'Scheme information'}"]

    intro = (answer.get("intro") or "").strip()
    if intro:
        lines.extend(["", intro])

    for section in answer.get("sections") or []:
        if not isinstance(section, dict):
            continue

        section_title = (section.get("title") or "").strip()
        if section_title:
            lines.extend(["", f"### {section_title}"])

        section_type = section.get("type", "list")
        for item in section.get("items") or []:
            if not isinstance(item, dict):
                continue

            label = (item.get("label") or "").strip()
            value = (item.get("value") or "").strip()
            details = (item.get("details") or "").strip()

            if section_type == "steps":
                text = " ".join(part for part in (label, value) if part)
                if details:
                    text = f"{text} — {details}" if text else details
                if text:
                    lines.append(f"1. {text}")
            else:
                text = f"**{label}:** {value}" if label and value else (label or value)
                if details:
                    text = f"{text} — {details}" if text else details
                if text:
                    lines.append(f"- {text}")

        section_content = (section.get("content") or "").strip()
        if section_content:
            lines.extend(["", section_content])

    summary = (answer.get("summary") or "").strip()
    if summary:
        lines.extend(["", f"**Summary:** {summary}"])

    return "\n".join(lines).strip()


def selected_scheme_answer_node(state: AgentState) -> dict:
    """Generate a structured scheme answer for frontend rendering."""
    try:
        scheme_name = state["selected_scheme_name"]
        scheme_id = state["selected_scheme_id"]
        query = (
            state.get("selected_scheme_question")
            or state["query"]
        )
        context = state.get("detail_context", "")

        detail_documents = state.get("detail_documents", [])

        source_field_counts = {}

        for doc in detail_documents:
            metadata = doc.get("metadata", {})
            source_field = (
                metadata.get("source_field")
                or metadata.get("child_type")
                or "unknown"
            )

            source_field_counts[source_field] = (
                source_field_counts.get(source_field, 0) + 1
            )

        logger.info(
            "Selected scheme context diagnostics | "
            "scheme_id=%s | chunks=%d | context_chars=%d | "
            "source_fields=%s",
            scheme_id,
            len(detail_documents),
            len(context),
            source_field_counts,
        )

        verified_facts = state.get("verified_facts", [])
        verified_updates = state.get("verified_updates", [])
        verification_result = state.get("verification_result", {})
        freshness_status = state.get("freshness_status", "not_checked")

        prompt = load_prompt("select_scheme_node_v1.txt")
        replacements = {
            "{scheme_name}": scheme_name,
            "{scheme_id}": scheme_id,
            "{query}": query,
            "{context}": context,
            "{freshness_status}": freshness_status,
            "{verified_facts}": json.dumps(verified_facts, ensure_ascii=False),
            "{verified_updates}": json.dumps(verified_updates, ensure_ascii=False),
            "{verification_result}": json.dumps(
                verification_result, ensure_ascii=False
            ),
        }

        for key, value in replacements.items():
            prompt = prompt.replace(key, value)

        if not context.strip() and not verified_facts:
            response_data = SchemeAnswerResponse(
                scheme={"id": scheme_id, "name": scheme_name},
                answer=SchemeAnswer(
                    type="overview",
                    title=f"Information about {scheme_name}",
                    intro="",
                    summary="I couldn't find sufficient information to answer this question.",
                ),
                verification=AnswerVerification(
                    status="not_verified",
                    message="No supporting information was available.",
                ),
                data_provenance={
                    "primary": "none",
                    "current_official_verification": False,
                },
            )
        else:
            raw_response = invoke_llm(prompt).content
            logger.info(
                "Selected answer input | scheme=%s | query=%s | context_chars=%d",
                scheme_name,
                query,
                len(context),
            )

            logger.debug("Selected scheme Chroma context:\n%s", context)
            response_data = SchemeAnswerResponse.model_validate_json(
                raw_response
            )

        answer_data = response_data.model_dump()
        formatted_answer = format_scheme_answer(answer_data)

        logger.info(
            "Structured scheme answer generated | scheme_id=%s | type=%s",
            scheme_id,
            answer_data["answer"]["type"],
        )

        return {
            "answer": formatted_answer,
            "answer_data": answer_data,
            "messages": [AIMessage(content=formatted_answer)],
        }

    except Exception:
        logger.exception(
            "Structured scheme answer generation failed | scheme_id=%s",
            state.get("selected_scheme_id"),
        )
        raise

def _extract_scheme_information(scheme: dict) -> dict:
    """Extract scheme name and overview from a retrieval profile."""

    profile = scheme.get("profile", "") or ""

    scheme_name = scheme.get("scheme_name") or ""
    overview = scheme.get("overview") or ""

    lines = profile.splitlines()

    if not scheme_name and lines:
        first_line = lines[0].strip()

        if first_line.lower().startswith("scheme:"):
            scheme_name = first_line.split(":", 1)[1].strip()

    if not overview:
        collecting_overview = False
        overview_lines = []

        for line in lines:
            stripped = line.strip()

            if stripped.lower().startswith("section:"):
                section = stripped.split(":", 1)[1].strip().lower()

                collecting_overview = section in (
                    "overview",
                    "brief_description",
                    "brief description",
                )
                continue

            if collecting_overview and stripped:
                overview_lines.append(stripped)

        overview = " ".join(overview_lines)

    # Fallback when the profile does not contain a separate overview section.
    if not overview and len(lines) > 1:
        overview = " ".join(
            line.strip()
            for line in lines[1:]
            if line.strip()
        )

    return {
        "scheme_id": scheme.get("scheme_id"),
        "scheme_name": scheme_name,
        "overview": overview[:2500],
    }

def _parse_classification_response(content: str) -> dict:
    """Parse the classification JSON without trusting model-generated IDs."""

    if not content or not content.strip():
        raise ValueError("LLM returned an empty classification response.")

    content = content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        if content.endswith("```"):
            content = content[:-3].strip()

    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in classification response: {exc}"
        ) from exc

    if not isinstance(result, dict):
        raise ValueError("Classification response must be a JSON object.")

    required_groups = (
        "direct_matches",
        "related_alternatives",
        "not_relevant",
    )

    if set(result) != set(required_groups):
        raise ValueError(
            "Invalid classification groups | "
            f"expected={sorted(required_groups)} | "
            f"received={sorted(result)}"
        )

    for group in required_groups:
        if not isinstance(result[group], list):
            raise ValueError(
                f"Invalid classification group: {group}; expected a list."
            )

        for item in result[group]:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Invalid item in classification group: {group}"
                )

            candidate_key = item.get("candidate_key")
            reason = item.get("reason")

            if not isinstance(candidate_key, str) or not candidate_key.strip():
                raise ValueError(
                    f"Missing or invalid candidate_key in group: {group}"
                )

            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"Missing or invalid reason for candidate: {candidate_key}"
                )

    return result


def _validate_classification(
    result: dict,
    candidate_map: dict[str, dict],
) -> dict:
    """
    Validate candidate keys and map them to canonical scheme IDs.

    The LLM never receives or returns database scheme IDs. Python owns
    the candidate_key -> scheme profile -> scheme_id mapping.
    """

    if not isinstance(candidate_map, dict) or not candidate_map:
        raise ValueError("Classification candidate map is empty or invalid.")

    required_groups = (
        "direct_matches",
        "related_alternatives",
        "not_relevant",
    )

    if not isinstance(result, dict) or set(result) != set(required_groups):
        raise ValueError(
            "Classification output has missing or unexpected groups."
        )

    valid_keys = set(candidate_map)
    classified_keys = []

    for group in required_groups:
        items = result.get(group)

        if not isinstance(items, list):
            raise ValueError(
                f"Invalid classification group: {group}; expected a list."
            )

        for item in items:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Invalid item in classification group: {group}"
                )

            candidate_key = item.get("candidate_key")
            reason = item.get("reason")

            if not isinstance(candidate_key, str) or not candidate_key.strip():
                raise ValueError(
                    f"Missing or invalid candidate_key in group: {group}"
                )

            candidate_key = candidate_key.strip()

            if candidate_key not in valid_keys:
                raise ValueError(
                    f"Unexpected candidate_key returned by LLM: {candidate_key}"
                )

            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(
                    f"Missing classification reason for candidate: {candidate_key}"
                )

            classified_keys.append(candidate_key)

    if len(classified_keys) != len(set(classified_keys)):
        raise ValueError("Duplicate candidate keys found in classification.")

    classified_set = set(classified_keys)
    missing_keys = valid_keys - classified_set
    unexpected_keys = classified_set - valid_keys

    if missing_keys or unexpected_keys:
        raise ValueError(
            "Classification coverage validation failed | "
            f"missing_candidate_keys={sorted(missing_keys)} | "
            f"unexpected_candidate_keys={sorted(unexpected_keys)}"
        )

    valid_categories = set(ASSISTANCE_CATEGORIES)
    normalized = {}

    for group in required_groups:
        normalized[group] = []

        for item in result[group]:
            candidate_key = item["candidate_key"]
            candidate = candidate_map[candidate_key]
            scheme_id = candidate.get("scheme_id")

            if not isinstance(scheme_id, str) or not scheme_id.strip():
                raise ValueError(
                    f"Canonical scheme_id missing for {candidate_key}"
                )

            normalized_item = {
                "scheme_id": scheme_id,
                "reason": item["reason"].strip(),
            }

            if group in ("direct_matches", "related_alternatives"):
                categories = item.get("assistance_categories", [])

                if not isinstance(categories, list):
                    raise ValueError(
                        "assistance_categories must be a list for "
                        f"candidate {candidate_key}"
                    )

                normalized_item["assistance_categories"] = list(dict.fromkeys(
                    category
                    for category in categories
                    if isinstance(category, str)
                    and category in valid_categories
                ))

            normalized[group].append(normalized_item)

    logger.info(
        "Classification validation successful | candidates=%d | classified=%d",
        len(valid_keys),
        len(classified_keys),
    )

    return normalized


def scheme_classification_node(state: AgentState) -> dict:
    """
    Classify retrieved schemes using opaque candidate keys.

    Canonical scheme IDs remain in Python and are never generated by the LLM.
    """

    original_query = state.get("query", "")
    rewritten_query = state.get("rewritten_query", "")
    user_state = state.get("user_state")
    user_category = state.get("user_category")
    user_occupation = state.get("user_occupation")
    candidates = state.get("scheme_candidates", [])

    try:
        if not isinstance(original_query, str) or not original_query.strip():
            raise ValueError("Original user query is missing.")

        if not isinstance(candidates, list):
            raise ValueError("scheme_candidates must be a list.")

        candidates = candidates[:10]

        if not candidates:
            logger.warning("Scheme classification skipped | no candidates found.")
            empty_result = {
                "direct_matches": [],
                "related_alternatives": [],
                "not_relevant": [],
            }
            return {
                "classification_result": empty_result,
                **empty_result,
                "classification_status": "success",
                "classification_error": "",
            }

        candidate_map = {}
        classification_inputs = []

        for index, scheme in enumerate(candidates, start=1):
            if not isinstance(scheme, dict):
                raise ValueError(
                    f"Invalid retrieved candidate at index {index - 1}."
                )

            scheme_id = scheme.get("scheme_id")
            if not isinstance(scheme_id, str) or not scheme_id.strip():
                raise ValueError(
                    f"Retrieved candidate {index} has no valid scheme_id."
                )

            candidate_key = f"C{index:02d}"
            if candidate_key in candidate_map:
                raise ValueError(f"Duplicate candidate key: {candidate_key}")

            candidate_map[candidate_key] = scheme

            extracted = _extract_scheme_information(scheme)
            # Deliberately omit scheme_id from the LLM payload.
            classification_inputs.append({
                "candidate_key": candidate_key,
                "scheme_name": extracted.get("scheme_name", ""),
                "overview": extracted.get("overview", ""),
            })

        candidate_ids = [
            candidate.get("scheme_id")
            for candidate in candidates
        ]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(
                "Duplicate scheme IDs found in retrieval candidates."
            )

        logger.info(
            "Scheme classification started | original_query=%s | "
            "rewritten_query=%s | state=%s | category=%s | "
            "occupation=%s | candidates=%d",
            original_query,
            rewritten_query,
            user_state,
            user_category,
            user_occupation,
            len(classification_inputs),
        )

        prompt = load_prompt("classification_v4.txt")
        replacements = {
            "{rewritten_query}": rewritten_query or original_query,
            "{user_state}": user_state or "Not provided",
            "{user_category}": user_category or "Not provided",
            "{user_occupation}": user_occupation or "Not provided",
            "{candidates}": json.dumps(
                classification_inputs,
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "{assistance_categories}": ", ".join(ASSISTANCE_CATEGORIES),
        }
        for placeholder, value in replacements.items():
            prompt = prompt.replace(placeholder, str(value))

        with trace_span(
            name="scheme-classification",
            input_data={
                "original_query": original_query,
                "rewritten_query": rewritten_query,
                "user_profile": {
                    "state": user_state,
                    "category": user_category,
                    "occupation": user_occupation,
                },
                "candidate_count": len(classification_inputs),
                "candidate_keys": list(candidate_map),
            },
            metadata={
                "classification_method": "llm_candidate_key",
                "candidate_count": len(classification_inputs),
                "experiment_version": "scheme-classification-v3",
            },
        ) as span:
            response = invoke_llm(prompt, max_tokens=6144)
            classification_result = _parse_classification_response(
                response.content
            )
            classification_result = _validate_classification(
                classification_result,
                candidate_map,
            )

            if span:
                span.update(
                    output={
                        "direct_matches": len(classification_result["direct_matches"]),
                        "related_alternatives": len(classification_result["related_alternatives"]),
                        "not_relevant": len(classification_result["not_relevant"]),
                        "validation": "passed",
                    }
                )

        # Print every retrieved scheme after LLM classification.
        # This is useful for collecting real retrieval examples for the
        # Discovery Golden Dataset few-shot prompt.
        candidates_by_id = {
            scheme.get("scheme_id"): scheme
            for scheme in candidates
            if scheme.get("scheme_id")
        }

        print("\\n========== CLASSIFIED SCHEME CANDIDATES ==========")
        for group_key, group_label in (
            ("direct_matches", "DIRECT MATCHES"),
            ("related_alternatives", "RELATED ALTERNATIVES"),
            ("not_relevant", "NOT RELEVANT"),
        ):
            items = classification_result.get(group_key, [])
            print(f"\\n--- {group_label} ({len(items)}) ---")

            for item in items:
                scheme_id = item.get("scheme_id")
                scheme = candidates_by_id.get(scheme_id, {})
                scheme_name = (
                    scheme.get("scheme_name")
                    or _extract_scheme_information(scheme).get("scheme_name")
                    or "Unknown scheme"
                )
                print(f"{scheme_name} | scheme_id: {scheme_id}")

        print("==================================================\\n")

        logger.info(
            "Scheme classification completed | direct=%d | related=%d | "
            "not_relevant=%d",
            len(classification_result["direct_matches"]),
            len(classification_result["related_alternatives"]),
            len(classification_result["not_relevant"]),
        )

        return {
            "classification_result": classification_result,
            "direct_matches": classification_result["direct_matches"],
            "related_alternatives": classification_result["related_alternatives"],
            "not_relevant": classification_result["not_relevant"],
            "classification_status": "success",
            "classification_error": "",
        }

    except Exception as exc:
        logger.exception("Scheme classification failed.")
        return {
            "classification_result": {},
            "direct_matches": [],
            "related_alternatives": [],
            "not_relevant": [],
            "classification_status": "failed",
            "classification_error": str(exc),
        }


def scheme_classification_error_node(state: AgentState) -> dict:
    """Return a clear response when scheme classification cannot be trusted."""

    error = state.get("classification_error") or "Unknown classification error."
    answer = (
        "I retrieved relevant scheme candidates, but I couldn't reliably "
        "classify them in this attempt. Please try the same question again."
    )
    answer_data = {
        "status": "error",
        "error_code": "scheme_classification_failed",
        "message": answer,
    }

    logger.error("Returning classification error response | error=%s", error)

    return {
        "answer": answer,
        "answer_data": answer_data,
        "messages": [AIMessage(content=answer)],
        "tool_result": json.dumps({"results": []}, ensure_ascii=False),
    }


def scheme_assistance_grouping_node(state: AgentState) -> dict:
    """
    Group direct and related schemes by assistance category.
    Classification failures must be routed away before this node runs.
    """

    if state.get("classification_status") != "success":
        raise ValueError(
            "Cannot group schemes because classification did not succeed: "
            f"{state.get('classification_error', 'unknown error')}"
        )

    direct_matches = state.get("direct_matches", [])
    related_alternatives = state.get("related_alternatives", [])
    relevant_schemes = direct_matches + related_alternatives
    assistance_groups = {}

    for scheme in relevant_schemes:
        categories = scheme.get("assistance_categories", [])
        if not isinstance(categories, list):
            continue

        for category in categories:
            if category not in ASSISTANCE_CATEGORIES:
                continue

            group = assistance_groups.setdefault(category, [])
            existing_ids = {
                item.get("scheme_id")
                for item in group
            }
            if scheme.get("scheme_id") not in existing_ids:
                group.append(scheme)

    available_categories = list(assistance_groups)

    unique_scheme_count = len({
        scheme.get("scheme_id")
        for schemes in assistance_groups.values()
        for scheme in schemes
    })

    logger.info(
        "Assistance grouping completed | Categories: %d | Schemes: %d",
        len(available_categories),
        unique_scheme_count,
    )

    return {
        "assistance_groups": assistance_groups,
        "available_assistance_categories": available_categories,
        "selection_stage": "category",
        "selected_assistance_category": "",
    }


def scheme_response_node(state: AgentState) -> dict:
    """
    Generate a category-first scheme discovery response.

    Stage 1: Display assistance categories.
    Stage 2: Display schemes belonging to the selected category.
    """
    try:
        query = state.get("query", "").strip()
        selection_stage = state.get("selection_stage", "")

        # --------------------------------------------------
        # STAGE 1: DISPLAY ASSISTANCE CATEGORIES
        # --------------------------------------------------
        if selection_stage == "category":

            assistance_groups = state.get("assistance_groups", {})
            available_categories = state.get(
                "available_assistance_categories", []
            )

            category_cards = []

            for rank, category_id in enumerate(
                available_categories, start=1
            ):
                schemes = assistance_groups.get(category_id, [])

                if not schemes:
                    continue

                category_cards.append(
                    AssistanceCategoryCard(
                        rank=rank,
                        category_id=category_id,
                        name=category_id.replace("_", " ").title(),
                        scheme_count=len(schemes),
                    )
                )

            if not category_cards:
                response_data = SchemeDiscoveryResponse(
                    query=query,
                    title="No assistance categories found",
                    categories=[],
                    schemes=[],
                    selection_stage="none",
                    selection_instruction=(
                        "No assistance categories could be identified "
                        "for the retrieved schemes. Try refining your query."
                    ),
                )
            else:
                response_data = SchemeDiscoveryResponse(
                    query=query,
                    title="Choose an Assistance Category",
                    categories=category_cards,
                    schemes=[],
                    selection_stage="category",
                    selection_instruction=(
                        "Reply with a category number to view schemes."
                    ),
                )

            answer_data = response_data.model_dump()
            answer = json.dumps(answer_data, ensure_ascii=False)

            logger.info(
                "Category response generated | categories=%d",
                len(category_cards),
            )

            return {
                "answer": answer,
                "answer_data": answer_data,
                "messages": [AIMessage(content=answer)],
                "tool_result": json.dumps(
                    {"results": []},
                    ensure_ascii=False,
                ),
            }

        # --------------------------------------------------
        # STAGE 2: DISPLAY SCHEMES FOR SELECTED CATEGORY
        # --------------------------------------------------
        if selection_stage != "scheme":
            raise ValueError(
                f"Unsupported selection stage: {selection_stage}"
            )

        selected_category = state.get(
            "selected_assistance_category", ""
        )

        assistance_groups = state.get("assistance_groups", {})

        selected_group = assistance_groups.get(
            selected_category, []
        )

        if not selected_category or not selected_group:
            logger.warning(
                "No schemes found for selected category | category=%s",
                selected_category,
            )

            response_data = SchemeDiscoveryResponse(
                query=query,
                title="No schemes found",
                categories=[],
                schemes=[],
                selection_stage="none",
                selection_instruction=(
                    "No schemes are available in this category."
                ),
            )

            answer_data = response_data.model_dump()
            answer = json.dumps(answer_data, ensure_ascii=False)

            return {
                "answer": answer,
                "answer_data": answer_data,
                "messages": [AIMessage(content=answer)],
                "tool_result": json.dumps(
                    {"results": []},
                    ensure_ascii=False,
                ),
            }

        # --------------------------------------------------
        # VALIDATE CLASSIFICATION
        # --------------------------------------------------
        if state.get("classification_status") != "success":
            raise ValueError(
                "Scheme classification failed: "
                f"{state.get('classification_error', 'Unknown error')}"
            )

        direct_matches = state.get("direct_matches", [])
        related_matches = state.get("related_alternatives", [])

        classification_map = {}

        for item in direct_matches:
            scheme_id = item.get("scheme_id")
            if scheme_id:
                classification_map[scheme_id] = {
                    "classification": "Direct match",
                    "reason": item.get("reason", ""),
                    "assistance_categories": item.get(
                        "assistance_categories", []
                    ),
                }

        for item in related_matches:
            scheme_id = item.get("scheme_id")
            if scheme_id:
                classification_map[scheme_id] = {
                    "classification": "Related alternative",
                    "reason": item.get("reason", ""),
                    "assistance_categories": item.get(
                        "assistance_categories", []
                    ),
                }

        # --------------------------------------------------
        # RESTORE FULL SCHEME PROFILES
        # --------------------------------------------------
        candidates = state.get("scheme_candidates", [])

        candidate_map = {
            scheme.get("scheme_id"): scheme
            for scheme in candidates
            if scheme.get("scheme_id")
        }

        relevant_candidates = []

        # Preserve the order from the selected assistance group.
        for grouped_scheme in selected_group:

            scheme_id = grouped_scheme.get("scheme_id")

            if not scheme_id:
                continue

            source = candidate_map.get(scheme_id)

            if not source:
                logger.warning(
                    "Scheme profile missing | scheme_id=%s",
                    scheme_id,
                )
                continue

            classification = classification_map.get(scheme_id)

            if not classification:
                logger.warning(
                    "Classification missing | scheme_id=%s",
                    scheme_id,
                )
                continue

            scheme = dict(source)

            # Use trusted classification output.
            scheme["classification"] = classification["classification"]
            scheme["reason"] = (
                classification["reason"]
                or grouped_scheme.get("reason", "")
            )
            scheme["assistance_categories"] = (
                classification["assistance_categories"]
                or grouped_scheme.get("assistance_categories", [])
            )

            relevant_candidates.append(scheme)

        if not relevant_candidates:
            logger.warning(
                "No valid candidate profiles for category | category=%s",
                selected_category,
            )

            response_data = SchemeDiscoveryResponse(
                query=query,
                title="No schemes available",
                categories=[],
                schemes=[],
                selection_stage="none",
                selection_instruction=(
                    "Scheme details could not be loaded for this category."
                ),
            )

            answer_data = response_data.model_dump()
            answer = json.dumps(answer_data, ensure_ascii=False)

            return {
                "answer": answer,
                "answer_data": answer_data,
                "messages": [AIMessage(content=answer)],
                "tool_result": json.dumps(
                    {"results": []},
                    ensure_ascii=False,
                ),
            }

        # --------------------------------------------------
        # PREPARE LLM CONTEXT
        # --------------------------------------------------
        scheme_context_parts = []
        original = {}

        for rank, scheme in enumerate(
            relevant_candidates, start=1
        ):
            scheme["rank"] = rank
            original[rank] = scheme

            scheme_context_parts.append(
                f"Rank: {rank}\n"
                f"Scheme ID: {scheme['scheme_id']}\n"
                f"Classification: {scheme['classification']}\n"
                f"Classification reason: {scheme['reason']}\n"
                f"Assistance categories: "
                f"{', '.join(scheme['assistance_categories'])}\n"
                f"Profile:\n{scheme.get('profile', '')}"
            )

        scheme_context = "\n\n".join(scheme_context_parts)

        prompt = load_prompt("scheme_summarization_v1.txt")
        prompt = prompt.replace("{query}", query)
        prompt = prompt.replace(
            "{scheme_context}", scheme_context
        )

        # --------------------------------------------------
        # LLM RESPONSE + LANGFUSE TRACE
        # --------------------------------------------------
        with trace_span(
            name="scheme-response-generation",
            input_data={
                "query": query,
                "selected_category": selected_category,
                "candidate_count": len(relevant_candidates),
            },
            metadata={
                "generation_method": "llm",
                "prompt_version": "scheme_summarization_v1",
                "selection_stage": "scheme",
            },
        ) as span:

            raw_response = invoke_llm(prompt).content

            response_data = (
                SchemeDiscoveryResponse.model_validate_json(
                    raw_response
                )
            )

            generated_ids = []

            expected_ids = {
                scheme["scheme_id"]
                for scheme in relevant_candidates
            }

            # --------------------------------------------------
            # VALIDATE AND ENRICH LLM OUTPUT
            # --------------------------------------------------
            for card in response_data.schemes:

                source = original.get(card.rank)

                if (
                    not source
                    or card.scheme_id != source["scheme_id"]
                ):
                    raise ValueError(
                        f"Invalid scheme mapping for rank {card.rank}"
                    )

                if card.scheme_id in generated_ids:
                    raise ValueError(
                        f"Duplicate scheme in response: {card.scheme_id}"
                    )

                generated_ids.append(card.scheme_id)

                card.name = (
                    source.get("scheme_name")
                    or source.get("profile", "")
                    .split("\n")[0]
                    .replace("Scheme: ", "")
                )

                card.classification = source["classification"]
                card.classification_reason = source["reason"]

                # Always use trusted classification categories.
                card.assistance_categories = source[
                    "assistance_categories"
                ]

                application_urls = (
                    source.get("application_urls") or []
                )

                card.application_url = next(
                    (
                        url
                        for url in application_urls
                        if isinstance(url, str)
                        and url.startswith("https://")
                    ),
                    "",
                )

            # Validate complete scheme coverage.
            if set(generated_ids) != expected_ids:
                raise ValueError(
                    "Response scheme coverage mismatch."
                )

            if len(generated_ids) != len(expected_ids):
                raise ValueError(
                    "Response contains duplicate or missing schemes."
                )

            # Enforce the selected-category response.
            response_data.categories = []
            response_data.selection_stage = "scheme"
            response_data.selection_instruction = (
                "Reply with a scheme number to view its details."
            )
            response_data.title = (
                selected_category.replace("_", " ").title()
                + " Schemes"
            )

            if span:
                span.update(
                    output={
                        "generated_schemes": len(
                            response_data.schemes
                        ),
                        "selected_category": selected_category,
                        "status": "success",
                    }
                )

        # --------------------------------------------------
        # PREPARE FINAL RESPONSE
        # --------------------------------------------------
        tool_result = {
            "results": relevant_candidates
        }

        answer_data = response_data.model_dump()
        answer = json.dumps(answer_data, ensure_ascii=False)

        logger.info(
            "Category scheme response generated | "
            "category=%s | schemes=%d",
            selected_category,
            len(response_data.schemes),
        )

        return {
            "answer": answer,
            "answer_data": answer_data,
            "tool_result": json.dumps(
                tool_result,
                ensure_ascii=False,
            ),
            "messages": [AIMessage(content=answer)],
        }

    except Exception:
        logger.exception(
            "Scheme response generation failed."
        )
        raise

def general_help_node(state: AgentState) -> dict:
    try:
        if state["intent"] == "hospital_search":
            answer = "Hospital search workflow is not connected yet."
        else:
            answer = (
                "This query is outside the currently connected "
                "scheme-search workflow."
            )

        return {
            "answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    except Exception:
        logger.exception("General response failed.")
        raise