import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage

from agents.state.agent_state import AgentState
from agents.tools.scheme_tool import search_schemes
from generation.llm.llm import invoke_llm
from agents.tools.scheme_tool import search_schemes, get_detail_db
from retrieval.details_ret.metadata_filter import retrieve_scheme_details
from observability.tracing import trace_span
import os


logger = logging.getLogger(__name__)

PROMPT_DIR = Path(r"G:\SEVA_Ai\SEVA_Ai\src\agents\prompts")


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
        prompt = load_prompt("query_understanding_v1.txt")
        prompt = prompt.replace("{intent}", state["intent"])
        prompt = prompt.replace("{query}", state["query"])

        # Add selected scheme context when available.
        if state.get("scheme_selected"):
            prompt = prompt.replace(
                "User query:",
                (
                    f"Selected scheme: {state['selected_scheme_name']}\n"
                    f"Selected scheme ID: {state['selected_scheme_id']}\n"
                    "User query:"
                ),
            )

        response = invoke_llm(prompt)
        result = QueryUnderstanding.model_validate_json(response.content)

        return {
            "rewritten_query": result.rewritten_query,
            "entities": result.entities.model_dump(),
            "missing_information": result.missing_information,
        }

    except Exception:
        logger.exception("Query understanding failed.")
        raise


def check_scheme_selection(state: AgentState) -> dict:
    """Check whether the user selected a scheme by its result number."""

    try:
        if not state.get("tool_result"):
            return {"selection_confirmed": False}

        rank = int(state["query"].strip())

        data = json.loads(state["tool_result"])

        scheme = next(
            (
                item for item in data["results"]
                if item["rank"] == rank
            ),
            None,
        )

        if not scheme:
            return {"selection_confirmed": False}

        name = (
            scheme["profile"]
            .split("\n")[0]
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

        logger.info(
            "Selected scheme application URL | scheme_id=%s | found=%s",
            scheme["scheme_id"],
            bool(selected_scheme_apply_url),
        )

        answer = (
            f"You selected **{name}**.\n"
            "You can now ask questions about this scheme."
        )

        logger.info("Scheme selected: %s", scheme["scheme_id"])

        return {
            "selection_confirmed": True,
            "scheme_selected": True,
            "selected_scheme_id": scheme["scheme_id"],
            "selected_scheme_name": name,
            "selected_scheme_apply_url": selected_scheme_apply_url,
            "answer": answer,
            "messages": [AIMessage(content=answer)],
            "tool_result": "",
        }

    except ValueError:
        return {"selection_confirmed": False}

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
    """Retrieve, deduplicate and summarize the top 5 schemes."""

    try:
        query = state['query']

        result = json.loads(
            search_schemes.invoke({"query": query})
        )

        # 1. Remove duplicate scheme IDs from retrieved candidates.
        unique_schemes = []
        seen_ids = set()

        for scheme in result["results"]:
            scheme_id = scheme["scheme_id"]

            if scheme_id not in seen_ids:
                seen_ids.add(scheme_id)
                unique_schemes.append(scheme)

        # 2. Keep top 5 unique schemes and update ranks.
        schemes = unique_schemes[:5]

        for rank, scheme in enumerate(schemes, start=1):
            scheme["rank"] = rank

        result["results"] = schemes

        retrieved_count = len(result["results"])

        logger.info(
            "Scheme deduplication | retrieved=%d | unique=%d | displayed=%d",
            retrieved_count,
            len(unique_schemes),
            len(schemes),
        )

        if not schemes:
            answer = "I couldn't find any relevant government schemes."

        else:
            scheme_context = "\n\n".join(
                (
                    f"Rank: {scheme['rank']}\n"
                    f"Scheme ID: {scheme['scheme_id']}\n"
                    f"Profile:\n{scheme['profile']}"
                )
                for scheme in schemes
            )

            # Load versioned prompt
            prompt = load_prompt("scheme_summarization_v1.txt")

            prompt = prompt.replace("{query}", query)
            prompt = prompt.replace("{scheme_context}", scheme_context)

            response = invoke_llm(prompt)
            answer = response.content

            answer += "\n\nReply with a scheme number (1–5) to select it."

        logger.info(
            "Top 5 scheme summaries generated | count=%d",
            len(schemes),
        )

        return {
            "tool_result": json.dumps(result, ensure_ascii=False),
            "answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    except Exception:
        logger.exception("Scheme search failed.")
        raise


def selected_scheme_retrieval_node(state: AgentState) -> dict:
    """Retrieve selected scheme details from the existing Chroma collection."""

    scheme_id = state["selected_scheme_id"]

    try:
        logger.info(
            "Scheme detail retrieval started | scheme_id=%s",
            scheme_id,
        )

        detail_db = get_detail_db()

        with trace_span(
            name="scheme-detail-retrieval",
            input_data={"scheme_id": scheme_id},
            metadata={
                "retrieval_method": "chroma_get",
                "experiment_version": os.getenv(
                    "SEVA_EXPERIMENT_VERSION", "baseline"
                ),
            },
        ) as span:

            result = retrieve_scheme_details(
                scheme_id=scheme_id,
                detail_db=detail_db,
            )

            documents = result["documents"]

            detail_documents = [
                {
                    "page_content": doc["page_content"],
                    "metadata": doc["metadata"],
                }
                for doc in documents
            ]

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
                        "retrieval_latency_seconds": result["latency"],
                    }
                )

        logger.info(
            "Scheme detail retrieval completed | scheme_id=%s | chunks=%d",
            scheme_id,
            len(detail_documents),
        )

        return {
            "detail_context": context,
            "detail_documents": detail_documents,
        }

    except Exception:
        logger.exception(
            "Scheme detail retrieval failed | scheme_id=%s",
            scheme_id,
        )
        raise

def selected_scheme_answer_node(state: AgentState) -> dict:
    """Answer from Chroma plus independently validated current official facts."""
    try:
        scheme_name = state["selected_scheme_name"]
        scheme_id = state["selected_scheme_id"]
        query = state["query"]
        context = state.get("detail_context", "")
        verified_facts = state.get("verified_facts", [])
        verified_updates = state.get("verified_updates", [])
        verification_result = state.get("verification_result", {})
        freshness_status = state.get("freshness_status", "not_checked")

        prompt = load_prompt("select_scheme_node_v1.txt")
        prompt = prompt.replace("{scheme_name}", scheme_name)
        prompt = prompt.replace("{scheme_id}", scheme_id)
        prompt = prompt.replace("{query}", query)
        prompt = prompt.replace("{context}", context)
        prompt = prompt.replace("{freshness_status}", freshness_status)
        prompt = prompt.replace("{verified_facts}", json.dumps(verified_facts, ensure_ascii=False))
        prompt = prompt.replace("{verified_updates}", json.dumps(verified_updates, ensure_ascii=False))
        prompt = prompt.replace("{verification_result}", json.dumps(verification_result, ensure_ascii=False))

        if not context.strip() and not verified_facts:
            answer = "I couldn't find sufficient information to answer your question about this scheme."
        else:
            answer = invoke_llm(prompt).content

        logger.info("Scheme answer generated | scheme_id=%s | freshness=%s | verified_facts=%d",
                    scheme_id, freshness_status, len(verified_facts))
        return {"answer": answer, "messages": [AIMessage(content=answer)]}
    except Exception:
        logger.exception("Scheme answer generation failed.")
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