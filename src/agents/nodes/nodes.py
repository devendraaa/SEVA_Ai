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
            "answer": answer,
            "messages": [AIMessage(content=answer)],
            "tool_result": "",
        }

    except ValueError:
        return {"selection_confirmed": False}

    except Exception:
        logger.exception("Scheme selection failed.")
        raise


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
        query = state.get("rewritten_query", state["query"])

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
            prompt = load_prompt(r"G:\SEVA_Ai\SEVA_Ai\src\agents\prompts\scheme_summarization_v1.txt")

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




def selected_scheme_help_node(state: AgentState) -> dict:
    """Retrieve selected scheme details and answer the user's question."""

    try:
        scheme_id = state["selected_scheme_id"]
        scheme_name = state["selected_scheme_name"]
        query = state.get("rewritten_query", state["query"])

        logger.info(
            "Detail retrieval started | scheme_id=%s | query=%s",
            scheme_id,
            query,
        )

        detail_db = get_detail_db()

        with trace_span(
            name="scheme-detail-retrieval",
            input_data={"scheme_id": scheme_id},
            metadata={
                "experiment_version": os.getenv(
                    "SEVA_EXPERIMENT_VERSION", "baseline"
                ),
                "retrieval_method": "chroma_get",
            },
        ) as span:

            result = retrieve_scheme_details(
                scheme_id=scheme_id,
                detail_db=detail_db,
            )

            if span:
                span.update(
                    output={
                        "chunk_count": result["retrieved_chunks"],
                        "retrieval_latency_seconds": result["latency"],
                    }
                )

        documents = result["documents"]

        if not documents:
            answer = "I couldn't find detailed information for this scheme."
        else:
            context = "\n\n".join(
                (
                    f"Section: {doc['metadata'].get('source_field') or doc['metadata'].get('child_type') or doc['metadata'].get('section') or 'General'}\n"
                    f"{doc['page_content']}"
                )
                for doc in documents
            )

            prompt = f"""
                You are SEVA Ai, an Indian government scheme assistant.

                Answer the user's question using only the provided scheme information.

                Rules:
                - Answer in simple, clear language.
                - Do not invent information.
                - If the requested information is not available in the context,
                clearly say that it is not available in the retrieved information.
                - Keep the answer focused on the user's question.

                Selected scheme: {scheme_name}
                Scheme ID: {scheme_id}

                User question:
                {query}

                Scheme information:
                {context}

                Answer:
                """

            response = invoke_llm(prompt)
            answer = response.content

        logger.info(
            "Scheme details processed | scheme_id=%s | chunks=%d",
            scheme_id,
            len(documents),
        )

        return {
            "answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    except Exception:
        logger.exception("Selected scheme detail retrieval failed.")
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