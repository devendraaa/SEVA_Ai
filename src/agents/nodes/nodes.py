import json
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage

from agents.state.agent_state import AgentState
from agents.tools.scheme_tool import search_schemes
from generation.llm.llm import invoke_llm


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
    try:
        query = state.get("rewritten_query", state["query"])
        result = search_schemes.invoke({"query": query})

        answer = (
            f"{result}\n\n"
            "To select a scheme, reply with its number only."
        )

        logger.info("Scheme discovery completed.")

        return {
            "tool_result": result,
            "answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    except Exception:
        logger.exception("Scheme search failed.")
        raise


def selected_scheme_help_node(state: AgentState) -> dict:
    """Preserve selected scheme context for the next retrieval step."""

    try:
        answer = (
            f"Your selected scheme is: "
            f"{state['selected_scheme_name']}\n"
            f"Scheme ID: {state['selected_scheme_id']}\n\n"
            f"Your question: {state['query']}\n\n"
            "Selected-scheme detail retrieval will be connected here."
        )

        logger.info(
            "Follow-up query for selected scheme: %s",
            state["selected_scheme_id"],
        )

        return {
            "answer": answer,
            "messages": [AIMessage(content=answer)],
        }

    except Exception:
        logger.exception("Selected scheme handling failed.")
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