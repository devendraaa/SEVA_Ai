
import logging
import os
import psutil
import time

import psycopg
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

from agents.state.agent_state import AgentState
from agents.nodes.nodes import (
    check_scheme_selection,
    decision_intent_node,
    classify_intent,
    understand_query,
    route_intent,
    scheme_search_node,
    selected_scheme_retrieval_node,
    scheme_classification_node,
    scheme_classification_error_node,
    scheme_assistance_grouping_node,
    scheme_response_node,
    selected_scheme_answer_node,
    general_help_node,
)
from observability.tracing import trace_span
from cloud.aws.aws_db_connection import (
    get_checkpointer,
    reset_checkpointer,
)
from src.security.pii.pii_anonymizer import PIIAnonymizer

logger = logging.getLogger(__name__)

_agent = None
_pii_anonymizer = PIIAnonymizer()


class UserInput(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    user_state: str = Field(min_length=1)


def route_selection(state: AgentState) -> str:
    """Route category and scheme selection."""

    if state.get("selection_error"):
        return "selection_prompt"

    # Explicit numeric scheme selection must bypass decision routing.
    if state.get("selection_confirmed"):
        return "selected_scheme_retrieval"

    # Check acknowledgements before retrieving selected scheme details.
    if state.get("scheme_selected") and state.get("selected_scheme_id"):
        return "decision_intent"

    if (
        state.get("selection_stage") == "scheme"
        and state.get("selected_assistance_category")
    ):
        return "scheme_response"

    return "decision_intent"


def route_decision_intent(state: AgentState) -> str:
    """Route based on Gemini Decision result."""

    decision_route = state.get("decision_route")

    if decision_route == "acknowledgement":
        return "end"

    # Preserve the selected-scheme conversation flow.
    if state.get("scheme_selected") and state.get("selected_scheme_id"):
        if decision_route == "continue":
            return "selected_scheme_retrieval"

        # Safe fallback if Gemini Decision fails or is uncertain.
        return "selected_scheme_retrieval"

    if decision_route == "continue":
        return "understand_query"

    # Fallback to existing intent classification.
    return "classify_intent"


def route_classification_result(state: AgentState) -> str:
    """Do not run grouping when classification failed."""

    if state.get("classification_status") == "failed":
        return "classification_error"

    return "grouping"


async def build_agent():
    try:
        workflow = StateGraph(AgentState)

        # Register nodes
        workflow.add_node("check_scheme_selection", check_scheme_selection)
        workflow.add_node("decision_intent", decision_intent_node)
        workflow.add_node("classify_intent", classify_intent)
        workflow.add_node("understand_query", understand_query)
        workflow.add_node("scheme_search", scheme_search_node)
        workflow.add_node(
            "selected_scheme_retrieval",
            selected_scheme_retrieval_node,
        )
        workflow.add_node("scheme_classification", scheme_classification_node)
        workflow.add_node(
            "scheme_classification_error",
            scheme_classification_error_node,
        )
        workflow.add_node(
            "scheme_assistance_grouping",
            scheme_assistance_grouping_node,
        )
        workflow.add_node("scheme_response", scheme_response_node)
        workflow.add_node("selected_scheme_answer", selected_scheme_answer_node)
        workflow.add_node("general_help", general_help_node)

        # Entry point
        workflow.add_edge(START, "check_scheme_selection")

        # Selection routing
        workflow.add_conditional_edges(
            "check_scheme_selection",
            route_selection,
            {
                "selected_scheme_retrieval": "selected_scheme_retrieval",
                "scheme_response": "scheme_response",
                "selection_prompt": END,
                "decision_intent": "decision_intent",
            },
        )

        # Gemini Decision routing
        workflow.add_conditional_edges(
            "decision_intent",
            route_decision_intent,
            {
                "end": END,
                "understand_query": "understand_query",
                "selected_scheme_retrieval": "selected_scheme_retrieval",
                "classify_intent": "classify_intent",
            },
        )

        # Existing intent classification fallback
        workflow.add_edge("classify_intent", "understand_query")

        workflow.add_conditional_edges(
            "understand_query",
            route_intent,
            {
                "scheme_search": "scheme_search",
                "selected_scheme_help": "selected_scheme_retrieval",
                "general_help": "general_help",
            },
        )

        # Scheme discovery
        workflow.add_edge("scheme_search", "scheme_classification")

        workflow.add_conditional_edges(
            "scheme_classification",
            route_classification_result,
            {
                "grouping": "scheme_assistance_grouping",
                "classification_error": "scheme_classification_error",
            },
        )

        workflow.add_edge("scheme_classification_error", END)
        workflow.add_edge("scheme_assistance_grouping", "scheme_response")
        workflow.add_edge("scheme_response", END)

        # Selected scheme: retrieve -> answer
        workflow.add_edge(
            "selected_scheme_retrieval",
            "selected_scheme_answer",
        )
        workflow.add_edge("selected_scheme_answer", END)

        # General questions
        workflow.add_edge("general_help", END)

        checkpointer = await get_checkpointer()

        agent = workflow.compile(checkpointer=checkpointer)

        logger.info("SEVA agent graph compiled successfully.")
        return agent

    except Exception:
        logger.exception("Graph compilation failed.")
        raise


async def run_agent(
    query: str,
    thread_id: str,
    user_state: str | None = None,
    user_category: str | None = None,
    user_occupation: str | None = None,
) -> dict:
    """Execute the SEVA LangGraph agent."""

    global _agent

    try:
        validated = UserInput(
            query=query.strip(),
            user_state=user_state,
        )

        # Central privacy boundary
        safe_query = _pii_anonymizer.anonymize(validated.query)

        if _agent is None:
            _agent = await build_agent()

        process = psutil.Process()
        cpu_before = process.cpu_times()
        memory_before = process.memory_info().rss
        start_time = time.perf_counter()

        experiment_version = os.getenv(
            "SEVA_EXPERIMENT_VERSION",
            "baseline",
        )

        agent_input = {
            "query": safe_query,
            "user_state": user_state,
            "user_category": user_category,
            "user_occupation": user_occupation,
            "messages": [HumanMessage(content=safe_query)],
        }

        with trace_span(
            name="seva-agent-request",
            input_data={
                "query": safe_query,
                "user_state": user_state,
                "user_category": user_category,
                "user_occupation": user_occupation,
            },
            metadata={
                "experiment_version": experiment_version,
                "thread_id": thread_id,
            },
        ) as span:

            try:
                result = await _agent.ainvoke(
                    agent_input,
                    config={"configurable": {"thread_id": thread_id}},
                )

            except psycopg.OperationalError:
                logger.warning(
                    "Database connection lost. Rebuilding agent."
                )

                _agent = None
                await reset_checkpointer()
                _agent = await build_agent()

                result = await _agent.ainvoke(
                    agent_input,
                    config={"configurable": {"thread_id": thread_id}},
                )

            finally:
                elapsed = time.perf_counter() - start_time
                cpu_after = process.cpu_times()
                memory_after = process.memory_info().rss

                cpu_seconds = (
                    cpu_after.user + cpu_after.system
                    - cpu_before.user - cpu_before.system
                )

                metrics = {
                    "request_latency_seconds": round(elapsed, 4),
                    "process_cpu_seconds": round(cpu_seconds, 4),
                    "process_cpu_percent": round(
                        (cpu_seconds / elapsed) * 100, 2
                    ) if elapsed else 0,
                    "memory_before_mb": round(
                        memory_before / (1024 ** 2), 2
                    ),
                    "memory_after_mb": round(
                        memory_after / (1024 ** 2), 2
                    ),
                    "memory_delta_mb": round(
                        (memory_after - memory_before) / (1024 ** 2),
                        2,
                    ),
                }

                logger.info("Performance metrics: %s", metrics)

                if span:
                    span.update(metadata=metrics)

            return result

    except Exception:
        logger.exception("Agent execution failed.")
        raise
