import logging

from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

from agents.state.agent_state import AgentState
from agents.nodes.nodes import (
    check_scheme_selection,
    classify_intent,
    understand_query,
    route_intent,
    scheme_search_node,
    selected_scheme_help_node,
    general_help_node,
)

from cloud.aws.aws_db_connection import get_checkpointer


logger = logging.getLogger(__name__)

_agent = None


class UserInput(BaseModel):
    query: str = Field(min_length=1, max_length=1000)


def route_selection(state: AgentState) -> str:
    if state.get("selection_confirmed"):
        return "selection_complete"

    return "classify_intent"


def build_agent():
    try:
        graph = StateGraph(AgentState)

        graph.add_node("check_scheme_selection", check_scheme_selection)
        graph.add_node("classify_intent", classify_intent)
        graph.add_node("understand_query", understand_query)
        graph.add_node("scheme_search", scheme_search_node)
        graph.add_node("selected_scheme_help", selected_scheme_help_node)
        graph.add_node("general_help", general_help_node)

        graph.add_edge(START, "check_scheme_selection")

        graph.add_conditional_edges(
            "check_scheme_selection",
            route_selection,
            {
                "selection_complete": END,
                "classify_intent": "classify_intent",
            },
        )

        graph.add_edge("classify_intent", "understand_query")

        graph.add_conditional_edges(
            "understand_query",
            route_intent,
            {
                "scheme_search": "scheme_search",
                "selected_scheme_help": "selected_scheme_help",
                "general_help": "general_help",
            },
        )

        graph.add_edge("scheme_search", END)
        graph.add_edge("selected_scheme_help", END)
        graph.add_edge("general_help", END)

        return graph.compile(checkpointer=get_checkpointer())

    except Exception:
        logger.exception("Graph compilation failed.")
        raise


def run_agent(query: str, thread_id: str) -> dict:
    global _agent

    try:
        validated = UserInput(query=query)

        if _agent is None:
            _agent = build_agent()

        return _agent.invoke(
            {
                "query": validated.query,
                "messages": [HumanMessage(content=validated.query)],
            },
            config={
                "configurable": {
                    "thread_id": thread_id,
                }
            },
        )

    except Exception:
        logger.exception("Agent execution failed.")
        raise