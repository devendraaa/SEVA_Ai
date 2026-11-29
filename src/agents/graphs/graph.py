import logging

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from agents.state.agent_state import AgentState
from cloud.aws.aws_db_connection import get_checkpointer
from agents.nodes.nodes import (
    classify_intent,
    understand_query,
    route_intent,
    scheme_search_node,
    general_help_node,
)

logger = logging.getLogger(__name__)

_agent = None


class UserInput(BaseModel):
    query: str = Field(min_length=3, max_length=1000)


def build_agent():
    try:
        graph = StateGraph(AgentState)

        graph.add_node("classify_intent", classify_intent)
        graph.add_node("understand_query", understand_query)
        graph.add_node("scheme_search", scheme_search_node)
        graph.add_node("general_help", general_help_node)

        graph.add_edge(START, "classify_intent")
        graph.add_edge("classify_intent", "understand_query")

        graph.add_conditional_edges(
            "understand_query",
            route_intent,
            {
                "scheme_search": "scheme_search",
                "general_help": "general_help",
            },
        )

        graph.add_edge("scheme_search", END)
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
            {"query": validated.query},
            config={"configurable": {"thread_id": thread_id}},
        )

    except Exception:
        logger.exception("Agent execution failed.")
        raise