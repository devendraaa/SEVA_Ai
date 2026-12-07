from typing import TypedDict, Annotated, Any
from langgraph.graph.message import AnyMessage, add_messages


class AgentState(TypedDict, total=False):
    query: str
    intent: str
    rewritten_query: str
    entities: dict
    missing_information: list[str]

    tool_result: str
    answer: str

    messages: Annotated[list[AnyMessage], add_messages]

    # Selected scheme memory
    scheme_selected: bool
    selected_scheme_id: str
    selected_scheme_name: str
    selection_confirmed: bool

    # Freshness verification
    detail_context: str
    detail_documents: list[dict]

    web_evidence: list[dict]
    verification_result: dict
    verified_updates: list[dict]
    freshness_status: str