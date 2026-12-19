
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
    selected_scheme_state: str
    selected_scheme_question: str
    detail_retrieval_query: str
    selection_confirmed: bool

    # Existing Chroma retrieval
    detail_context: str
    detail_documents: list[dict]

    # Scheme classification
    scheme_candidates: list[dict]
    classification_result: dict
    direct_matches: list[dict]
    related_alternatives: list[dict]
    not_relevant: list[dict]
    classification_status: str
    classification_error: str

    # Web evidence and verification
    web_evidence: list[dict]
    web_search_query: str
    verification_result: dict
    verified_facts: list[dict]
    verified_updates: list[dict]
    freshness_status: str

    answer_data: dict

    # User session profile
    user_state: str
    user_category: str
    user_occupation: str

    # Assistance categorization
    assistance_groups: dict[str, list[dict]]
    available_assistance_categories: list[str]

    # Discovery selection workflow
    selection_stage: str
    selected_assistance_category: str

    selection_error: bool

    decision_route: str
    decision_intent: str
    decision_confidence: float
