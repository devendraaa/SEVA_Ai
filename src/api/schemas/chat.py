from pydantic import BaseModel, Field
from websocket import Optional

class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="User's government scheme related question",
    )

    thread_id: Optional[str] = Field(
        default=None,
        description="Anonymous session identifier",
    )

class SchemeSource(BaseModel):
    scheme_id: str
    rank: int

class ChatResponse(BaseModel):
    query: str
    answer: str
    sources: list[SchemeSource]
    retrieval_method: str
    retrieved_count: int
