from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="User's government scheme related question",
    )

    thread_id: str | None = Field(
        default=None,
        description="Anonymous session identifier",
    )


class ChatResponse(BaseModel):
    thread_id: str
    query: str
    answer: str
    answer_data: dict | None = None