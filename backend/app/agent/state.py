from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ConversationState(TypedDict, total=False):
    session_id: str
    patient_id: str | None
    messages: Annotated[list[AnyMessage], add_messages]
    user_utterance: str
    route: Literal["faq", "booking", "clarify", "finalize"]
    cache_hit: bool
    cache_answer: str | None
    booking_context: dict
    final_response_text: str | None
    response_prefix: str | None
    response_suffix: str | None
