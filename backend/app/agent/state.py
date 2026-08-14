from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ConversationState(TypedDict, total=False):
    session_id: str
    patient_id: str | None
    # Modality-agnostic core: modality is set PER TURN by the transport
    # layer (ws_handler), never by the graph -- a user may switch between
    # typing and speaking mid-conversation on the same thread_id. The only
    # permitted modality branch inside the graph is system-prompt
    # selection in faq_answer/booking_agent.
    modality: Literal["text", "voice"]
    turn_id: str  # uuid4, one per user turn; all logs key on it
    # IANA zone from the browser (Intl.DateTimeFormat), captured at session
    # init; all relative date expressions resolve in this zone (Phase 4).
    user_timezone: str | None
    messages: Annotated[list[AnyMessage], add_messages]
    user_utterance: str
    route: Literal["faq", "booking", "clarify", "finalize", "confirm"]
    cache_hit: bool
    cache_answer: str | None
    booking_context: dict
    final_response_text: str | None
    response_prefix: str | None
    response_suffix: str | None
    # Input confidence, set fresh each turn by the transport: None for
    # text (typed input is trusted), normalized STT confidence for voice.
    input_confidence: float | None
    stt_gate: Literal["proceed", "reprompt", "handoff"]
    stt_reflection_prefix: str | None
    # Checkpointed across turns: consecutive gated turns; handoff flags
    consecutive_low_confidence: int
    handoff_requested: bool
    # Degradation & handoff (Phase 6). turn_idx and tool_error_streak are
    # supplied fresh each turn by ws_handler (the streak lives in Redis so
    # it survives graph-aborting errors); router_unclassified_streak is
    # checkpointed; handoff_reason is per-turn; handed_off is sticky.
    turn_idx: int
    tool_error_streak: int
    router_unclassified_streak: int
    handoff_reason: str | None
    handed_off: bool
    # Explicit confirmation (Phase 5). pending_action holds the proposed
    # terminal tool call (canonicalized args + readback + attempt count)
    # while the user is being asked; rejected_slots accumulates declined
    # proposals so they are never re-proposed; confirm_outcome is the
    # per-turn edge signal from the confirmation nodes.
    pending_action: dict | None
    rejected_slots: list[str]
    confirm_outcome: Literal["asked", "invalid", "confirmed", "rejected", "reprompt", "abandoned"]
    # Decision half of the audit record for a state-changing operation,
    # written by confirmation_resolve and completed by the booking tool
    # (which adds the idempotency key and API response).
    confirmation_audit: dict | None
    # Playback timing for the pending proposal's readback, supplied by the
    # transport (voice only; None for text). Data, not a modality branch.
    prompt_playback: dict | None
