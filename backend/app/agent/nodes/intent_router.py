"""Routes each turn to the faq or booking branch.

Rule-based first (cheap, instant) so most turns never pay an LLM call just
to route; falls back to a one-word Haiku classification only when the
keyword heuristic is ambiguous. If a booking is already in progress
(booking_context is non-empty), skip classification entirely and stay on
the booking branch so multi-turn slot-filling ("yes", "2pm works") isn't
mis-routed to faq.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.prompts.system_prompt import INTENT_ROUTER_SYSTEM_PROMPT
from app.agent.state import ConversationState

# NOTE: this node is the single place the current turn's user utterance is
# appended to `messages` -- downstream nodes (faq_answer, booking_agent) only
# ever append their own response messages, so the same turn is never added
# to history twice across a booking_agent <-> tool_executor loop.

_BOOKING_KEYWORDS = (
    "book", "appointment", "reschedule", "cancel", "slot", "available",
    "availability", "doctor", "dr.", "dr ", "confirm", "schedule",
)


def _keyword_route(text: str) -> str | None:
    lowered = text.lower()
    if any(kw in lowered for kw in _BOOKING_KEYWORDS):
        return "booking"
    return None


async def intent_router(state: ConversationState) -> dict:
    utterance = state["user_utterance"]
    update: dict = {"messages": [HumanMessage(content=utterance)]}

    if state.get("booking_context"):
        return {**update, "route": "booking"}

    route = _keyword_route(utterance)
    if route is not None:
        return {**update, "route": route}

    from app.agent.llm import get_llm

    llm = get_llm()
    resp = await llm.ainvoke(
        [SystemMessage(content=INTENT_ROUTER_SYSTEM_PROMPT), HumanMessage(content=utterance)]
    )
    label = resp.content.strip().lower()
    return {**update, "route": "booking" if "booking" in label else "faq"}
