"""Routes each turn to the faq or booking branch.

Rule-based first (cheap, instant) so most turns never pay an LLM call just
to route; falls back to a one-word Haiku classification only when the
keyword heuristic is ambiguous. If a booking is already in progress
(booking_context is non-empty), turns normally stay on the booking branch
so multi-turn slot-filling ("yes", "2pm works") isn't mis-routed to faq --
unless the utterance looks like an off-topic question, which starts the
booking-interruption flow (all state carried in booking_context):

    mid-booking question -> canned "do you want to exit the booking?"
        (awaiting_exit_confirmation + pending_question set, no LLM call)
    user says yes -> booking_context reset; the pending question is
        answered on the faq branch, prefixed with a booking-reset notice
    user says no (or anything unclear) -> booking kept but marked paused;
        the question is answered on the faq branch, suffixed with an offer
        to continue the booking
    while paused -> further questions keep getting answered (each with the
        continue-booking offer) until the user asks to continue -- then
        route straight back to the booking branch.
"""

from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.prompts.system_prompt import (
    BOOKING_INTERRUPT_CLASSIFIER_PROMPT,
    EXIT_CONFIRMATION_CLASSIFIER_PROMPT,
    INTENT_ROUTER_SYSTEM_PROMPT,
)
from app.agent.state import ConversationState
from app.observability import observe_funnel_stage, traced_llm_invoke, traced_node

# NOTE: this node is the single place the current turn's user utterance is
# appended to `messages` -- downstream nodes (faq_answer, booking_agent) only
# ever append their own response messages, so the same turn is never added
# to history twice across a booking_agent <-> tool_executor loop. On the
# `finalize` route this node also appends its own canned AIMessage, since no
# downstream LLM node runs to do it.

_BOOKING_KEYWORDS = (
    "book", "appointment", "reschedule", "cancel", "slot", "available",
    "availability", "doctor", "dr.", "dr ", "confirm", "schedule",
)

EXIT_CONFIRMATION_TEXT = (
    "Happy to help with that -- but you're in the middle of booking an "
    "appointment. Do you want to exit the booking? If yes, your booking "
    "progress will be reset. If no, I'll keep your booking on hold, answer "
    "your question, and we can pick the booking back up after."
)
BOOKING_RESET_PREFIX = "Okay, I've reset your booking. "
RESUME_OFFER_SUFFIX = " Would you like to continue with your booking?"
BOOKING_ON_HOLD_TEXT = (
    "No problem -- your booking is on hold. Ask me anything else, or say "
    "continue booking whenever you're ready."
)

_YES_STARTERS = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "exit", "reset"}
_NO_STARTERS = {"no", "nope", "nah", "don't", "dont", "keep"}
_RESUME_PHRASES = ("continue", "resume", "go back", "back to", "pick up", "carry on", "finish")
_QUESTION_WORDS = {
    "what", "whats", "what's", "how", "why", "where", "when", "who", "which",
    "can", "could", "do", "does", "did", "is", "are", "will", "would", "should",
}


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z']+", " ", text.lower()).split()


def _keyword_route(text: str) -> str | None:
    lowered = text.lower()
    if any(kw in lowered for kw in _BOOKING_KEYWORDS):
        return "booking"
    return None


def _yes_no(text: str) -> str | None:
    words = _words(text)
    if not words:
        return None
    if words[0] in _YES_STARTERS:
        return "yes"
    if words[0] in _NO_STARTERS:
        return "no"
    return None


def _looks_like_question(text: str) -> bool:
    words = _words(text)
    return (bool(words) and words[0] in _QUESTION_WORDS) or text.strip().endswith("?")


def _wants_resume(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in _RESUME_PHRASES)


async def _classify(system_prompt: str, utterance: str) -> str:
    from app.agent.llm import get_llm

    llm = get_llm()
    resp = await traced_llm_invoke(
        llm, [SystemMessage(content=system_prompt), HumanMessage(content=utterance)]
    )
    return resp.content.strip().lower()


async def _resolve_exit_confirmation(utterance: str, ctx: dict, update: dict) -> dict:
    """User was just asked whether to exit the booking to get their question
    answered. Yes -> reset booking and answer; no/unclear -> pause booking
    and answer (never reset a booking without an explicit yes)."""
    decision = _yes_no(utterance)
    if decision is None:
        label = await _classify(EXIT_CONFIRMATION_CLASSIFIER_PROMPT, utterance)
        decision = label if label in ("yes", "no") else "other"

    pending = ctx.get("pending_question") or utterance
    if decision == "yes":
        return {
            **update,
            "route": "faq",
            "user_utterance": pending,
            "booking_context": {},
            "response_prefix": BOOKING_RESET_PREFIX,
        }

    # A bare "no" means "answer my earlier question, keep the booking";
    # anything else is treated as a fresh question asked in place of yes/no.
    question = pending if decision == "no" else utterance
    return {
        **update,
        "route": "faq",
        "user_utterance": question,
        "booking_context": {"in_progress": True, "paused": True},
        "response_suffix": RESUME_OFFER_SUFFIX,
    }


def _route_while_paused(utterance: str, update: dict) -> dict:
    """Booking is on hold while the user asks questions. Resume on request,
    park politely on a bare no, otherwise answer the next question and
    re-offer to continue the booking."""
    decision = _yes_no(utterance)
    short = len(utterance.split()) <= 3

    if (decision == "yes" and short) or (
        _wants_resume(utterance) and not _looks_like_question(utterance)
    ):
        return {**update, "route": "booking", "booking_context": {"in_progress": True}}

    if decision == "no" and short:
        return {
            **update,
            "route": "finalize",
            "messages": [*update["messages"], AIMessage(content=BOOKING_ON_HOLD_TEXT)],
            "final_response_text": BOOKING_ON_HOLD_TEXT,
        }

    return {**update, "route": "faq", "response_suffix": RESUME_OFFER_SUFFIX}


async def _route_mid_booking(utterance: str, ctx: dict, update: dict) -> dict:
    """Booking is actively in progress. Stay on the booking branch unless
    the utterance is an off-topic question, in which case ask for
    confirmation before exiting the booking flow."""
    if _keyword_route(utterance) == "booking" or not _looks_like_question(utterance):
        return {**update, "route": "booking"}

    label = await _classify(BOOKING_INTERRUPT_CLASSIFIER_PROMPT, utterance)
    if "question" not in label:
        return {**update, "route": "booking"}

    return {
        **update,
        "route": "finalize",
        "messages": [*update["messages"], AIMessage(content=EXIT_CONFIRMATION_TEXT)],
        "final_response_text": EXIT_CONFIRMATION_TEXT,
        "booking_context": {
            **ctx,
            "awaiting_exit_confirmation": True,
            "pending_question": utterance,
        },
    }


@traced_node("route")
async def intent_router(state: ConversationState) -> dict:
    utterance = state["user_utterance"]
    ctx = state.get("booking_context") or {}
    # response_prefix/suffix are per-turn presentation state -- always reset
    # here so values checkpointed on a previous turn never leak forward.
    update: dict = {
        "messages": [HumanMessage(content=utterance)],
        "response_prefix": None,
        "response_suffix": None,
    }

    if state.get("pending_action") or ctx.get("awaiting_confirmation"):
        # A terminal action awaits the user's answer: resolved structurally
        # by confirmation_resolve, never by an LLM. Takes precedence over
        # every other mid-booking flow.
        return {**update, "route": "confirm"}
    if ctx.get("awaiting_exit_confirmation"):
        return await _resolve_exit_confirmation(utterance, ctx, update)
    if ctx.get("paused"):
        return _route_while_paused(utterance, update)
    if ctx:
        return await _route_mid_booking(utterance, ctx, update)

    route = _keyword_route(utterance)
    streak = 0
    if route is None:
        try:
            label = await _classify(INTENT_ROUTER_SYSTEM_PROMPT, utterance)
        except Exception:
            label = ""
        if "booking" in label:
            route = "booking"
        elif "faq" in label:
            route = "faq"
        else:
            # Classifier failed to produce a known label (or errored).
            # Answer on the faq branch anyway, but count the failure --
            # two in a row trips the handoff trigger at the turn gate.
            route = "faq"
            streak = state.get("router_unclassified_streak", 0) + 1

    if route == "booking":
        # ctx is empty on this path, so this is a fresh booking intent,
        # not a continuation turn of an in-progress booking.
        observe_funnel_stage("intent_detected")
    return {**update, "route": route, "router_unclassified_streak": streak}
