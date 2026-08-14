"""Per-turn gate: first node of every turn, before intent_router.

Two structural jobs, both enforced by graph edges rather than prompts:

1. STT confidence gating (Phase 2) -- the stake-dependent threshold table:

    tier (config-driven)   faq turn     slot-filling turn        confirmation turn
    conf >= high           proceed      proceed                  proceed
    low <= conf < high     proceed      proceed + inline         re-prompt
                                        readback of what was
                                        heard (no extra turn)
    conf < low             re-prompt    re-prompt w/ constraint  re-prompt

   Stake comes from checkpointed booking_context (pending confirmation ->
   confirmation turn; active un-paused booking -> slot-filling; else faq).
   Escalation is bounded via `consecutive_low_confidence` (reset on any
   turn that proceeds): the 2nd consecutive re-prompt offers
   spelled/digit-by-digit input, the 3rd hands off.

2. Degradation triggers (Phase 6) -- DISABLED for now. Every turn used to
   be checked, before any LLM spend, for reasons to stop digging: an
   explicit request for a human, frustration cues, a tool-error streak,
   the router failing to classify repeatedly, or a booking dragging past
   the turn-count threshold. Any hit routed to the handoff node (which
   packages transcript + partial slots); once handed off, later turns got
   a short holding response. All of that is commented out below (marked
   "handoff (disabled)"); with it off, the escalation ladder tops out at
   the spell/digit-by-digit offer and simply repeats it.

Re-prompt turns route straight to response_finalizer -- zero LLM calls --
and this node appends both the turn's HumanMessage and its canned
AIMessage (intent_router, the usual single append point, never runs on
that path).

An `input_confidence` of None (text modality, older STT service, tests)
skips confidence gating but not the degradation triggers.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from app.agent.state import ConversationState
from app.config import settings
from app.observability import observe_gate_decision, record_outcome, record_route

REPROMPT_FAQ_TEXT = "Sorry, I didn't catch that clearly. Could you say that again?"
REPROMPT_SLOT_CONSTRAINED_TEXT = (
    "Sorry, I didn't catch that. Let's take it one detail at a time -- for "
    "the date, just say the day, like 'Tuesday'; for the time, just the "
    "hour, like '2 pm'."
)
REPROMPT_CONFIRMATION_TEXT = (
    "This step is important, so I want to be sure I heard you right -- "
    "could you say that once more?"
)
SPELL_OFFER_TEXT = (
    "I'm still having trouble hearing you clearly. Try spelling names "
    "letter by letter, or saying numbers one digit at a time -- that "
    "usually works much better. You can also type your reply in the box "
    "below."
)

# handoff (disabled): the phrase lists that used to escalate to a human.
# Explicit routes to a person won over everything else, including low
# confidence -- if ASR heard these words, believe them.
# _HUMAN_REQUEST_PHRASES = (
#     "human", "real person", "operator", "representative", "customer care",
#     "customer service", "talk to a person", "talk to someone", "speak to someone",
# )
# _FRUSTRATION_PHRASES = (
#     "ridiculous", "useless", "frustrat", "annoying", "stupid",
#     "not working", "fed up", "waste of time", "third time", "give up",
# )


def _turn_stake(booking_context: dict) -> str:
    if booking_context.get("awaiting_exit_confirmation") or booking_context.get(
        "awaiting_confirmation"
    ):
        return "confirmation"
    if booking_context.get("in_progress") and not booking_context.get("paused"):
        return "slot_filling"
    return "faq"


def _tier(confidence: float) -> str:
    if confidence >= settings.stt_confidence_high_threshold:
        return "high"
    if confidence >= settings.stt_confidence_low_threshold:
        return "mid"
    return "low"


def _first_reprompt_text(stake: str) -> str:
    if stake == "slot_filling":
        return REPROMPT_SLOT_CONSTRAINED_TEXT
    if stake == "confirmation":
        return REPROMPT_CONFIRMATION_TEXT
    return REPROMPT_FAQ_TEXT


# handoff (disabled): trigger evaluation and the state update it produced.
# def _handoff_trigger(state: ConversationState) -> str | None:
#     lowered = state["user_utterance"].lower()
#     if any(phrase in lowered for phrase in _HUMAN_REQUEST_PHRASES):
#         return "user_requested"
#     if any(phrase in lowered for phrase in _FRUSTRATION_PHRASES):
#         return "frustration"
#     if state.get("tool_error_streak", 0) >= settings.tool_error_handoff_streak:
#         return "tool_errors"
#     if (
#         state.get("router_unclassified_streak", 0)
#         >= settings.router_unclassified_handoff_streak
#     ):
#         return "router_unclassified"
#     ctx = state.get("booking_context") or {}
#     if ctx and state.get("turn_idx", 0) >= settings.handoff_turn_count_threshold:
#         return "long_conversation"
#     return None


# def _handoff_update(state: ConversationState, reason: str, **extra: object) -> dict:
#     return {
#         "stt_gate": "handoff",
#         "handoff_reason": reason,
#         "stt_reflection_prefix": None,
#         "messages": [HumanMessage(content=state["user_utterance"])],
#         "response_prefix": None,
#         "response_suffix": None,
#         **extra,
#     }


async def confidence_gate(state: ConversationState) -> dict:
    # handoff (disabled): the holding response for an already-handed-off
    # session, and the pre-LLM degradation trigger check.
    # from app.agent.nodes.handoff import POST_HANDOFF_TEXT
    #
    # if state.get("handed_off"):
    #     record_route("clarify")
    #     record_outcome("fallback")
    #     return {
    #         "stt_gate": "reprompt",  # canned response, straight to finalizer
    #         "stt_reflection_prefix": None,
    #         "messages": [
    #             HumanMessage(content=state["user_utterance"]),
    #             AIMessage(content=POST_HANDOFF_TEXT),
    #         ],
    #         "final_response_text": POST_HANDOFF_TEXT,
    #         "response_prefix": None,
    #         "response_suffix": None,
    #     }
    #
    # reason = _handoff_trigger(state)
    # if reason is not None:
    #     record_route("clarify")
    #     return _handoff_update(state, reason)

    confidence = state.get("input_confidence")
    stake = _turn_stake(state.get("booking_context") or {})
    tier = "high" if confidence is None else _tier(confidence)

    if tier == "high" or (tier == "mid" and stake == "faq"):
        observe_gate_decision(tier, stake, "proceed")
        return {
            "stt_gate": "proceed",
            "stt_reflection_prefix": None,
            "consecutive_low_confidence": 0,
        }

    if tier == "mid" and stake == "slot_filling":
        # Proceed, but fold a readback of what was heard into this same
        # reply so a misheard value surfaces without costing an extra turn.
        # Phase 4 upgrades this from raw transcript to the parsed slot value.
        observe_gate_decision(tier, stake, "proceed_reflect")
        return {
            "stt_gate": "proceed",
            "stt_reflection_prefix": f'I heard: "{state["user_utterance"]}". ',
            "consecutive_low_confidence": 0,
        }

    # Gated: low tier on any stake, or mid tier on a confirmation stake.
    gated_count = state.get("consecutive_low_confidence", 0) + 1

    # handoff (disabled): the last rung of the escalation ladder. Without
    # it the spell/digit offer below simply repeats.
    # if gated_count >= settings.stt_low_confidence_handoff_after:
    #     observe_gate_decision(tier, stake, "handoff")
    #     return _handoff_update(
    #         state, "low_confidence", consecutive_low_confidence=gated_count
    #     )

    if gated_count >= settings.stt_low_confidence_spell_offer_after:
        text = SPELL_OFFER_TEXT
    else:
        text = _first_reprompt_text(stake)

    observe_gate_decision(tier, stake, "reprompt")
    record_outcome("clarify")
    record_route("clarify")

    return {
        "stt_gate": "reprompt",
        "stt_reflection_prefix": None,
        "consecutive_low_confidence": gated_count,
        "messages": [
            HumanMessage(content=state["user_utterance"]),
            AIMessage(content=text),
        ],
        "final_response_text": text,
        "response_prefix": None,
        "response_suffix": None,
    }
