"""Phase 2: the confidence_gate node -- stake resolution, the tier table,
bounded escalation, and the structural guarantee that gated turns never
reach an LLM."""

from __future__ import annotations

import pytest

from app.agent.graph import _route_after_gate, build_graph
from app.agent.nodes.confidence_gate import (
    REPROMPT_CONFIRMATION_TEXT,
    REPROMPT_FAQ_TEXT,
    REPROMPT_SLOT_CONSTRAINED_TEXT,
    SPELL_OFFER_TEXT,
    _turn_stake,
    confidence_gate,
)
from app.agent.nodes.response_finalizer import response_finalizer
from app.config import settings

IN_PROGRESS = {"in_progress": True}
PAUSED = {"in_progress": True, "paused": True}
AWAITING_EXIT = {"in_progress": True, "awaiting_exit_confirmation": True}
AWAITING_CONFIRM = {"in_progress": True, "awaiting_confirmation": True}  # Phase 5 flag

# Derived from the configured thresholds, never hardcoded: these values
# assert the *shape* of the tier table, and the thresholds themselves are
# tuning knobs that move with the STT model (see config.py). Literals here
# silently turn a re-tune into a test failure that says nothing useful.
HIGH = settings.stt_confidence_high_threshold
LOW = settings.stt_confidence_low_threshold
CONF_HIGH = min(1.0, HIGH + 0.2)
CONF_MID = (HIGH + LOW) / 2
CONF_LOW = max(0.0, LOW - 0.05)


# ------------------------------------------------------------------- stake


@pytest.mark.parametrize(
    "ctx,expected",
    [
        ({}, "faq"),
        (IN_PROGRESS, "slot_filling"),
        (PAUSED, "faq"),  # questions during a paused booking are faq turns
        (AWAITING_EXIT, "confirmation"),
        (AWAITING_CONFIRM, "confirmation"),
    ],
)
def test_turn_stake(ctx, expected):
    assert _turn_stake(ctx) == expected


# --------------------------------------------------------------- tier table


@pytest.mark.parametrize(
    "confidence,ctx,expected_gate,expected_text",
    [
        # high tier: proceed everywhere
        (CONF_HIGH, {}, "proceed", None),
        (CONF_HIGH, IN_PROGRESS, "proceed", None),
        (CONF_HIGH, AWAITING_EXIT, "proceed", None),
        (HIGH, {}, "proceed", None),  # boundary: >= high is high
        # mid tier
        (CONF_MID, {}, "proceed", None),
        (CONF_MID, AWAITING_EXIT, "reprompt", REPROMPT_CONFIRMATION_TEXT),
        # low tier: re-prompt everywhere, constrained for slot-filling
        (CONF_LOW, {}, "reprompt", REPROMPT_FAQ_TEXT),
        (CONF_LOW, IN_PROGRESS, "reprompt", REPROMPT_SLOT_CONSTRAINED_TEXT),
        (CONF_LOW, AWAITING_EXIT, "reprompt", REPROMPT_CONFIRMATION_TEXT),
        (LOW - 0.01, {}, "reprompt", REPROMPT_FAQ_TEXT),  # boundary: < low is low
    ],
)
async def test_tier_table(confidence, ctx, expected_gate, expected_text):
    state = {
        "user_utterance": "mumble mumble",
        "input_confidence": confidence,
        "booking_context": ctx,
    }
    result = await confidence_gate(state)
    assert result["stt_gate"] == expected_gate
    if expected_text is not None:
        assert result["final_response_text"] == expected_text
        # gated turns append this turn's Human + canned AI message themselves
        assert [m.content for m in result["messages"]] == ["mumble mumble", expected_text]
        # booking_context is untouched so the flow resumes where it left off
        assert "booking_context" not in result


async def test_mid_slot_filling_proceeds_with_inline_readback():
    state = {
        "user_utterance": "tuesday at two pm",
        "input_confidence": CONF_MID,
        "booking_context": IN_PROGRESS,
    }
    result = await confidence_gate(state)
    assert result["stt_gate"] == "proceed"
    assert result["stt_reflection_prefix"] == 'I heard: "tuesday at two pm". '
    assert result["consecutive_low_confidence"] == 0
    assert "messages" not in result  # intent_router still owns the append


async def test_missing_confidence_proceeds():
    result = await confidence_gate({"user_utterance": "hello", "input_confidence": None})
    assert result["stt_gate"] == "proceed"


async def test_thresholds_are_config_driven(monkeypatch):
    monkeypatch.setattr(settings, "stt_confidence_high_threshold", 0.95)
    result = await confidence_gate(
        {"user_utterance": "hello", "input_confidence": 0.9, "booking_context": {}}
    )
    # 0.9 is mid tier under the raised threshold -> still proceeds on faq...
    assert result["stt_gate"] == "proceed"
    monkeypatch.setattr(settings, "stt_confidence_low_threshold", 0.92)
    result = await confidence_gate(
        {"user_utterance": "hello", "input_confidence": 0.9, "booking_context": {}}
    )
    # ...and low tier once the low threshold rises above it -> re-prompt
    assert result["stt_gate"] == "reprompt"


# --------------------------------------------------------------- escalation


async def test_escalation_ladder_is_bounded():
    def state(count: int) -> dict:
        return {
            "user_utterance": "static noise",
            "input_confidence": CONF_LOW,
            "booking_context": {},
            "consecutive_low_confidence": count,
        }

    first = await confidence_gate(state(0))
    assert first["final_response_text"] == REPROMPT_FAQ_TEXT
    assert first["consecutive_low_confidence"] == 1

    second = await confidence_gate(state(first["consecutive_low_confidence"]))
    assert second["final_response_text"] == SPELL_OFFER_TEXT
    assert second["consecutive_low_confidence"] == 2

    third = await confidence_gate(state(second["consecutive_low_confidence"]))
    # handoff (disabled): the third strike used to route to the handoff
    # node, which owned the packaging/reply. With handoff off the ladder
    # tops out here and keeps offering spelled input.
    # assert third["stt_gate"] == "handoff"
    # assert third["handoff_reason"] == "low_confidence"
    assert third["stt_gate"] == "reprompt"
    assert third["final_response_text"] == SPELL_OFFER_TEXT
    assert third["consecutive_low_confidence"] == 3


async def test_confident_turn_resets_streak():
    result = await confidence_gate(
        {
            "user_utterance": "book an appointment",
            "input_confidence": CONF_HIGH,
            "consecutive_low_confidence": 2,
        }
    )
    assert result["consecutive_low_confidence"] == 0


# ------------------------------------------------------------- graph wiring


@pytest.mark.parametrize(
    "gate,expected",
    [
        ("proceed", "intent_router"),
        ("reprompt", "response_finalizer"),
        # ("handoff", "handoff"),  # handoff (disabled)
        (None, "intent_router"),  # states predating the gate field
    ],
)
def test_route_after_gate(gate, expected):
    state = {"stt_gate": gate} if gate is not None else {}
    assert _route_after_gate(state) == expected


async def test_gated_turn_never_reaches_an_llm(monkeypatch):
    """End-to-end through the compiled graph: a low-confidence turn must
    produce the canned re-prompt without a single LLM call."""
    import app.agent.llm as llm_module

    def explode():
        raise AssertionError("LLM was called on a gated turn")

    monkeypatch.setattr(llm_module, "get_llm", explode)
    monkeypatch.setattr(llm_module, "get_booking_llm", explode)

    graph = build_graph().compile()
    result = await graph.ainvoke(
        {
            "session_id": "s-gate",
            "user_utterance": "garbled audio text",
            "input_confidence": CONF_LOW,
        }
    )
    assert result["final_response_text"] == REPROMPT_FAQ_TEXT
    assert result["consecutive_low_confidence"] == 1


async def test_reflection_prefix_applied_by_finalizer():
    result = await response_finalizer(
        {
            "final_response_text": "And which clinic works for you?",
            "stt_reflection_prefix": 'I heard: "tuesday at two". ',
        }
    )
    assert (
        result["final_response_text"]
        == 'I heard: "tuesday at two". And which clinic works for you?'
    )

