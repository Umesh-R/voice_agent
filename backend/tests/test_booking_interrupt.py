"""The mid-booking interruption flow: an off-topic question during a booking
asks for confirmation before exiting; yes resets the booking, no pauses it
and keeps answering questions with an offer to resume."""

from types import SimpleNamespace

from app.agent.graph import _route_after_intent
from app.agent.nodes.intent_router import (
    BOOKING_ON_HOLD_TEXT,
    BOOKING_RESET_PREFIX,
    EXIT_CONFIRMATION_TEXT,
    RESUME_OFFER_SUFFIX,
    intent_router,
)
from app.agent.nodes.response_finalizer import response_finalizer


def _fake_llm(monkeypatch, label: str):
    class FakeLLM:
        async def ainvoke(self, _messages):
            return SimpleNamespace(content=label)

    import app.agent.llm as llm_module

    monkeypatch.setattr(llm_module, "get_classifier_llm", lambda: FakeLLM())


def _no_llm(monkeypatch):
    import app.agent.llm as llm_module

    def _boom():
        raise AssertionError("LLM should not be called on this path")

    # Both, so a path that quietly switched clients would still fail here.
    monkeypatch.setattr(llm_module, "get_classifier_llm", _boom)
    monkeypatch.setattr(llm_module, "get_llm", _boom)


async def test_mid_booking_question_asks_exit_confirmation(monkeypatch):
    _fake_llm(monkeypatch, "question")
    state = {
        "user_utterance": "what insurance plans are accepted here",
        "booking_context": {"in_progress": True},
    }
    result = await intent_router(state)
    assert result["route"] == "finalize"
    assert result["final_response_text"] == EXIT_CONFIRMATION_TEXT
    assert result["messages"][-1].content == EXIT_CONFIRMATION_TEXT
    ctx = result["booking_context"]
    assert ctx["awaiting_exit_confirmation"] is True
    assert ctx["pending_question"] == state["user_utterance"]
    assert ctx["in_progress"] is True


async def test_mid_booking_question_classified_as_booking_stays_booking(monkeypatch):
    _fake_llm(monkeypatch, "booking")
    state = {
        "user_utterance": "what about tuesday afternoon instead?",
        "booking_context": {"in_progress": True},
    }
    result = await intent_router(state)
    assert result["route"] == "booking"


async def test_mid_booking_slot_answer_needs_no_llm(monkeypatch):
    _no_llm(monkeypatch)
    state = {
        "user_utterance": "2pm works for me",
        "booking_context": {"in_progress": True},
    }
    result = await intent_router(state)
    assert result["route"] == "booking"


async def test_exit_confirmed_resets_booking_and_answers_pending(monkeypatch):
    _no_llm(monkeypatch)  # "yes" resolves rule-based
    state = {
        "user_utterance": "yes please",
        "booking_context": {
            "in_progress": True,
            "awaiting_exit_confirmation": True,
            "pending_question": "what are your working hours",
        },
    }
    result = await intent_router(state)
    assert result["route"] == "faq"
    assert result["booking_context"] == {}
    assert result["user_utterance"] == "what are your working hours"
    assert result["response_prefix"] == BOOKING_RESET_PREFIX
    assert result["response_suffix"] is None


async def test_exit_declined_pauses_booking_and_answers_pending(monkeypatch):
    _no_llm(monkeypatch)
    state = {
        "user_utterance": "no",
        "booking_context": {
            "in_progress": True,
            "awaiting_exit_confirmation": True,
            "pending_question": "what are your working hours",
        },
    }
    result = await intent_router(state)
    assert result["route"] == "faq"
    assert result["booking_context"] == {"in_progress": True, "paused": True}
    assert result["user_utterance"] == "what are your working hours"
    assert result["response_suffix"] == RESUME_OFFER_SUFFIX
    assert result["response_prefix"] is None


async def test_unclear_confirmation_reply_pauses_and_answers_new_question(monkeypatch):
    _fake_llm(monkeypatch, "other")
    state = {
        "user_utterance": "actually tell me about parking first",
        "booking_context": {
            "in_progress": True,
            "awaiting_exit_confirmation": True,
            "pending_question": "what are your working hours",
        },
    }
    result = await intent_router(state)
    assert result["route"] == "faq"
    assert result["booking_context"] == {"in_progress": True, "paused": True}
    assert result["user_utterance"] == "actually tell me about parking first"
    assert result["response_suffix"] == RESUME_OFFER_SUFFIX


async def test_paused_booking_answers_more_questions_with_resume_offer(monkeypatch):
    _no_llm(monkeypatch)
    state = {
        "user_utterance": "what payment methods do you take",
        "booking_context": {"in_progress": True, "paused": True},
    }
    result = await intent_router(state)
    assert result["route"] == "faq"
    assert result["response_suffix"] == RESUME_OFFER_SUFFIX
    # booking_context not in the update -> paused state persists via checkpoint
    assert "booking_context" not in result


async def test_paused_booking_resumes_on_continue(monkeypatch):
    _no_llm(monkeypatch)
    state = {
        "user_utterance": "let's continue with the booking",
        "booking_context": {"in_progress": True, "paused": True},
    }
    result = await intent_router(state)
    assert result["route"] == "booking"
    assert result["booking_context"] == {"in_progress": True}


async def test_paused_booking_bare_no_parks_politely(monkeypatch):
    _no_llm(monkeypatch)
    state = {
        "user_utterance": "no",
        "booking_context": {"in_progress": True, "paused": True},
    }
    result = await intent_router(state)
    assert result["route"] == "finalize"
    assert result["final_response_text"] == BOOKING_ON_HOLD_TEXT
    assert result["messages"][-1].content == BOOKING_ON_HOLD_TEXT


def test_route_after_intent_finalize():
    assert _route_after_intent({"route": "finalize"}) == "response_finalizer"


async def test_finalizer_applies_prefix_and_suffix():
    result = await response_finalizer(
        {
            "final_response_text": "We're open nine to nine.",
            "response_prefix": BOOKING_RESET_PREFIX,
            "response_suffix": RESUME_OFFER_SUFFIX,
        }
    )
    assert result["final_response_text"] == (
        BOOKING_RESET_PREFIX + "We're open nine to nine." + RESUME_OFFER_SUFFIX
    )


async def test_finalizer_without_prefix_suffix_unchanged():
    result = await response_finalizer({"final_response_text": "Hello there."})
    assert result["final_response_text"] == "Hello there."
