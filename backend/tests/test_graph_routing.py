from types import SimpleNamespace

import pytest

from app.agent.graph import (
    _route_after_booking_agent,
    _route_after_cache_check,
    _route_after_intent,
)
from app.agent.nodes.intent_router import GREETING_TEXT, intent_router


def _explode_on_llm(monkeypatch):
    """Any LLM construction on these paths is the failure under test."""
    import app.agent.llm as llm_module

    def _boom():
        raise AssertionError("LLM should not be called on this path")

    monkeypatch.setattr(llm_module, "get_classifier_llm", _boom)
    monkeypatch.setattr(llm_module, "get_llm", _boom)


async def test_keyword_routes_to_booking():
    state = {"user_utterance": "I'd like to book an appointment with a dermatologist"}
    result = await intent_router(state)
    assert result["route"] == "booking"
    assert result["messages"][0].content == state["user_utterance"]


async def test_in_progress_booking_short_circuits_to_booking():
    state = {
        "user_utterance": "2pm works for me",
        "booking_context": {"in_progress": True},
    }
    result = await intent_router(state)
    assert result["route"] == "booking"


async def test_ambiguous_utterance_falls_back_to_llm(monkeypatch):
    state = {"user_utterance": "tell me about your company"}

    class FakeLLM:
        async def ainvoke(self, _messages):
            return SimpleNamespace(content="faq")

    import app.agent.llm as llm_module

    monkeypatch.setattr(llm_module, "get_classifier_llm", lambda: FakeLLM())

    result = await intent_router(state)
    assert result["route"] == "faq"
    # intent_router swallows classifier errors and defaults to faq, so the
    # route alone can't distinguish "classifier said faq" from "classifier
    # blew up". A zero streak is what pins the former.
    assert result["router_unclassified_streak"] == 0


@pytest.mark.parametrize("greeting", ["hi", "Hello!", "  hey there  ", "Good morning"])
async def test_bare_greeting_answered_from_constant_without_llm(monkeypatch, greeting):
    _explode_on_llm(monkeypatch)
    result = await intent_router({"user_utterance": greeting})

    assert result["route"] == "finalize"
    assert result["final_response_text"] == GREETING_TEXT
    # finalize goes straight to response_finalizer -- no cache check, no
    # faq_answer, so the turn costs no LLM call and no embedding.
    assert _route_after_intent(result) == "response_finalizer"
    # The user's turn and the canned reply are both appended here, since
    # no downstream LLM node runs to append a response.
    assert [m.content for m in result["messages"]] == [greeting, GREETING_TEXT]


async def test_greeting_prefix_is_not_treated_as_a_bare_greeting():
    # Only whole-utterance greetings take the canned path; a greeting that
    # opens a real request must still route on its content.
    result = await intent_router({"user_utterance": "hi, can I book an appointment?"})
    assert result["route"] == "booking"


async def test_greeting_mid_booking_stays_on_the_booking_branch(monkeypatch):
    _explode_on_llm(monkeypatch)
    result = await intent_router(
        {"user_utterance": "hello", "booking_context": {"in_progress": True}}
    )
    assert result["route"] == "booking"
    assert "final_response_text" not in result


@pytest.mark.parametrize(
    "utterance",
    [
        "what are your hours",
        "how much does it cost",
        "do you take insurance",
        "where are you located",
    ],
)
async def test_faq_keywords_route_without_the_classifier(monkeypatch, utterance):
    _explode_on_llm(monkeypatch)
    result = await intent_router({"user_utterance": utterance})
    assert result["route"] == "faq"
    assert result["router_unclassified_streak"] == 0


async def test_booking_keywords_win_over_faq_keywords(monkeypatch):
    # "cost" is an faq keyword and "appointment" a booking one; a booking
    # in the making must not be answered as a policy question.
    _explode_on_llm(monkeypatch)
    result = await intent_router({"user_utterance": "how much does an appointment cost"})
    assert result["route"] == "booking"


@pytest.mark.parametrize(
    "route,expected",
    [("booking", "booking_agent"), ("clarify", "faq_answer"), ("faq", "semantic_cache_check")],
)
def test_route_after_intent(route, expected):
    assert _route_after_intent({"route": route}) == expected


@pytest.mark.parametrize(
    "cache_hit,expected", [(True, "response_finalizer"), (False, "faq_answer")]
)
def test_route_after_cache_check(cache_hit, expected):
    assert _route_after_cache_check({"cache_hit": cache_hit}) == expected


def test_route_after_booking_agent_with_tool_calls():
    msg = SimpleNamespace(tool_calls=[{"name": "list_doctors", "args": {}}])
    assert _route_after_booking_agent({"messages": [msg]}) == "tool_executor"


def test_route_after_booking_agent_without_tool_calls():
    msg = SimpleNamespace(tool_calls=[])
    assert _route_after_booking_agent({"messages": [msg]}) == "response_finalizer"
