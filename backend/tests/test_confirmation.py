"""Phase 5: explicit confirmation as graph structure.

The routers guarantee terminal tool calls can only execute via
confirmation_resolve's `confirmed` edge; prepare validates before asking
and refuses re-proposals of rejected slots; cancel demands the user state
the appointment date. The final test drives the full compiled graph
through a propose -> confirm -> execute conversation."""

from __future__ import annotations

from collections import deque

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from prometheus_client import REGISTRY

import app.agent.tools.booking_tools as bt
from app.agent.graph import (
    _route_after_booking_agent,
    _route_after_intent,
    _route_after_prepare,
    _route_after_resolve,
    build_graph,
)
from app.agent.nodes.confirmation import (
    ABANDON_TEXT,
    CANCEL_DATE_REPROMPT_TEXT,
    confirmation_prepare,
    confirmation_resolve,
)
from app.agent.nodes.intent_router import intent_router
from app.services.booking_client import BookingClient
from tests.dates import MONDAY, SATURDAY, TUESDAY, iso_local, iso_utc, spoken
from tests.fixtures import mock_booking_api as mock

SLOT_ISO_UTC = iso_utc(MONDAY, 9)  # a future Monday, 09:00 IST
CREATE_ARGS = {"doctor_id": "doc-1", "when": spoken(MONDAY), "patient_id": "pat-1"}


def _sample(name: str, labels: dict[str, str]) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
async def booking_env(monkeypatch):
    mock.reset()
    transport = httpx.ASGITransport(app=mock.app)
    client = BookingClient(base_url="http://mock", api_key="test-key", transport=transport)
    redis = FakeAsyncRedis()
    monkeypatch.setattr(bt, "_client", client)
    monkeypatch.setattr(bt, "get_redis", lambda: redis)
    yield client
    await client.aclose()


def _tool_call(name: str, args: dict, call_id: str = "tc-1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _propose_state(tool_calls: list[dict], **overrides) -> dict:
    state = {
        "session_id": "sess-1",
        "patient_id": "pat-1",
        "user_timezone": None,
        "messages": [AIMessage(content="", tool_calls=tool_calls)],
        "booking_context": {"in_progress": True},
    }
    state.update(overrides)
    return state


def _pending_create(attempts: int = 0) -> dict:
    return {
        "kind": "create",
        "tool_name": "create_appointment",
        "args": {"doctor_id": "doc-1", "when": SLOT_ISO_UTC, "patient_id": "pat-1"},
        "readback": "Book Dr. Anjali Rao on Monday 10 August at 9:00 am -- yes or no?",
        "attempts": attempts,
        "reject_key": f"create|doc-1|{SLOT_ISO_UTC}",
        "appointment_date": None,
    }


def _resolve_state(utterance: str, pending: dict, **overrides) -> dict:
    state = {
        "user_utterance": utterance,
        "user_timezone": None,
        "pending_action": pending,
        "booking_context": {"in_progress": True, "awaiting_confirmation": True},
        "messages": [],
    }
    state.update(overrides)
    return state


# ------------------------------------------------------------------ routers


def test_terminal_tool_calls_are_intercepted():
    msg = AIMessage(content="", tool_calls=[_tool_call("create_appointment", {})])
    assert _route_after_booking_agent({"messages": [msg]}) == "confirmation_prepare"


def test_read_only_tool_calls_execute_directly():
    msg = AIMessage(content="", tool_calls=[_tool_call("list_doctors", {})])
    assert _route_after_booking_agent({"messages": [msg]}) == "tool_executor"


def test_confirm_route_goes_to_resolve():
    assert _route_after_intent({"route": "confirm"}) == "confirmation_resolve"


@pytest.mark.parametrize(
    "outcome,expected",
    [
        ("confirmed", "tool_executor"),
        ("rejected", "booking_agent"),
        ("reprompt", "response_finalizer"),
        ("abandoned", "response_finalizer"),
    ],
)
def test_route_after_resolve(outcome, expected):
    assert _route_after_resolve({"confirm_outcome": outcome}) == expected


async def test_intent_router_prioritizes_pending_confirmation():
    result = await intent_router(
        {
            "user_utterance": "yes",
            "booking_context": {"in_progress": True, "awaiting_confirmation": True},
            "pending_action": _pending_create(),
        }
    )
    assert result["route"] == "confirm"


# ------------------------------------------------------------------ prepare


async def test_prepare_valid_create_asks_readback(booking_env):
    before = _sample("booking_funnel_total", {"stage": "slots_filled"})
    result = await confirmation_prepare(
        _propose_state([_tool_call("create_appointment", CREATE_ARGS)])
    )

    assert result["confirm_outcome"] == "asked"
    pending = result["pending_action"]
    assert pending["args"]["when"] == SLOT_ISO_UTC  # canonicalized at propose time
    readback = result["final_response_text"]
    assert "Dr. Anjali Rao" in readback
    assert f"Monday {MONDAY.day} {MONDAY.strftime('%B')} at 9:00 am" in readback
    assert readback.endswith("yes or no?")
    # the pending tool_use is answered so the message protocol stays valid
    tool_msg, ai_msg = result["messages"]
    assert isinstance(tool_msg, ToolMessage) and tool_msg.tool_call_id == "tc-1"
    assert isinstance(ai_msg, AIMessage)
    assert result["booking_context"]["awaiting_confirmation"] is True
    assert mock._call_counts.get("create", 0) == 0  # nothing executed
    assert _sample("booking_funnel_total", {"stage": "slots_filled"}) == before + 1


async def test_prepare_invalid_slot_loops_back_to_llm(booking_env):
    args = {**CREATE_ARGS, "when": iso_local(SATURDAY, 10)}  # weekend
    result = await confirmation_prepare(
        _propose_state([_tool_call("create_appointment", args)])
    )
    assert result["confirm_outcome"] == "invalid"
    assert result["pending_action"] is None
    assert "closed" in result["messages"][-1].content


async def test_prepare_refuses_when_no_patient_is_identified(booking_env):
    """create_appointment's patient_id is optional so identified sessions
    are never asked for one -- which makes an unidentified session
    reachable here. It must be refused BEFORE the readback: confirming a
    booking that cannot execute is worse than asking up front."""
    args = {k: v for k, v in CREATE_ARGS.items() if k != "patient_id"}
    result = await confirmation_prepare(
        _propose_state([_tool_call("create_appointment", args)], patient_id=None)
    )
    assert result["confirm_outcome"] == "invalid"
    assert result["pending_action"] is None  # nothing read back, nothing pending
    assert "missing_patient_id" in result["messages"][-1].content
    assert mock._call_counts.get("create", 0) == 0


async def test_prepare_unavailable_slot_offers_alternatives(booking_env):
    args = {**CREATE_ARGS, "when": iso_local(MONDAY, 12)}  # not an open slot
    result = await confirmation_prepare(
        _propose_state([_tool_call("create_appointment", args)])
    )
    assert result["confirm_outcome"] == "invalid"
    assert "slot_unavailable" in result["messages"][-1].content


async def test_prepare_refuses_previously_rejected_slot(booking_env):
    result = await confirmation_prepare(
        _propose_state(
            [_tool_call("create_appointment", CREATE_ARGS)],
            rejected_slots=[f"create|doc-1|{SLOT_ISO_UTC}"],
        )
    )
    assert result["confirm_outcome"] == "invalid"
    assert "already declined" in result["messages"][-1].content


async def test_prepare_answers_every_tool_call(booking_env):
    calls = [
        _tool_call("get_availability", {"doctor_id": "doc-1", "date": "monday"}, "tc-a"),
        _tool_call("create_appointment", CREATE_ARGS, "tc-b"),
    ]
    result = await confirmation_prepare(_propose_state(calls))
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert {m.tool_call_id for m in tool_msgs} == {"tc-a", "tc-b"}


async def test_prepare_cancel_asks_for_the_date(booking_env):
    appt = await booking_env.create_appointment(
        doctor_id="doc-1", slot_time=SLOT_ISO_UTC, patient_id="pat-1", idempotency_key="k1"
    )
    result = await confirmation_prepare(
        _propose_state([_tool_call("cancel_appointment", {"appointment_id": appt.id})])
    )
    assert result["confirm_outcome"] == "asked"
    readback = result["final_response_text"]
    assert "Dr. Anjali Rao" in readback
    assert "say the date" in readback
    # the date itself is NOT leaked -- the user must recall it
    assert str(MONDAY.day) not in readback
    assert result["pending_action"]["appointment_date"] == MONDAY.isoformat()


# ------------------------------------------------------------------ resolve


async def test_resolve_affirmative_executes(booking_env):
    before = _sample("booking_funnel_total", {"stage": "confirmed"})
    result = await confirmation_resolve(_resolve_state("yes please", _pending_create()))

    assert result["confirm_outcome"] == "confirmed"
    assert result["pending_action"] is None
    (execute,) = result["messages"]
    assert execute.tool_calls[0]["name"] == "create_appointment"
    assert execute.tool_calls[0]["args"]["when"] == SLOT_ISO_UTC
    assert result["booking_context"] == {"in_progress": True}
    assert _sample("booking_funnel_total", {"stage": "confirmed"}) == before + 1


async def test_resolve_rejection_records_slot_and_returns_to_llm(booking_env):
    result = await confirmation_resolve(
        _resolve_state("no, that doesn't work", _pending_create())
    )
    assert result["confirm_outcome"] == "rejected"
    assert result["pending_action"] is None
    assert f"create|doc-1|{SLOT_ISO_UTC}" in result["rejected_slots"]
    assert "awaiting_confirmation" not in result["booking_context"]


async def test_resolve_unclear_reprompts_once(booking_env):
    result = await confirmation_resolve(_resolve_state("ummm banana", _pending_create()))
    assert result["confirm_outcome"] == "reprompt"
    assert result["pending_action"]["attempts"] == 1
    assert "yes or no" in result["final_response_text"]


async def test_resolve_second_unclear_abandons(booking_env):
    result = await confirmation_resolve(
        _resolve_state("still garbled", _pending_create(attempts=1))
    )
    assert result["confirm_outcome"] == "abandoned"
    assert result["pending_action"] is None
    assert result["final_response_text"] == ABANDON_TEXT
    assert mock._call_counts.get("create", 0) == 0


def _pending_cancel() -> dict:
    return {
        "kind": "cancel",
        "tool_name": "cancel_appointment",
        "args": {"appointment_id": "appt-1"},
        "readback": "You'd like to cancel...",
        "attempts": 0,
        "reject_key": "cancel|appt-1|x",
        "appointment_date": MONDAY.isoformat(),
    }


async def test_cancel_bare_yes_is_not_consent(booking_env):
    result = await confirmation_resolve(_resolve_state("yes", _pending_cancel()))
    assert result["confirm_outcome"] == "reprompt"
    assert result["final_response_text"] == CANCEL_DATE_REPROMPT_TEXT


async def test_cancel_correct_date_confirms(booking_env):
    stated = f"{MONDAY.strftime('%B')} {MONDAY.day}".lower()
    result = await confirmation_resolve(_resolve_state(stated, _pending_cancel()))
    assert result["confirm_outcome"] == "confirmed"
    assert result["messages"][0].tool_calls[0]["name"] == "cancel_appointment"


async def test_cancel_wrong_date_does_not_confirm(booking_env):
    stated = f"{TUESDAY.strftime('%B')} {TUESDAY.day}".lower()
    result = await confirmation_resolve(_resolve_state(stated, _pending_cancel()))
    assert result["confirm_outcome"] == "reprompt"


async def test_cancel_no_keeps_the_appointment(booking_env):
    result = await confirmation_resolve(_resolve_state("no, keep it", _pending_cancel()))
    assert result["confirm_outcome"] == "rejected"


# ---------------------------------------------------------- full graph


async def test_full_propose_confirm_execute_flow(booking_env, monkeypatch):
    import app.agent.llm as llm_module

    responses = deque(
        [
            AIMessage(content="", tool_calls=[_tool_call("create_appointment", CREATE_ARGS, "t1")]),
            AIMessage(content="You're booked with Dr. Rao!"),
        ]
    )

    class FakeLLM:
        async def ainvoke(self, _messages):
            return responses.popleft()

    monkeypatch.setattr(llm_module, "get_llm", lambda: FakeLLM())
    monkeypatch.setattr(
        "app.agent.nodes.booking_agent.get_booking_llm", lambda: FakeLLM()
    )

    graph = build_graph().compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "t-confirm"}}
    base = {"session_id": "sess-g", "patient_id": "pat-1", "input_confidence": 0.9}

    turn1 = await graph.ainvoke(
        {**base, "user_utterance": f"book doctor rao for {spoken(MONDAY)}"}, config=cfg
    )
    assert turn1["final_response_text"].endswith("yes or no?")
    assert mock._call_counts.get("create", 0) == 0  # proposed, not executed

    turn2 = await graph.ainvoke({**base, "user_utterance": "yes"}, config=cfg)
    assert mock._call_counts["create"] == 1
    assert turn2["final_response_text"] == "You're booked with Dr. Rao!"
    assert turn2["booking_context"] == {}  # terminal action completed

