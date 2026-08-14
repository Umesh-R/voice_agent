"""Phase 3: idempotency for state-changing booking tools.

Covers key derivation, the Redis claim-then-store guard in isolation, and
the full tool path through LangGraph's ToolNode -- including the critical
checkpoint-replay case: re-executing the tool node must hit the booking
API exactly once."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from prometheus_client import REGISTRY

import app.agent.tools.booking_tools as bt
from app.agent.nodes.tool_executor import tool_executor
from app.agent.state import ConversationState
from app.services.booking_client import BookingClient
from app.services.idempotency import (
    IdempotencyConflict,
    IdempotencyGuard,
    booking_idem_key,
    operation_idem_key,
)
from tests.dates import MONDAY, TUESDAY, WEDNESDAY, iso_local, iso_utc
from tests.fixtures import mock_booking_api as mock

SLOT = iso_local(MONDAY, 9)  # always a future weekday; parsed in IST


# ------------------------------------------------------------------ keys


def test_booking_idem_key_is_stable_content_hash():
    key = booking_idem_key("sess", "pat", SLOT, "doc-1")
    assert key == booking_idem_key("sess", "pat", SLOT, "doc-1")
    assert len(key) == 32


@pytest.mark.parametrize(
    "other",
    [
        ("sess2", "pat", SLOT, "doc-1"),
        ("sess", "pat2", SLOT, "doc-1"),
        ("sess", "pat", iso_local(MONDAY, 10), "doc-1"),
        ("sess", "pat", SLOT, "doc-2"),
    ],
)
def test_booking_idem_key_varies_with_every_component(other):
    assert booking_idem_key("sess", "pat", SLOT, "doc-1") != booking_idem_key(*other)


def test_operation_idem_key_separates_operations_and_targets():
    cancel = operation_idem_key("appt-1", "cancel")
    assert cancel == operation_idem_key("appt-1", "cancel")
    assert cancel != operation_idem_key("appt-1", "reschedule")
    assert operation_idem_key("appt-1", "reschedule", "2pm") != operation_idem_key(
        "appt-1", "reschedule", "3pm"
    )


# ----------------------------------------------------------------- guard


def _counting_call(result: dict):
    calls = {"n": 0}

    async def call() -> dict:
        calls["n"] += 1
        return result

    return call, calls


async def test_guard_executes_once_and_replays_stored_result():
    guard = IdempotencyGuard(FakeAsyncRedis(), ttl_seconds=900)
    call, calls = _counting_call({"id": "a-1"})

    first, replayed_1 = await guard.run("k1", call)
    second, replayed_2 = await guard.run("k1", call)

    assert (first, replayed_1) == ({"id": "a-1"}, False)
    assert (second, replayed_2) == ({"id": "a-1"}, True)
    assert calls["n"] == 1


async def test_guard_conflict_when_pending_never_resolves():
    redis = FakeAsyncRedis()
    guard = IdempotencyGuard(redis, ttl_seconds=900, poll_attempts=2, poll_delay_seconds=0)
    await redis.set("idem:k2", json.dumps({"status": "pending"}))

    call, calls = _counting_call({"id": "x"})
    with pytest.raises(IdempotencyConflict):
        await guard.run("k2", call)
    assert calls["n"] == 0  # never called the API around someone else's claim


async def test_guard_polls_until_winner_stores_result():
    redis = FakeAsyncRedis()
    guard = IdempotencyGuard(redis, ttl_seconds=900, poll_attempts=10, poll_delay_seconds=0.02)
    await redis.set("idem:k3", json.dumps({"status": "pending"}))

    async def winner_finishes():
        await asyncio.sleep(0.05)
        await redis.set("idem:k3", json.dumps({"status": "done", "result": {"id": "w"}}))

    call, calls = _counting_call({"id": "loser"})
    task = asyncio.create_task(winner_finishes())
    result, replayed = await guard.run("k3", call)
    await task

    assert (result, replayed) == ({"id": "w"}, True)
    assert calls["n"] == 0


async def test_guard_releases_claim_on_failure_so_retry_can_run():
    guard = IdempotencyGuard(FakeAsyncRedis(), ttl_seconds=900)
    attempts = {"n": 0}

    async def flaky() -> dict:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("api down")
        return {"id": "ok"}

    with pytest.raises(RuntimeError):
        await guard.run("k4", flaky)
    result, replayed = await guard.run("k4", flaky)
    assert (result, replayed) == ({"id": "ok"}, False)
    assert attempts["n"] == 2


# ------------------------------------------------- tools through ToolNode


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


def _tool_graph():
    """ToolNode needs a LangGraph runtime for InjectedState, so tool tests
    run it as the single node of a minimal compiled graph."""
    graph = StateGraph(ConversationState)
    graph.add_node("tools", tool_executor)
    graph.add_edge(START, "tools")
    graph.add_edge("tools", END)
    return graph.compile()


_TOOL_GRAPH = _tool_graph()


def _tool_state(name: str, args: dict, session_id: str = "sess-1") -> dict:
    return {
        "session_id": session_id,
        "patient_id": "pat-1",
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": name, "args": args, "id": "call-1", "type": "tool_call"}],
            )
        ],
    }


async def _run_tool(name: str, args: dict, session_id: str = "sess-1") -> dict:
    out = await _TOOL_GRAPH.ainvoke(_tool_state(name, args, session_id))
    return json.loads(out["messages"][-1].content)


# `when` is resolved by the slot parser (Phase 4); ISO input parses too.
CREATE_ARGS = {"doctor_id": "doc-1", "when": SLOT, "patient_id": "pat-1"}


async def test_tool_node_replay_calls_api_exactly_once(booking_env):
    """The critical replay case: LangGraph resuming from a checkpoint can
    re-execute the tool node with the identical tool_call. The booking API
    must see exactly one request; the replay reads the stored result."""
    state = _tool_state("create_appointment", CREATE_ARGS)

    out1 = await _TOOL_GRAPH.ainvoke(state)
    out2 = await _TOOL_GRAPH.ainvoke(state)  # simulated checkpoint replay

    assert mock._call_counts.get("create", 0) == 1
    appt1 = json.loads(out1["messages"][-1].content)
    appt2 = json.loads(out2["messages"][-1].content)
    assert appt1["id"] == appt2["id"]
    assert appt1["status"] == "confirmed"


async def test_create_funnel_counts_api_success_once_across_replays(booking_env):
    def sample() -> float:
        return REGISTRY.get_sample_value("booking_funnel_total", {"stage": "api_success"}) or 0.0

    before = sample()
    await _run_tool("create_appointment", CREATE_ARGS)
    await _run_tool("create_appointment", CREATE_ARGS)
    assert sample() == before + 1


async def test_create_key_is_session_scoped(booking_env):
    """Same patient/doctor/slot from a *different* session is a different
    semantic operation -- it must reach the API, not be swallowed as a replay."""
    a = await _run_tool("create_appointment", CREATE_ARGS, session_id="sess-1")
    b = await _run_tool("create_appointment", CREATE_ARGS, session_id="sess-2")
    assert mock._call_counts["create"] == 2
    assert a["id"] != b["id"]


async def test_cancel_is_idempotent(booking_env):
    appt = await _run_tool("create_appointment", CREATE_ARGS)
    first = await _run_tool("cancel_appointment", {"appointment_id": appt["id"]})
    second = await _run_tool("cancel_appointment", {"appointment_id": appt["id"]})
    assert mock._call_counts.get("cancel", 0) == 1
    assert first["status"] == second["status"] == "cancelled"


async def test_reschedule_to_new_time_is_a_new_operation(booking_env):
    appt = await _run_tool("create_appointment", CREATE_ARGS)
    args = {"appointment_id": appt["id"], "when": iso_local(TUESDAY, 10)}

    await _run_tool("reschedule_appointment", args)
    await _run_tool("reschedule_appointment", args)  # identical -> replayed
    assert mock._call_counts.get("reschedule", 0) == 1

    moved = await _run_tool(
        "reschedule_appointment",
        {"appointment_id": appt["id"], "when": iso_local(WEDNESDAY, 11)},
    )
    assert mock._call_counts["reschedule"] == 2
    # parsed in IST (clinic fallback), transmitted as UTC
    assert moved["slot_time"] == iso_utc(WEDNESDAY, 11)


async def test_tool_failure_releases_claim_for_retry(booking_env):
    # unknown doctor: the availability pre-check 404s inside the guard's
    # critical section, before POST /appointments is ever attempted. The
    # ToolNode converts the exception into an error ToolMessage (Phase 6)
    # so the turn survives.
    bad_args = {"doctor_id": "doc-999", "when": SLOT, "patient_id": "pat-1"}
    out = await _TOOL_GRAPH.ainvoke(_tool_state("create_appointment", bad_args))
    assert "Tool error" in out["messages"][-1].content

    # identical retry must reach the API again (claim released), not conflict
    out2 = await _TOOL_GRAPH.ainvoke(_tool_state("create_appointment", bad_args))
    assert "Tool error" in out2["messages"][-1].content
    assert mock._call_counts.get("create", 0) == 0


async def test_server_side_header_dedup_without_client_guard(booking_env):
    """Layer 2 alone: two raw HTTP calls with the same Idempotency-Key hit
    the API twice but create one appointment -- the header closes the crash
    window the client-side guard can't."""
    client = booking_env
    key = booking_idem_key("sess-h", "pat-1", SLOT, "doc-1")
    a = await client.create_appointment(
        doctor_id="doc-1", slot_time=SLOT, patient_id="pat-1", idempotency_key=key
    )
    b = await client.create_appointment(
        doctor_id="doc-1", slot_time=SLOT, patient_id="pat-1", idempotency_key=key
    )
    assert mock._call_counts["create"] == 2
    assert a.id == b.id
    assert len(mock._appointments) == 1
