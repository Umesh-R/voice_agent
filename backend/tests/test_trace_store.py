"""TraceStore: per-turn conversation records + the session index.

Everything here runs against fakeredis, which (like the real client) is
built with decode_responses=False -- so these also cover the bytes
handling that the store has to do on every read.
"""

from __future__ import annotations

import time

import pytest
from fakeredis import FakeAsyncRedis

from app.config import settings
from app.services.trace_store import TraceStore


def _record(session_id="s1", turn_idx=0, **kwargs):
    record = {
        "session_id": session_id,
        "turn_idx": turn_idx,
        "route": "faq",
        "outcome": "ok",
        "modality": "text",
        "stt_text": f"question {turn_idx}",
        "total_ms": 100.0 + turn_idx,
        "ts": time.time() + turn_idx,
    }
    record.update(kwargs)
    return record


async def test_append_and_fetch_round_trip():
    store = TraceStore(FakeAsyncRedis(), ttl_seconds=3600)
    await store.append(_record(turn_idx=0))
    await store.append(_record(turn_idx=1, route="booking"))

    turns = await store.fetch("s1")
    assert [t["turn_idx"] for t in turns] == [0, 1]
    assert turns[1]["route"] == "booking"
    assert turns[0]["stt_text"] == "question 0"


async def test_fetch_orders_numerically_not_lexically():
    """Hash fields are strings, so "10" sorts before "9" lexically."""
    store = TraceStore(FakeAsyncRedis(), ttl_seconds=3600)
    for idx in (0, 9, 10, 11):
        await store.append(_record(turn_idx=idx))
    assert [t["turn_idx"] for t in await store.fetch("s1")] == [0, 9, 10, 11]


async def test_fetch_unknown_session_is_empty():
    assert await TraceStore(FakeAsyncRedis()).fetch("nope") == []


async def test_ttl_is_set_and_slid_forward():
    redis = FakeAsyncRedis()
    store = TraceStore(redis, ttl_seconds=3600)
    await store.append(_record(turn_idx=0))
    assert 0 < await redis.ttl("trace:s1:turns") <= 3600


async def test_list_sessions_is_newest_first():
    store = TraceStore(FakeAsyncRedis(), ttl_seconds=3600)
    now = time.time()
    await store.append(_record(session_id="old", ts=now - 100))
    await store.append(_record(session_id="new", ts=now))

    sessions = await store.list_sessions()
    assert [s["session_id"] for s in sessions] == ["new", "old"]


async def test_list_sessions_never_scans(monkeypatch):
    """The ZSET index exists precisely so listing needs no key scan."""
    redis = FakeAsyncRedis()
    store = TraceStore(redis, ttl_seconds=3600)
    await store.append(_record())

    async def forbidden(*args, **kwargs):
        raise AssertionError("list_sessions must not scan the keyspace")

    monkeypatch.setattr(redis, "scan", forbidden)
    monkeypatch.setattr(redis, "keys", forbidden)
    assert await store.list_sessions()


async def test_summary_accumulates_routes_outcomes_and_preview():
    store = TraceStore(FakeAsyncRedis(), ttl_seconds=3600)
    await store.append(_record(turn_idx=0, stt_text="first thing said"))
    await store.append(_record(turn_idx=1, route="booking", outcome="tool_error"))

    summary = await store.summary("s1")
    assert summary["turn_count"] == 2
    assert summary["routes"] == {"faq": 1, "booking": 1}
    assert summary["outcomes"] == {"ok": 1, "tool_error": 1}
    assert summary["error_turns"] == 1
    assert summary["preview"] == "first thing said"
    assert summary["modalities"] == ["text"]


async def test_turn_cap_evicts_the_oldest_turns(monkeypatch):
    monkeypatch.setattr(settings, "trace_max_turns_per_session", 3)
    store = TraceStore(FakeAsyncRedis(), ttl_seconds=3600)
    for idx in range(5):
        await store.append(_record(turn_idx=idx))

    assert [t["turn_idx"] for t in await store.fetch("s1")] == [2, 3, 4]


async def test_session_cap_evicts_the_oldest_conversation(monkeypatch):
    monkeypatch.setattr(settings, "trace_max_sessions", 2)
    redis = FakeAsyncRedis()
    store = TraceStore(redis, ttl_seconds=3600)
    now = time.time()
    for i, sid in enumerate(["a", "b", "c"]):
        await store.append(_record(session_id=sid, ts=now + i))

    assert [s["session_id"] for s in await store.list_sessions()] == ["c", "b"]
    assert await store.fetch("a") == []
    assert await store.summary("a") is None


async def test_amend_merges_into_an_existing_turn():
    store = TraceStore(FakeAsyncRedis(), ttl_seconds=3600)
    await store.append(_record(turn_idx=0))
    await store.amend("s1", 0, {"barge_in": True, "chars_heard": 12})

    turn = (await store.fetch("s1"))[0]
    assert turn["barge_in"] is True
    assert turn["chars_heard"] == 12
    assert turn["route"] == "faq"  # untouched


async def test_amend_missing_turn_is_a_silent_no_op():
    store = TraceStore(FakeAsyncRedis(), ttl_seconds=3600)
    await store.amend("never-stored", 7, {"barge_in": True})  # must not raise
    assert await store.fetch("never-stored") == []


@pytest.mark.parametrize("bad", [b"not json", b"{"])
async def test_corrupt_record_is_skipped_not_fatal(bad):
    redis = FakeAsyncRedis()
    store = TraceStore(redis, ttl_seconds=3600)
    await store.append(_record(turn_idx=0))
    await redis.hset("trace:s1:turns", "1", bad)
    assert [t["turn_idx"] for t in await store.fetch("s1")] == [0]
