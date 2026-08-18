"""The read-only trace viewer app (port 8004 in deployment).

Driven over ASGITransport with a fakeredis-backed store, so no network
and no running server -- the same approach test_booking_tools.py uses for
the mock booking API.
"""

from __future__ import annotations

import time

import httpx
import pytest
from fakeredis import FakeAsyncRedis

import app.trace_viewer.main as viewer
from app.services.audit_log import AuditLog
from app.services.trace_store import TraceStore


@pytest.fixture
def redis(monkeypatch):
    fake = FakeAsyncRedis()
    monkeypatch.setattr(viewer, "get_redis", lambda: fake)
    return fake


@pytest.fixture
def client():
    transport = httpx.ASGITransport(app=viewer.app)
    return httpx.AsyncClient(transport=transport, base_url="http://viewer")


async def _seed(redis, session_id="sess-1", turns=2):
    store = TraceStore(redis, ttl_seconds=3600)
    for idx in range(turns):
        await store.append(
            {
                "session_id": session_id,
                "turn_idx": idx,
                "turn_id": f"turn-{idx}",
                "route": "faq",
                "outcome": "ok",
                "modality": "text",
                "stt_text": f"question {idx}",
                "response_text": f"answer {idx}",
                "total_ms": 120.0,
                "nodes": [{"name": "intent_router", "at_ms": 1.0, "ms": 2.0, "delta": {}}],
                "ts": time.time() + idx,
            }
        )


async def test_healthz(client):
    async with client as c:
        assert (await c.get("/healthz")).json() == {"status": "ok"}


async def test_config_carries_the_poll_interval(client):
    async with client as c:
        body = (await c.get("/api/config")).json()
    assert body["poll_seconds"] > 0
    assert "trace_store_enabled" in body


async def test_conversations_list(redis, client):
    await _seed(redis)
    async with client as c:
        body = (await c.get("/api/conversations")).json()

    assert body["count"] == 1
    summary = body["conversations"][0]
    assert summary["session_id"] == "sess-1"
    assert summary["turn_count"] == 2
    assert summary["preview"] == "question 0"


async def test_conversations_list_is_empty_without_data(redis, client):
    async with client as c:
        body = (await c.get("/api/conversations")).json()
    assert body == {"count": 0, "conversations": []}


async def test_conversation_detail(redis, client):
    await _seed(redis)
    async with client as c:
        body = (await c.get("/api/conversations/sess-1")).json()

    assert body["session_id"] == "sess-1"
    assert [t["turn_idx"] for t in body["turns"]] == [0, 1]
    assert body["turns"][0]["nodes"][0]["name"] == "intent_router"
    assert body["summary"]["turn_count"] == 2


async def test_unknown_conversation_is_404(redis, client):
    async with client as c:
        assert (await c.get("/api/conversations/nope")).status_code == 404


async def test_audit_is_filtered_to_the_thread(redis, client):
    log = AuditLog(redis)
    await log.append({"thread_id": "sess-1", "turn_id": "turn-0", "proposal": {"kind": "create"}})
    await log.append({"thread_id": "other", "turn_id": "x"})

    async with client as c:
        body = (await c.get("/api/conversations/sess-1/audit")).json()

    assert body["count"] == 1
    assert body["audit"][0]["turn_id"] == "turn-0"


async def test_index_serves_html(client):
    async with client as c:
        response = await c.get("/")
    assert response.status_code == 200
    assert "no-store" in response.headers.get("cache-control", "")
    assert "Conversation Traces" in response.text


def test_every_route_is_read_only():
    """The structural half of "this process issues no Redis writes".

    A POST/DELETE appearing here means someone gave an operator surface
    the ability to mutate conversation data -- catch it at the route
    table rather than in review.
    """
    for route in viewer.app.routes:
        methods = getattr(route, "methods", None)
        if methods is None:
            continue
        assert methods <= {"GET", "HEAD"}, f"{route.path} exposes {methods}"
