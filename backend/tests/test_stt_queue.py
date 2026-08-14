"""Phase 8: the Redis STT work-queue transport and gateway load shedding.

The queue protocol contract is exercised from the client side with a
simulated worker implementing exactly what stt-service/main.py does:
BLPOP job id -> GET audio blob -> RPUSH result JSON."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from fakeredis import FakeAsyncRedis
from prometheus_client import REGISTRY

import app.audio.stt_client as stt_module
from app.audio.stt_client import STTClient, TranscriptionResult
from app.config import settings


@pytest.fixture
def queue_redis(monkeypatch):
    redis = FakeAsyncRedis()
    monkeypatch.setattr(stt_module, "get_redis", lambda: redis)
    monkeypatch.setattr(settings, "stt_transport", "queue")
    return redis


async def _fake_worker(redis, result: dict) -> None:
    """One iteration of the stt-service worker loop."""
    item = await redis.blpop(settings.stt_queue_name, timeout=5)
    job_id = item[1].decode()
    audio = await redis.get(f"stt:job:{job_id}:audio")
    assert audio == b"opus-blob"  # the blob rides in a key, not the list
    assert await redis.get(f"stt:job:{job_id}:meta") is not None  # decode options
    await redis.rpush(f"stt:result:{job_id}", json.dumps(result))
    await redis.delete(f"stt:job:{job_id}:audio")


async def test_queue_roundtrip(queue_redis):
    worker = asyncio.create_task(
        _fake_worker(queue_redis, {"text": "hello there", "confidence": 0.83, "quality": "ok"})
    )
    result = await STTClient().transcribe(b"opus-blob")
    await worker

    assert result == TranscriptionResult(text="hello there", confidence=0.83, quality="ok")
    assert await queue_redis.llen(settings.stt_queue_name) == 0  # nothing left behind


async def test_queue_result_from_old_worker_still_parses(queue_redis):
    worker = asyncio.create_task(_fake_worker(queue_redis, {"text": "just text"}))
    result = await STTClient().transcribe(b"opus-blob")
    await worker
    assert result.confidence is None  # rolling-deploy tolerance
    assert result.quality == "ok"


async def test_queue_timeout_raises(queue_redis, monkeypatch):
    monkeypatch.setattr(settings, "stt_queue_timeout_seconds", 1)
    with pytest.raises(TimeoutError):
        await STTClient().transcribe(b"opus-blob")


async def test_http_transport_untouched_by_default(monkeypatch):
    monkeypatch.setattr(settings, "stt_transport", "http")

    called = {}

    async def fake_http(self, audio_bytes, content_type, prompt, segmented, suffix):
        called["yes"] = True
        return TranscriptionResult(text="via http", confidence=0.9, quality="ok")

    monkeypatch.setattr(STTClient, "_transcribe_via_http", fake_http)
    result = await STTClient().transcribe(b"blob")
    assert called and result.text == "via http"


# ------------------------------------------------------------ load shedding


class FakeWebSocket:
    def __init__(self) -> None:
        self.json_frames: list[dict] = []
        self.binary_frames: list[bytes] = []

    async def send_json(self, data: dict) -> None:
        self.json_frames.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.binary_frames.append(data)


class FakeTTS:
    async def synthesize(self, text: str) -> bytes:
        return f"tts:{text}".encode()


@pytest.fixture
def shed_env(monkeypatch):
    import app.ws_handler as ws

    redis = FakeAsyncRedis()
    monkeypatch.setattr(ws, "get_redis", lambda: redis)
    monkeypatch.setattr(settings, "stt_transport", "queue")

    async def fake_transcribe(_audio, content_type="audio/webm"):
        return TranscriptionResult(text="spoken", confidence=0.9, quality="ok")

    monkeypatch.setattr(ws._stt_client, "transcribe", fake_transcribe)

    class FakeGraph:
        async def ainvoke(self, payload, config=None):
            return {"final_response_text": "reply", "route": "faq", "booking_context": {}}

    monkeypatch.setattr(ws, "get_compiled_graph", lambda: FakeGraph())
    return SimpleNamespace(ws=ws, redis=redis)


async def test_backlog_plays_acknowledgment_first(shed_env):
    for i in range(settings.stt_queue_depth_ceiling + 1):
        await shed_env.redis.rpush(settings.stt_queue_name, f"job-{i}")

    before = REGISTRY.get_sample_value("load_shed_total") or 0.0
    socket = FakeWebSocket()
    await shed_env.ws._handle_turn(socket, "s-shed", None, b"audio", FakeTTS())

    # ack clip goes out before the actual reply audio
    assert socket.binary_frames[0] == f"tts:{shed_env.ws.ONE_MOMENT_TEXT}".encode()
    assert socket.binary_frames[1] == b"tts:reply"
    assert (REGISTRY.get_sample_value("load_shed_total") or 0.0) == before + 1
    depth = REGISTRY.get_sample_value("stt_queue_depth")
    assert depth == settings.stt_queue_depth_ceiling + 1


async def test_no_ack_below_ceiling(shed_env):
    await shed_env.redis.rpush(settings.stt_queue_name, "job-0")
    socket = FakeWebSocket()
    await shed_env.ws._handle_turn(socket, "s-ok", None, b"audio", FakeTTS())
    assert socket.binary_frames == [b"tts:reply"]


async def test_typed_input_never_sheds(shed_env):
    for i in range(settings.stt_queue_depth_ceiling + 5):
        await shed_env.redis.rpush(settings.stt_queue_name, f"job-{i}")
    socket = FakeWebSocket()
    await shed_env.ws._handle_turn(
        socket, "s-typed", None, None, FakeTTS(), text_input="typed words"
    )
    # text turns are text-first: no ack clip AND no reply audio at all
    assert socket.binary_frames == []
    assert any(f.get("type") == "agent_text" for f in socket.json_frames)
