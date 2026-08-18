"""Chatbot conversion Phase 2: the /ws/session/{thread_id} transport.

Protocol dispatch, real token streaming end-to-end through the compiled
graph, session limits with clean close codes, malformed-input tolerance,
reconnect rehydration, and the legacy voice-blob bridge."""

from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from types import SimpleNamespace

import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import build_graph
from app.audio.stt_client import TranscriptionResult
from app.config import settings
from app.session_ws import CLOSE_IDLE_TIMEOUT, CLOSE_SESSION_LIMIT, handle_session

VALID_PCM = base64.b64encode(b"\x00" * 1024).decode()


class ScriptedWebSocket:
    """Feeds a scripted message sequence to handle_session and records
    everything sent back. "HANG" blocks receive() until cancelled."""

    def __init__(self, incoming: list, query_params: dict | None = None):
        self.incoming = deque(incoming)
        self.query_params = query_params or {}
        self.sent: list[dict] = []
        self.binary: list[bytes] = []
        self.closed: int | None = None

    async def accept(self) -> None:
        pass

    async def receive(self) -> dict:
        if not self.incoming:
            return {"type": "websocket.disconnect"}
        item = self.incoming.popleft()
        if item == "HANG":
            await asyncio.sleep(3600)
        return item

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.binary.append(data)

    async def close(self, code: int = 1000) -> None:
        self.closed = code

    def frames(self, kind: str) -> list[dict]:
        return [f for f in self.sent if f.get("type") == kind]


def _text(payload: dict) -> dict:
    return {"type": "websocket.receive", "text": json.dumps(payload)}


def _raw(text: str) -> dict:
    return {"type": "websocket.receive", "text": text}


class StreamingFakeLLM:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks

    async def astream(self, _messages):
        for chunk in self.chunks:
            yield AIMessageChunk(content=chunk)

    async def ainvoke(self, _messages):
        return AIMessage(content="".join(self.chunks))


class RecordingLLM:
    def __init__(self, responses: list[AIMessage]):
        self.responses = deque(responses)
        self.calls: list[list] = []

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        return self.responses.popleft()


@pytest.fixture
def env(monkeypatch):
    import app.session_ws as sws

    redis = FakeAsyncRedis()
    monkeypatch.setattr(sws, "get_redis", lambda: redis)

    e = SimpleNamespace(
        sws=sws,
        redis=redis,
        tts_texts=[],
        graph_result={"final_response_text": "stub reply", "route": "faq", "booking_context": {}},
    )

    class FakeTTSClient:
        def __init__(self, *args, **kwargs):
            pass

        async def synthesize(self, text: str) -> bytes:
            e.tts_texts.append(text)
            return b"audio-out"

    monkeypatch.setattr(sws, "TTSClient", FakeTTSClient)

    class FakeGraph:
        async def ainvoke(self, payload, config=None):
            return e.graph_result

    monkeypatch.setattr(sws, "get_compiled_graph", lambda: FakeGraph())
    # Silence-only VAD: valid audio frames build the pipeline but never
    # trigger a segment (silero-vad is an optional extra, not installed
    # in CI). Voice-pipeline behaviour is covered in test_voice_pipeline.
    monkeypatch.setattr(sws, "load_silero_vad", lambda: (lambda frame: 0.0))
    return e


# ------------------------------------------------------------- streaming


async def test_text_turn_streams_real_tokens(env, monkeypatch):
    """End-to-end: text_input through the real compiled graph with a
    streaming LLM produces ordered token frames and an authoritative
    turn_complete -- with zero audio involvement."""
    llm = StreamingFakeLLM(["Sure, ", "Dr. Rao ", "is free."])
    monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", lambda: llm)
    graph = build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(env.sws, "get_compiled_graph", lambda: graph)

    socket = ScriptedWebSocket([_text({"type": "text_input", "text": "book an appointment", "turn_id": "t-1"})])
    await handle_session(socket, "th-stream")

    tokens = socket.frames("token")
    assert [t["text"] for t in tokens] == ["Sure, ", "Dr. Rao ", "is free."]
    assert all(t["turn_id"] == "t-1" for t in tokens)

    (complete,) = socket.frames("turn_complete")
    assert complete == {"type": "turn_complete", "turn_id": "t-1", "text": "Sure, Dr. Rao is free."}

    states = [f["value"] for f in socket.frames("state")]
    assert states[0] == "IDLE" and "THINKING" in states and states[-1] == "IDLE"
    # THINKING is announced before the first token goes out
    assert socket.sent.index(socket.frames("state")[1]) < socket.sent.index(tokens[0])

    assert socket.binary == []
    assert env.tts_texts == []


async def test_non_streaming_response_still_gets_one_token_frame(env):
    socket = ScriptedWebSocket([_text({"type": "text_input", "text": "hello", "turn_id": "t-2"})])
    await handle_session(socket, "th-stub")

    tokens = socket.frames("token")
    assert [t["text"] for t in tokens] == ["stub reply"]
    (complete,) = socket.frames("turn_complete")
    assert complete["text"] == "stub reply"


async def test_server_generates_turn_id_when_missing(env):
    socket = ScriptedWebSocket([_text({"type": "text_input", "text": "hello"})])
    await handle_session(socket, "th-gen")
    (complete,) = socket.frames("turn_complete")
    assert complete["turn_id"]


# ------------------------------------------------------------- protocol


async def test_malformed_frames_get_errors_without_killing_connection(env):
    socket = ScriptedWebSocket(
        [
            _raw("not json at all"),
            _text({"type": "wombat"}),
            _text({"type": "text_input", "text": ""}),
            _text({"type": "text_input", "text": "still works", "turn_id": "t-3"}),
        ]
    )
    await handle_session(socket, "th-mal")

    codes = [f["code"] for f in socket.frames("error")]
    assert codes == ["bad_message", "unknown_type", "empty_text"]
    # the session survived all three and completed a real turn afterwards
    assert socket.frames("turn_complete")[0]["turn_id"] == "t-3"


async def test_bad_audio_frames_rejected_connection_survives(env):
    socket = ScriptedWebSocket(
        [
            _text({"type": "audio_frame", "seq": 1, "pcm": "!!!not-base64!!!"}),
            _text({"type": "audio_frame", "seq": 2, "pcm": base64.b64encode(b"x" * 9000).decode()}),
            _text({"type": "audio_frame", "seq": 3, "pcm": VALID_PCM}),
            _text({"type": "text_input", "text": "hi", "turn_id": "t-4"}),
        ]
    )
    await handle_session(socket, "th-audio")

    codes = [f["code"] for f in socket.frames("error")]
    assert codes == ["bad_frame", "bad_frame_size"]  # the valid frame passes silently
    assert socket.frames("turn_complete")[0]["turn_id"] == "t-4"


async def test_audio_frame_flood_is_dropped_silently(env, monkeypatch):
    monkeypatch.setattr(settings, "ws_max_audio_frames_per_second", 3)
    frames = [_text({"type": "audio_frame", "seq": i, "pcm": VALID_PCM}) for i in range(10)]
    socket = ScriptedWebSocket([*frames, _text({"type": "text_input", "text": "hi", "turn_id": "t-5"})])
    await handle_session(socket, "th-flood")

    assert socket.frames("error") == []  # drops are logged, never fatal
    assert socket.frames("turn_complete")[0]["turn_id"] == "t-5"


async def test_mode_change_and_playback_acks(env):
    socket = ScriptedWebSocket(
        [
            _text({"type": "mode_change", "mode": "voice"}),
            _text({"type": "mode_change", "mode": "sideways"}),
            _text({"type": "playback_started", "turn_id": "t-9"}),
            _text({"type": "playback_progress", "turn_id": "t-9", "chars_played": 82}),
            _text({"type": "playback_complete", "turn_id": "t-9"}),
            _text({"type": "playback_progress"}),  # missing turn_id
            _text({"type": "barge_in", "turn_id": "t-9"}),
        ]
    )
    await handle_session(socket, "th-mode")
    codes = [f["code"] for f in socket.frames("error")]
    assert codes == ["bad_mode", "missing_turn_id"]


async def test_playback_complete_is_forwarded_to_the_pipeline(env, monkeypatch):
    """The wiring the barge-in fix hangs on: recording `completed_at` in
    the session is not enough, the pipeline has to be told too. Without
    this call its `speaking` flag never clears and every later utterance
    is misread as a barge-in."""
    acked: list[str] = []

    class StubPipeline:
        async def feed_frame(self, pcm: bytes) -> None:
            pass

        def on_playback_complete(self, turn_id: str) -> None:
            acked.append(turn_id)

    monkeypatch.setattr(env.sws, "_build_pipeline", lambda *a, **k: StubPipeline())

    socket = ScriptedWebSocket(
        [
            _text({"type": "audio_frame", "seq": 1, "pcm": VALID_PCM}),  # builds it
            _text({"type": "playback_started", "turn_id": "t-7"}),
            _text({"type": "playback_progress", "turn_id": "t-7", "chars_played": 5}),
            _text({"type": "playback_complete", "turn_id": "t-7"}),
        ]
    )
    await handle_session(socket, "th-ack")

    assert acked == ["t-7"], "only completion acks clear the speaking flag"


# ------------------------------------------------------------- limits


async def test_idle_timeout_closes_cleanly(env, monkeypatch):
    monkeypatch.setattr(settings, "ws_idle_timeout_seconds", 0.05)
    socket = ScriptedWebSocket(["HANG"])
    await handle_session(socket, "th-idle")

    assert socket.closed == CLOSE_IDLE_TIMEOUT
    assert socket.frames("turn_complete") == [{"type": "turn_complete", "turn_id": None}]


async def test_max_session_duration_closes_cleanly(env, monkeypatch):
    monkeypatch.setattr(settings, "ws_idle_timeout_seconds", 10.0)
    monkeypatch.setattr(settings, "ws_max_session_seconds", 0.05)
    socket = ScriptedWebSocket(["HANG"])
    await handle_session(socket, "th-cap")
    assert socket.closed == CLOSE_SESSION_LIMIT


# ------------------------------------------------------------- reconnect


async def test_reconnect_rehydrates_history_from_checkpointer(env, monkeypatch):
    llm = RecordingLLM(
        [AIMessage(content="Which doctor?"), AIMessage(content="Booked-ish.")]
    )
    monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", lambda: llm)
    graph = build_graph().compile(checkpointer=MemorySaver())
    monkeypatch.setattr(env.sws, "get_compiled_graph", lambda: graph)

    first = ScriptedWebSocket([_text({"type": "text_input", "text": "book an appointment", "turn_id": "a"})])
    await handle_session(first, "th-reconnect")

    second = ScriptedWebSocket([_text({"type": "text_input", "text": "doctor rao please", "turn_id": "b"})])
    await handle_session(second, "th-reconnect")

    # the second session's LLM call sees the full first-session exchange.
    # Drop every leading SystemMessage rather than a fixed count -- the
    # prefix is the cached prompt plus per-turn context (today's date, and
    # patient identity when the session has one), and how many of those
    # there are is not what this test is about.
    sent = llm.calls[1]
    history = [m.content for m in sent if not isinstance(m, SystemMessage)]
    assert history == ["book an appointment", "Which doctor?", "doctor rao please"]


# ------------------------------------------------------------- voice bridge


async def test_voice_blob_bridge(env, monkeypatch):
    async def fake_transcribe(_audio, content_type="audio/webm"):
        return TranscriptionResult(text="book me in", confidence=0.88, quality="ok")

    monkeypatch.setattr(env.sws._stt_client, "transcribe", fake_transcribe)
    env.graph_result = {
        "final_response_text": "**Sure** thing",
        "route": "booking",
        "booking_context": {},
    }

    socket = ScriptedWebSocket([{"type": "websocket.receive", "bytes": b"opus-blob"}])
    await handle_session(socket, "th-voice")

    (tf,) = socket.frames("transcript_final")
    assert tf["text"] == "book me in"
    assert tf["confidence"] == 0.88

    states = [f["value"] for f in socket.frames("state")]
    assert "LISTENING" in states and "SPEAKING" in states

    assert socket.binary == [b"audio-out"]
    assert env.tts_texts == ["Sure thing"]  # sanitized before synthesis
    (complete,) = socket.frames("turn_complete")
    assert complete["text"] == "**Sure** thing"  # chat history keeps the raw text
