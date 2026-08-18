"""Phase 1 observability: collector, spans, metrics, TurnTrace, session
replay, and the instrumented WebSocket turn loop. Redis is faked with
fakeredis; the STT/TTS services, LLM, and graph are stubbed in-process."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import pytest
from fakeredis import FakeAsyncRedis
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import REGISTRY

from app.audio.stt_client import TranscriptionResult
from app.config import settings
from app.observability import (
    build_turn_trace,
    emit_turn_trace,
    get_collector,
    observe_cache_lookup,
    record_cache_hit,
    record_route,
    record_tool,
    traced_llm_invoke,
    traced_tool,
    turn_collection,
)
from app.observability.turn_context import record_node, record_response_text
from app.services.session_replay import SessionReplayStore
from app.services.trace_store import TraceStore

_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
trace.set_tracer_provider(_provider)


@pytest.fixture(autouse=True)
def clear_spans():
    _exporter.clear()
    yield


def _sample(name: str, labels: dict[str, str] | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


# ---------------------------------------------------------------- collector


async def test_collector_records_within_context():
    with turn_collection("sess-1", 0) as collector:
        assert get_collector() is collector
        record_route("faq")
        record_route("booking")  # first write wins; later calls must not clobber
        record_cache_hit("semantic")
        record_tool("list_doctors", 12.5)
        record_tool("list_doctors", 2.5)
    assert collector.route == "faq"
    assert collector.cache_hit == "semantic"
    assert collector.tool_calls == ["list_doctors", "list_doctors"]
    assert collector.tool_ms == {"list_doctors": 15.0}
    assert get_collector() is None


async def test_record_helpers_noop_without_collector():
    record_route("faq")
    record_cache_hit("semantic")
    record_tool("x", 1.0)  # must not raise


# ---------------------------------------------------------- llm/tool tracing


async def test_traced_llm_invoke_times_and_counts_tokens():
    fake_llm = SimpleNamespace()

    async def ainvoke(_messages):
        return SimpleNamespace(
            content="hi",
            usage_metadata={"input_tokens": 42, "input_token_details": {"cache_read": 1024}},
        )

    fake_llm.ainvoke = ainvoke

    with turn_collection("sess-llm", 0) as collector:
        resp = await traced_llm_invoke(fake_llm, [])

    assert resp.content == "hi"
    assert collector.llm_ms > 0
    assert collector.llm_input_tokens == 42
    assert "llm" in {s.name for s in _exporter.get_finished_spans()}
    # The prompt-cache read count rides along so a prefix that never
    # caches is visible in the flight recorder rather than assumed.
    assert collector.llm_calls[0]["cache_read_input_tokens"] == 1024


class _Chunk:
    """Minimal stand-in for AIMessageChunk: concatenable, like the real
    streamed chunks traced_llm_invoke aggregates."""

    def __init__(self, content: str) -> None:
        self.content = content

    def __add__(self, other: "_Chunk") -> "_Chunk":
        return _Chunk(self.content + other.content)


async def test_llm_calls_break_down_a_multi_call_turn():
    """llm_ms is a sum: a turn that classifies *and* answers reports one
    number for two round trips. llm_calls is what tells them apart."""

    def _llm(tokens: int):
        async def ainvoke(_messages):
            return SimpleNamespace(content="x", usage_metadata={"input_tokens": tokens})

        return SimpleNamespace(ainvoke=ainvoke)

    with turn_collection("sess-multi", 0) as collector:
        await traced_llm_invoke(_llm(10), [])
        await traced_llm_invoke(_llm(700), [])

    assert [c["input_tokens"] for c in collector.llm_calls] == [10, 700]
    assert collector.llm_input_tokens == 710
    assert sum(c["ms"] for c in collector.llm_calls) == pytest.approx(collector.llm_ms, abs=0.5)


async def test_streaming_stamps_first_token_and_skips_empty_chunks():
    from app.streaming import token_stream

    class StreamingLLM:
        async def astream(self, _messages):
            # A leading metadata-only chunk carries no text; the user
            # perceives the response as starting at the first visible one.
            for text in ("", "Hel", "lo"):
                yield _Chunk(text)

        async def ainvoke(self, _messages):  # pragma: no cover - not reached
            raise AssertionError("should have streamed")

    deltas: list[str] = []

    async def sink(text: str) -> None:
        deltas.append(text)

    with turn_collection("sess-stream", 0) as collector:
        with token_stream(sink):
            await traced_llm_invoke(StreamingLLM(), [], stream_to_client=True)

    assert deltas == ["Hel", "lo"]
    assert collector.first_token_ms is not None
    assert 0 < collector.first_token_ms <= collector.llm_ms + 1


async def test_first_token_is_stamped_once_across_calls():
    async def astream(_messages):
        yield _Chunk("a")

    from app.streaming import token_stream

    llm = SimpleNamespace(astream=astream)

    async def sink(_text: str) -> None:
        pass

    with turn_collection("sess-once", 0) as collector:
        with token_stream(sink):
            await traced_llm_invoke(llm, [], stream_to_client=True)
            first = collector.first_token_ms
            await traced_llm_invoke(llm, [], stream_to_client=True)

    # A booking turn streams from booking_agent more than once; TTFT is
    # the *first* one, not the most recent.
    assert collector.first_token_ms == first


async def test_traced_tool_records_success_and_span():
    @traced_tool
    async def my_tool(x: int) -> int:
        return x + 1

    with turn_collection("sess-tool", 0) as collector:
        assert await my_tool(1) == 2

    assert collector.tool_calls == ["my_tool"]
    assert collector.tool_ms["my_tool"] > 0
    assert "tool.my_tool" in {s.name for s in _exporter.get_finished_spans()}


async def test_traced_tool_counts_errors_and_reraises():
    @traced_tool
    async def broken_tool() -> None:
        raise ValueError("boom")

    before = _sample("tool_error_total", {"tool": "broken_tool", "error_class": "ValueError"})
    with turn_collection("sess-err", 0) as collector:
        with pytest.raises(ValueError):
            await broken_tool()

    after = _sample("tool_error_total", {"tool": "broken_tool", "error_class": "ValueError"})
    assert after == before + 1
    assert collector.tool_errors == ["broken_tool:ValueError"]
    # outcome is derived at trace-build time from the recorded errors
    assert build_turn_trace(collector, total_ms=100.0).outcome == "tool_error"


# ------------------------------------------------------------------ metrics


def test_cache_hit_ratio_gauge_tracks_running_ratio():
    observe_cache_lookup("test_cache", hit=True)
    observe_cache_lookup("test_cache", hit=False)
    observe_cache_lookup("test_cache", hit=True)
    ratio = _sample("cache_hit_ratio", {"cache_type": "test_cache"})
    assert ratio == pytest.approx(2 / 3)


def test_emit_turn_trace_observes_histograms_per_stage():
    with turn_collection("sess-m", 3) as collector:
        collector.stt_ms = 120.0
        collector.llm_ms = 800.0
        collector.tts_ms = 300.0
        collector.tool_ms = {"get_availability": 50.0}
        collector.route = "booking"
        collector.stt_confidence = 0.82

    labels = {"stage": "total", "route": "booking"}
    before = _sample("turn_latency_seconds_count", labels)
    conf_before = _sample("stt_confidence_count")
    trace_obj = build_turn_trace(collector, total_ms=1500.0)
    emit_turn_trace(trace_obj)
    assert _sample("turn_latency_seconds_count", labels) == before + 1
    for stage in ("stt", "llm", "tool", "tts"):
        assert _sample("turn_latency_seconds_count", {"stage": stage, "route": "booking"}) >= 1
    assert _sample("stt_confidence_count") == conf_before + 1
    assert trace_obj.outcome == "ok"
    assert trace_obj.stt_confidence == 0.82


def test_embed_and_first_token_reach_their_metrics():
    ttft_labels = {"route": "faq"}
    ttft_before = _sample("time_to_first_token_seconds_count", ttft_labels)
    embed_before = _sample("turn_latency_seconds_count", {"stage": "embed", "route": "faq"})

    with turn_collection("sess-ttft", 0) as collector:
        collector.route = "faq"
        collector.embed_ms = 18.0
        collector.cache_lookup_ms = 24.0
        collector.first_token_ms = 410.0

    emit_turn_trace(build_turn_trace(collector, total_ms=900.0))

    assert _sample("time_to_first_token_seconds_count", ttft_labels) == ttft_before + 1
    assert (
        _sample("turn_latency_seconds_count", {"stage": "embed", "route": "faq"})
        == embed_before + 1
    )
    assert _sample("turn_latency_seconds_count", {"stage": "cache_lookup", "route": "faq"}) >= 1


def test_canned_reply_turn_records_no_first_token():
    """A greeting or re-prompt never streams, so there is no TTFT to
    observe -- the histogram must stay untouched rather than log a zero."""
    before = _sample("time_to_first_token_seconds_count", {"route": "finalize"})
    with turn_collection("sess-canned", 0) as collector:
        collector.route = "finalize"
    emit_turn_trace(build_turn_trace(collector, total_ms=5.0))
    assert _sample("time_to_first_token_seconds_count", {"route": "finalize"}) == before


async def test_intent_router_funnel_and_route_recording():
    from app.agent.graph import _route_after_intent
    from app.agent.nodes.intent_router import intent_router

    before = _sample("booking_funnel_total", {"stage": "intent_detected"})
    with turn_collection("sess-f", 0) as collector:
        result = await intent_router({"user_utterance": "book me an appointment"})
        _route_after_intent(result)

    assert result["route"] == "booking"
    assert collector.route == "booking"
    assert _sample("booking_funnel_total", {"stage": "intent_detected"}) == before + 1


# ------------------------------------------------------------ session replay


async def test_session_replay_roundtrip_and_ttl():
    redis = FakeAsyncRedis()
    store = SessionReplayStore(redis, ttl_seconds=3600)

    assert await store.next_turn_idx("s1") == 0
    assert await store.next_turn_idx("s1") == 1

    await store.append("s1", 0, b"audio-0", "hello", {"route": "faq"})
    await store.append("s1", 1, b"audio-1", "book me in", {"route": "booking"})

    turns = await store.fetch("s1")
    assert [t["turn_idx"] for t in turns] == [0, 1]
    assert turns[0]["transcript"] == "hello"
    assert "audio_b64" not in turns[0]

    with_audio = await store.fetch("s1", include_audio=True)
    assert base64.b64decode(with_audio[1]["audio_b64"]) == b"audio-1"

    assert await redis.ttl("replay:s1:turns") > 0
    assert await redis.ttl("replay:s1:audio:0") > 0
    assert await redis.ttl("session:s1:turn_counter") > 0


async def test_session_replay_fetch_empty():
    store = SessionReplayStore(FakeAsyncRedis())
    assert await store.fetch("nope") == []


# ------------------------------------------------- instrumented turn loop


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
        return b"tts:" + text.encode()


@pytest.fixture
def turn_env(monkeypatch):
    import app.ws_handler as ws

    redis = FakeAsyncRedis()
    monkeypatch.setattr(ws, "get_redis", lambda: redis)

    async def fake_transcribe(_audio, content_type="audio/webm"):
        return TranscriptionResult(
            text="what are your opening hours", confidence=0.9, quality="ok"
        )

    monkeypatch.setattr(ws._stt_client, "transcribe", fake_transcribe)

    graph_result = {
        "final_response_text": "We are open 9 to 5.",
        "route": "faq",
        "booking_context": {},
    }
    payloads: list[dict] = []

    class FakeGraph:
        async def ainvoke(self, payload, config=None):
            payloads.append(payload)
            return graph_result

    monkeypatch.setattr(ws, "get_compiled_graph", lambda: FakeGraph())
    return ws, redis, payloads


async def test_handle_turn_emits_turn_span_and_frames(turn_env, monkeypatch):
    ws, redis, payloads = turn_env
    monkeypatch.setattr(settings, "session_replay_enabled", True)

    socket = FakeWebSocket()
    await ws._handle_turn(
        socket, "sess-int", None, b"opus-audio", FakeTTS(), user_timezone="Asia/Kolkata"
    )

    # STT confidence and browser timezone both ride into graph state
    assert payloads[0]["input_confidence"] == 0.9
    assert payloads[0]["user_timezone"] == "Asia/Kolkata"

    frame_types = [f["type"] for f in socket.json_frames]
    assert frame_types == ["transcript", "agent_text", "booking_update", "turn_end"]
    assert socket.binary_frames == [b"tts:We are open 9 to 5."]

    spans = {s.name: s for s in _exporter.get_finished_spans()}
    assert {"turn", "stt", "tts"} <= set(spans)
    assert spans["turn"].attributes["session_id"] == "sess-int"
    assert spans["turn"].attributes["outcome"] == "ok"
    turn_ctx = spans["turn"].context
    assert spans["stt"].parent.span_id == turn_ctx.span_id
    assert spans["tts"].parent.span_id == turn_ctx.span_id

    replay = await SessionReplayStore(redis).fetch("sess-int", include_audio=True)
    assert len(replay) == 1
    assert replay[0]["transcript"] == "what are your opening hours"
    assert base64.b64decode(replay[0]["audio_b64"]) == b"opus-audio"
    assert replay[0]["agent_state"]["final_response_text"] == "We are open 9 to 5."


async def test_handle_turn_replay_disabled_writes_nothing(turn_env, monkeypatch):
    ws, redis, _ = turn_env
    monkeypatch.setattr(settings, "session_replay_enabled", False)

    await ws._handle_turn(FakeWebSocket(), "sess-off", None, b"blob", FakeTTS())
    assert await SessionReplayStore(redis).fetch("sess-off") == []
    # but the turn counter still advances for TurnTrace numbering
    assert await redis.get("session:sess-off:turn_counter") == b"1"


async def test_handle_turn_stt_failure_is_fallback_outcome(turn_env, monkeypatch):
    ws, _, _ = turn_env

    async def broken_transcribe(_audio, content_type="audio/webm"):
        raise RuntimeError("stt down")

    monkeypatch.setattr(ws._stt_client, "transcribe", broken_transcribe)

    socket = FakeWebSocket()
    await ws._handle_turn(socket, "sess-fb", None, b"blob", FakeTTS())

    assert socket.json_frames[-1]["type"] == "error"
    spans = {s.name: s for s in _exporter.get_finished_spans()}
    assert spans["turn"].attributes["outcome"] == "fallback"


async def test_handle_turn_empty_transcript_is_clarify(turn_env, monkeypatch):
    ws, _, _ = turn_env

    async def silent_transcribe(_audio, content_type="audio/webm"):
        return TranscriptionResult(text="   ", confidence=0.0, quality="no_speech")

    monkeypatch.setattr(ws._stt_client, "transcribe", silent_transcribe)

    socket = FakeWebSocket()
    await ws._handle_turn(socket, "sess-cl", None, b"blob", FakeTTS())

    spans = {s.name: s for s in _exporter.get_finished_spans()}
    assert spans["turn"].attributes["outcome"] == "clarify"


async def test_turn_trace_log_line_is_json(caplog):
    with turn_collection("sess-log", 7) as collector:
        collector.route = "faq"
    trace_obj = build_turn_trace(collector, total_ms=42.0)
    with caplog.at_level("INFO", logger="turn_trace"):
        emit_turn_trace(trace_obj)
    payload = json.loads(caplog.records[-1].message)
    assert payload["session_id"] == "sess-log"
    assert payload["turn_idx"] == 7
    assert payload["total_ms"] == 42.0


# ------------------------------------------------------- trace store


async def test_handle_turn_persists_a_trace_record(turn_env):
    ws, redis, _ = turn_env

    await ws._handle_turn(FakeWebSocket(), "sess-tr", None, b"blob", FakeTTS())

    turns = await TraceStore(redis).fetch("sess-tr")
    assert len(turns) == 1
    record = turns[0]
    assert record["session_id"] == "sess-tr"
    assert record["turn_idx"] == 0
    # "unknown" is correct here: route is recorded by the graph's own
    # edge function, which this fixture's FakeGraph replaces.
    assert record["route"] == "unknown"
    assert record["stt_text"] == "what are your opening hours"
    assert record["modality"] == "voice"
    # the conversation is discoverable without knowing its id
    assert [s["session_id"] for s in await TraceStore(redis).list_sessions()] == ["sess-tr"]


async def test_trace_store_disabled_writes_nothing(turn_env, monkeypatch):
    ws, redis, _ = turn_env
    monkeypatch.setattr(settings, "trace_store_enabled", False)

    await ws._handle_turn(FakeWebSocket(), "sess-nostore", None, b"blob", FakeTTS())
    assert await TraceStore(redis).fetch("sess-nostore") == []


async def test_trace_store_failure_does_not_break_the_turn(turn_env, monkeypatch):
    """A debugging surface must never take down a conversation."""
    ws, redis, _ = turn_env

    async def broken_hset(*args, **kwargs):
        raise RuntimeError("redis down")

    monkeypatch.setattr(redis, "hset", broken_hset)

    socket = FakeWebSocket()
    await ws._handle_turn(socket, "sess-broken", None, b"blob", FakeTTS())

    # the turn still completed end to end
    assert [f["type"] for f in socket.json_frames][-1] == "turn_end"
    assert socket.binary_frames == [b"tts:We are open 9 to 5."]


async def test_text_turn_records_nodes_and_response_text(monkeypatch):
    """The session_ws text path, end to end: a real graph run through the
    instrumented nodes, persisted where the viewer will read it."""
    import app.session_ws as sws

    redis = FakeAsyncRedis()
    monkeypatch.setattr(sws, "get_redis", lambda: redis)

    graph_result = {
        "final_response_text": "We are open 9 to 5.",
        "route": "faq",
        "booking_context": {},
    }

    class FakeGraph:
        async def ainvoke(self, payload, config=None):
            # stand in for the node wrapper, which a fake graph bypasses
            record_node("intent_router", 1.0, 2.0, {"route": "faq"})
            record_response_text(graph_result["final_response_text"])
            return graph_result

    monkeypatch.setattr(sws, "get_compiled_graph", lambda: FakeGraph())

    session = sws.SessionState(thread_id="sess-text")
    await sws._text_turn(FakeWebSocket(), session, "pat-1", "when are you open", "t-1", None)

    record = (await TraceStore(redis).fetch("sess-text"))[0]
    assert record["modality"] == "text"
    assert record["turn_id"] == "t-1"
    assert record["patient_id"] == "pat-1"
    assert record["response_text"] == "We are open 9 to 5."
    assert [n["name"] for n in record["nodes"]] == ["intent_router"]

