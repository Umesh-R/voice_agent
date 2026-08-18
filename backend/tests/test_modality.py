"""Chatbot conversion Phase 1+3: the modality-agnostic core.

Covers: text-mode graph runs with zero audio involvement, one continuous
history across a text->voice->text sequence on one thread_id, system
prompt selection as the ONLY modality branch, the modality snapshot test
(same intent -> same tool calls with same args), speech sanitization for
the voice adapter, cache-key normalization, and the transport layer's
text-first behavior (no TTS on text turns)."""

from __future__ import annotations

import re
import uuid
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

import app.agent.tools.booking_tools as bt
from app.agent.graph import build_graph
from app.agent.prompts.system_prompt import (
    BOOKING_SYSTEM_PROMPT_TEXT,
    BOOKING_SYSTEM_PROMPT_VOICE,
    TEXT_SUFFIX,
    VOICE_SUFFIX,
)
from app.audio.speech_text import sanitize_for_speech
from app.audio.stt_client import TranscriptionResult
from app.services.booking_client import BookingClient
from app.services.semantic_cache import normalize_question
from tests.fixtures import mock_booking_api as mock

MD_CHARS = re.compile(r"[*_#`\[\]|>]")


class RecordingLLM:
    """Scripted responses; records every message list it was invoked with."""

    def __init__(self, responses: list[AIMessage]):
        self.responses = deque(responses)
        self.calls: list[list] = []

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        return self.responses.popleft()


def _graph():
    return build_graph().compile(checkpointer=MemorySaver())


def _turn(utterance: str, modality: str) -> dict:
    return {
        "session_id": "sess-m",
        "patient_id": "pat-1",
        "user_utterance": utterance,
        "modality": modality,
        "turn_id": str(uuid.uuid4()),
        "input_confidence": 0.9 if modality == "voice" else None,
    }


@pytest.fixture
def booking_env(monkeypatch):
    mock.reset()
    transport = httpx.ASGITransport(app=mock.app)
    client = BookingClient(base_url="http://mock", api_key="test-key", transport=transport)
    redis = FakeAsyncRedis()
    monkeypatch.setattr(bt, "_client", client)
    monkeypatch.setattr(bt, "get_redis", lambda: redis)
    yield client


# ------------------------------------------------------------ core / history


async def test_text_mode_runs_with_no_audio_services(monkeypatch):
    llm = RecordingLLM([AIMessage(content="Which doctor would you like?")])
    monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", lambda: llm)

    result = await _graph().ainvoke(
        _turn("book an appointment", "text"),
        config={"configurable": {"thread_id": "t-text"}},
    )
    assert result["final_response_text"] == "Which doctor would you like?"


async def test_one_history_across_text_voice_text(monkeypatch):
    llm = RecordingLLM([AIMessage(content=f"reply {i}") for i in range(3)])
    monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", lambda: llm)

    graph = _graph()
    cfg = {"configurable": {"thread_id": "t-mixed"}}
    await graph.ainvoke(_turn("book an appointment", "text"), config=cfg)
    await graph.ainvoke(_turn("doctor rao please", "voice"), config=cfg)
    result = await graph.ainvoke(_turn("monday morning", "text"), config=cfg)

    contents = [m.content for m in result["messages"]]
    assert contents == [
        "book an appointment", "reply 0",
        "doctor rao please", "reply 1",
        "monday morning", "reply 2",
    ]


# ------------------------------------------------------- message text


def test_message_text_flattens_streamed_block_content():
    """Streamed responses carry a LIST of content blocks, not a string.
    str() on that list renders a Python repr -- which is exactly how
    `[{'text': ..., 'type': 'text'}]` once reached a user's screen."""
    from langchain_core.messages import AIMessage

    from app.agent.llm import message_text

    assert message_text(AIMessage(content="plain string")) == "plain string"

    streamed = AIMessage(
        content=[
            {"type": "text", "text": "Here are the specialties: "},
            {"type": "text", "text": "General Physician."},
        ]
    )
    flat = message_text(streamed)
    assert flat == "Here are the specialties: General Physician."
    assert "{" not in flat and "'type'" not in flat

    # tool_use blocks contribute no display text
    mixed = AIMessage(
        content=[
            {"type": "text", "text": "Let me check. "},
            {"type": "tool_use", "id": "t1", "name": "list_doctors", "input": {}},
        ]
    )
    assert message_text(mixed) == "Let me check. "


async def test_streamed_turn_final_text_is_plain_prose(monkeypatch):
    """End-to-end guard for the same bug: a streaming LLM must not leave
    a repr in final_response_text."""
    from langchain_core.messages import AIMessageChunk

    class StreamingLLM:
        async def astream(self, _messages):
            for part in ("Here are ", "the specialties."):
                yield AIMessageChunk(content=[{"type": "text", "text": part, "index": 0}])

        async def ainvoke(self, _messages):
            raise AssertionError("should have streamed")

    monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", lambda: StreamingLLM())

    async def sink(_delta):
        pass

    from app.streaming import token_stream

    with token_stream(sink):
        result = await _graph().ainvoke(
            _turn("book an appointment", "text"),
            config={"configurable": {"thread_id": "t-stream-text"}},
        )
    assert result["final_response_text"] == "Here are the specialties."


# ------------------------------------------------- architectural guard


def test_no_modality_branch_inside_the_graph():
    """The definition-of-done invariant, enforced structurally rather than
    by review: nothing in the agent package may branch on modality. The
    only permitted use is selecting a system-prompt variant (a dict
    lookup) and copying the value into an audit record."""
    agent_dir = Path(__file__).resolve().parents[1] / "app" / "agent"
    branch = re.compile(r"""if\s+.*modality.*(==|!=|\bin\b)""")
    offenders = []
    for path in agent_dir.rglob("*.py"):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if "modality" in code and branch.search(code):
                offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, "modality branch found inside the graph:\n" + "\n".join(offenders)


def test_graph_nodes_never_import_audio_or_transport():
    """Voice is an adapter wrapped around the graph, not a dependency of
    it: a node importing STT/TTS/transport would invert the layering."""
    agent_dir = Path(__file__).resolve().parents[1] / "app" / "agent"
    forbidden = ("app.audio.stt", "app.audio.tts", "app.session_ws", "app.voice_pipeline")
    offenders = [
        f"{path.name}: {token}"
        for path in agent_dir.rglob("*.py")
        for token in forbidden
        if token in path.read_text(encoding="utf-8")
    ]
    assert not offenders, "graph reached into the transport/audio layer:\n" + "\n".join(offenders)


# ------------------------------------------------------- prompt selection


async def test_system_prompt_is_the_only_modality_branch(monkeypatch):
    llm = RecordingLLM(
        [AIMessage(content="text reply"), AIMessage(content="voice reply")]
    )
    monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", lambda: llm)

    graph = _graph()
    await graph.ainvoke(
        _turn("book an appointment", "text"), config={"configurable": {"thread_id": "a"}}
    )
    await graph.ainvoke(
        _turn("book an appointment", "voice"), config={"configurable": {"thread_id": "b"}}
    )

    text_system = llm.calls[0][0].content[0]["text"]
    voice_system = llm.calls[1][0].content[0]["text"]
    assert text_system == BOOKING_SYSTEM_PROMPT_TEXT
    assert voice_system == BOOKING_SYSTEM_PROMPT_VOICE
    # shared behavioural core, different surface-form suffix
    assert text_system.removesuffix(TEXT_SUFFIX) == voice_system.removesuffix(VOICE_SUFFIX)
    # everything after the system prompt is modality-blind
    assert [m.content for m in llm.calls[0][1:]] == [m.content for m in llm.calls[1][1:]]


async def test_snapshot_same_intent_same_tool_calls_both_modalities(booking_env, monkeypatch):
    """Identical user intent in both modalities must produce the same tool
    calls with the same arguments -- and identical tool results."""
    tool_call = {
        "name": "list_doctors",
        "args": {"specialty": "Dermatology"},
        "id": "tc-1",
        "type": "tool_call",
    }
    outputs = {}
    for modality in ("text", "voice"):
        llm = RecordingLLM(
            [
                AIMessage(content="", tool_calls=[tool_call]),
                AIMessage(content="Here are the doctors."),
            ]
        )
        monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", lambda llm=llm: llm)
        result = await _graph().ainvoke(
            _turn("show me skin doctors", modality),
            config={"configurable": {"thread_id": f"t-{modality}"}},
        )
        # the executed tool call and its result, as seen in history
        executed = [m for m in result["messages"] if getattr(m, "tool_calls", None)]
        tool_results = [m for m in result["messages"] if m.type == "tool"]
        outputs[modality] = (
            [tc["name"] for m in executed for tc in m.tool_calls],
            [tc["args"] for m in executed for tc in m.tool_calls],
            [m.content for m in tool_results],
        )

    assert outputs["text"] == outputs["voice"]


# ------------------------------------------------------- speech sanitizer


@pytest.mark.parametrize(
    "markdown,expected",
    [
        ("**Dr. Rao** is available", "Dr. Rao is available"),
        ("# Available doctors\n- Dr. Rao\n- Dr. Kumar", "Available doctors. Dr. Rao. Dr. Kumar."),
        ("Book at [our site](https://example.com) today", "Book at our site today"),
        ("Use code `FIRST50` now", "Use code FIRST50 now"),
        ("1. Monday\n2. Tuesday", "Monday. Tuesday."),
    ],
)
def test_sanitize_for_speech(markdown, expected):
    out = sanitize_for_speech(markdown)
    assert out == expected
    assert not MD_CHARS.search(out)


def test_sanitized_speech_never_contains_markdown_characters():
    nasty = "## Hi\n\n**bold** _it_ `code` [x](http://a) \n| a | b |\n> quote\n- item"
    assert not MD_CHARS.search(sanitize_for_speech(nasty))


@pytest.mark.parametrize(
    "constant",
    [
        "GREETING_TEXT",
        "EXIT_CONFIRMATION_TEXT",
        "BOOKING_ON_HOLD_TEXT",
    ],
)
def test_canned_replies_are_one_string_for_both_modalities(constant):
    """These are emitted verbatim on both the chat and the speech path, so
    each has to read correctly typed *and* spoken -- there is no per-
    modality variant to fall back on, and a modality branch here would
    violate the layering rule this module enforces. Byte-stability under
    the sanitizer is also what lets the per-sentence TTS cache hit them."""
    import app.agent.nodes.intent_router as router

    text = getattr(router, constant)
    assert not MD_CHARS.search(text), f"{constant} carries markdown"
    assert not re.search(r"\d", text), f"{constant} has a numeral; spell it out"
    assert sanitize_for_speech(text) == text, f"{constant} is rewritten before synthesis"


# ------------------------------------------------------------ cache keys


def test_normalize_question_is_modality_independent():
    assert normalize_question("  What are your   hours? ") == "what are your hours"
    assert normalize_question("what are your hours") == "what are your hours"
    assert normalize_question("WHAT ARE YOUR HOURS?!") == "what are your hours"


# ------------------------------------------------------------ transport


class FakeWebSocket:
    def __init__(self) -> None:
        self.json_frames: list[dict] = []
        self.binary_frames: list[bytes] = []

    async def send_json(self, data: dict) -> None:
        self.json_frames.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.binary_frames.append(data)


@pytest.fixture
def ws_env(monkeypatch):
    import app.ws_handler as ws

    redis = FakeAsyncRedis()
    monkeypatch.setattr(ws, "get_redis", lambda: redis)

    async def fake_transcribe(_audio, content_type="audio/webm"):
        return TranscriptionResult(text="spoken words", confidence=0.9, quality="ok")

    monkeypatch.setattr(ws._stt_client, "transcribe", fake_transcribe)

    env = SimpleNamespace(
        ws=ws,
        payloads=[],
        result={"final_response_text": "reply", "route": "faq", "booking_context": {}},
        tts_texts=[],
    )

    class FakeGraph:
        async def ainvoke(self, payload, config=None):
            env.payloads.append(payload)
            return env.result

    class FakeTTS:
        async def synthesize(self, text: str) -> bytes:
            env.tts_texts.append(text)
            return b"tts-bytes"

    monkeypatch.setattr(ws, "get_compiled_graph", lambda: FakeGraph())
    env.tts = FakeTTS()
    return env


async def test_text_turn_is_text_first(ws_env):
    socket = FakeWebSocket()
    await ws_env.ws._handle_turn(socket, "s-1", None, None, ws_env.tts, text_input="hello")

    payload = ws_env.payloads[0]
    assert payload["modality"] == "text"
    assert payload["input_confidence"] is None
    assert payload["turn_id"]

    # no synthesis, no audio bytes -- the transcript bubble is the product
    assert ws_env.tts_texts == []
    assert socket.binary_frames == []
    transcript = next(f for f in socket.json_frames if f["type"] == "transcript")
    assert transcript["modality"] == "text"
    assert socket.json_frames[-1]["type"] == "turn_end"


async def test_voice_turn_synthesizes_sanitized_reply(ws_env):
    ws_env.result = {**ws_env.result, "final_response_text": "**Yes!** See:\n- Dr. Rao"}
    socket = FakeWebSocket()
    await ws_env.ws._handle_turn(socket, "s-2", None, b"audio", ws_env.tts)

    assert ws_env.payloads[0]["modality"] == "voice"
    assert ws_env.payloads[0]["input_confidence"] == 0.9
    assert socket.binary_frames == [b"tts-bytes"]
    # the TTS adapter applies modality formatting -- never the graph
    assert ws_env.tts_texts == ["Yes! See: Dr. Rao."]
    assert not MD_CHARS.search(ws_env.tts_texts[0])


async def test_turn_ids_are_unique_per_turn(ws_env):
    await ws_env.ws._handle_turn(FakeWebSocket(), "s-3", None, None, ws_env.tts, text_input="a")
    await ws_env.ws._handle_turn(FakeWebSocket(), "s-3", None, None, ws_env.tts, text_input="b")
    ids = [p["turn_id"] for p in ws_env.payloads]
    assert len(set(ids)) == 2
