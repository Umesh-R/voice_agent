"""Phase 6: the degradation ladder.

Human handoff is currently disabled (see "handoff (disabled)" markers in
app/agent/graph.py and nodes/confidence_gate.py), so every handoff test in
this file is commented out rather than deleted -- uncomment them together
with the production code. What remains covers the parts that still run:
the router's unclassified streak, tool errors degrading into messages
instead of aborting turns, and the WebSocket layer revealing the
typed-input fallback and accepting typed turns."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fakeredis import FakeAsyncRedis

# handoff (disabled):
# from langchain_core.messages import AIMessage, HumanMessage
# from langgraph.checkpoint.memory import MemorySaver
# from prometheus_client import REGISTRY
# from app.agent.graph import build_graph
# from app.agent.nodes.confidence_gate import confidence_gate
# from app.agent.nodes.handoff import HANDOFF_TEXT, POST_HANDOFF_TEXT
# from app.agent.nodes.handoff import handoff as handoff_node
# from app.services.handoff_log import HandoffLog
from app.agent.nodes.intent_router import intent_router
from app.audio.stt_client import TranscriptionResult
from app.observability import record_tool_error


# handoff (disabled):
# def _sample(name: str, labels: dict[str, str]) -> float:
#     return REGISTRY.get_sample_value(name, labels) or 0.0


# ------------------------------------------- gate triggers (handoff: disabled)


# def _gate_state(utterance: str = "hello there", **overrides) -> dict:
#     state = {"user_utterance": utterance, "input_confidence": 0.9, "booking_context": {}}
#     state.update(overrides)
#     return state
#
#
# @pytest.mark.parametrize(
#     "utterance,reason",
#     [
#         ("can I talk to a human please", "user_requested"),
#         ("get me an operator", "user_requested"),
#         ("this is ridiculous", "frustration"),
#         ("it's still not working", "frustration"),
#     ],
# )
# async def test_explicit_cues_trigger_handoff_even_at_high_confidence(utterance, reason):
#     result = await confidence_gate(_gate_state(utterance))
#     assert result["stt_gate"] == "handoff"
#     assert result["handoff_reason"] == reason
#     # the turn's HumanMessage is appended here; handoff node adds the reply
#     assert [type(m) for m in result["messages"]] == [HumanMessage]
#
#
# async def test_tool_error_streak_triggers_handoff():
#     result = await confidence_gate(_gate_state(tool_error_streak=2))
#     assert result["stt_gate"] == "handoff"
#     assert result["handoff_reason"] == "tool_errors"
#
#
# async def test_router_unclassified_streak_triggers_handoff():
#     result = await confidence_gate(_gate_state(router_unclassified_streak=2))
#     assert result["handoff_reason"] == "router_unclassified"
#
#
# async def test_long_booking_triggers_handoff_but_long_faq_does_not():
#     long_booking = await confidence_gate(
#         _gate_state(turn_idx=12, booking_context={"in_progress": True})
#     )
#     assert long_booking["handoff_reason"] == "long_conversation"
#
#     long_faq = await confidence_gate(_gate_state(turn_idx=12, booking_context={}))
#     assert long_faq["stt_gate"] == "proceed"
#
#
# async def test_thresholds_are_config_driven(monkeypatch):
#     monkeypatch.setattr(settings, "tool_error_handoff_streak", 5)
#     result = await confidence_gate(_gate_state(tool_error_streak=2))
#     assert result["stt_gate"] == "proceed"
#
#
# async def test_handed_off_sessions_get_holding_response():
#     result = await confidence_gate(_gate_state("is it done yet", handed_off=True))
#     assert result["stt_gate"] == "reprompt"
#     assert result["final_response_text"] == POST_HANDOFF_TEXT


# --------------------------------------------- handoff node (handoff: disabled)


# @pytest.fixture
# def handoff_redis(monkeypatch):
#     redis = FakeAsyncRedis()
#     monkeypatch.setattr("app.agent.nodes.handoff.get_redis", lambda: redis)
#     return redis
#
#
# async def test_handoff_node_packages_everything(handoff_redis):
#     before = _sample("handoff_total", {"reason": "tool_errors"})
#     state = {
#         "session_id": "sess-h",
#         "patient_id": "pat-1",
#         "handoff_reason": "tool_errors",
#         "turn_idx": 7,
#         "messages": [
#             HumanMessage(content="book me with dr rao"),
#             AIMessage(content="Which day works?"),
#             HumanMessage(content="tuesday"),
#         ],
#         "booking_context": {"in_progress": True},
#         "pending_action": {"kind": "create", "args": {"doctor_id": "doc-1"}},
#         "rejected_slots": ["create|doc-1|x"],
#     }
#     result = await handoff_node(state)
#
#     assert result["final_response_text"] == HANDOFF_TEXT
#     assert result["handed_off"] is True
#
#     (entry,) = await HandoffLog(handoff_redis).fetch()
#     assert entry["session_id"] == "sess-h"
#     assert entry["reason"] == "tool_errors"
#     assert entry["turn_idx"] == 7
#     assert [t["content"] for t in entry["transcript"]] == [
#         "book me with dr rao",
#         "Which day works?",
#         "tuesday",
#     ]
#     slots = entry["partial_slots"]
#     assert slots["pending_action"]["kind"] == "create"
#     assert slots["rejected_slots"] == ["create|doc-1|x"]
#     assert _sample("handoff_total", {"reason": "tool_errors"}) == before + 1
#
#
# async def test_handoff_log_is_capped_and_newest_first(handoff_redis, monkeypatch):
#     monkeypatch.setattr(settings, "handoff_log_max_entries", 2)
#     log = HandoffLog(handoff_redis)
#     for i in range(3):
#         await log.append({"session_id": f"s{i}", "reason": "frustration"})
#     entries = await log.fetch()
#     assert [e["session_id"] for e in entries] == ["s2", "s1"]


# ------------------------------------------------- router unclassified streak


async def test_router_counts_unclassifiable_labels(monkeypatch):
    class FakeLLM:
        async def ainvoke(self, _messages):
            return SimpleNamespace(content="banana")

    monkeypatch.setattr("app.agent.llm.get_llm", lambda: FakeLLM())
    result = await intent_router(
        {"user_utterance": "hmm ehh the thing", "router_unclassified_streak": 1}
    )
    assert result["route"] == "faq"  # still answers
    assert result["router_unclassified_streak"] == 2


async def test_router_classifier_error_counts_as_unclassified(monkeypatch):
    class BrokenLLM:
        async def ainvoke(self, _messages):
            raise RuntimeError("llm down")

    monkeypatch.setattr("app.agent.llm.get_llm", lambda: BrokenLLM())
    result = await intent_router({"user_utterance": "hmm ehh the thing"})
    assert result["route"] == "faq"
    assert result["router_unclassified_streak"] == 1


async def test_router_success_resets_streak():
    result = await intent_router(
        {"user_utterance": "book an appointment", "router_unclassified_streak": 1}
    )
    assert result["router_unclassified_streak"] == 0


# ------------------------------------------------------------ ws layer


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
        return b"tts"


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
        redis=redis,
        payloads=[],
        result={"final_response_text": "ok", "route": "faq", "booking_context": {}},
        on_invoke=None,
    )

    class FakeGraph:
        async def ainvoke(self, payload, config=None):
            env.payloads.append(payload)
            if env.on_invoke:
                env.on_invoke()
            return env.result

    monkeypatch.setattr(ws, "get_compiled_graph", lambda: FakeGraph())
    return env


async def test_typed_input_skips_stt_and_reaches_graph(ws_env):
    socket = FakeWebSocket()
    await ws_env.ws._handle_turn(
        socket, "s-t", None, None, FakeTTS(), text_input="type this instead"
    )
    payload = ws_env.payloads[0]
    assert payload["user_utterance"] == "type this instead"
    assert payload["input_confidence"] is None  # typed text bypasses gating
    assert socket.json_frames[0] == {
        "type": "transcript",
        "text": "type this instead",
        "modality": "text",
    }


def test_parse_text_input_frames():
    from app.ws_handler import _parse_text_input

    assert _parse_text_input('{"type": "text_input", "text": " hi "}') == "hi"
    assert _parse_text_input('{"type": "keepalive"}') is None
    assert _parse_text_input("not json") is None
    assert _parse_text_input(None) is None


async def test_show_text_input_revealed_after_repeated_failures(ws_env):
    ws_env.result = {**ws_env.result, "consecutive_low_confidence": 2}
    socket = FakeWebSocket()
    await ws_env.ws._handle_turn(socket, "s-r", None, b"audio", FakeTTS())
    assert {"type": "show_text_input"} in socket.json_frames


# handoff (disabled):
# async def test_handoff_frames_sent(ws_env):
#     ws_env.result = {**ws_env.result, "handed_off": True, "handoff_reason": "frustration"}
#     socket = FakeWebSocket()
#     await ws_env.ws._handle_turn(socket, "s-h", None, b"audio", FakeTTS())
#     assert {"type": "handoff", "reason": "frustration"} in socket.json_frames
#     assert {"type": "show_text_input"} in socket.json_frames


async def test_tool_error_streak_persists_across_turns(ws_env):
    ws_env.on_invoke = lambda: record_tool_error("create_appointment", "BookingAPIError")
    await ws_env.ws._handle_turn(FakeWebSocket(), "s-e", None, b"a", FakeTTS())
    assert await ws_env.redis.get("session:s-e:tool_error_streak") == b"1"

    # next turn reads the streak into the graph payload
    await ws_env.ws._handle_turn(FakeWebSocket(), "s-e", None, b"a", FakeTTS())
    assert ws_env.payloads[1]["tool_error_streak"] == 1

    # a clean turn resets it
    ws_env.on_invoke = None
    await ws_env.ws._handle_turn(FakeWebSocket(), "s-e", None, b"a", FakeTTS())
    await ws_env.ws._handle_turn(FakeWebSocket(), "s-e", None, b"a", FakeTTS())
    assert ws_env.payloads[3]["tool_error_streak"] == 0


# --------------------------------------------- full graph (handoff: disabled)


# async def test_full_graph_handoff_without_any_llm(handoff_redis, monkeypatch):
#     def explode():
#         raise AssertionError("LLM must not run on a handoff turn")
#
#     monkeypatch.setattr("app.agent.llm.get_llm", explode)
#     monkeypatch.setattr("app.agent.nodes.booking_agent.get_booking_llm", explode)
#
#     graph = build_graph().compile(checkpointer=MemorySaver())
#     cfg = {"configurable": {"thread_id": "t-handoff"}}
#     base = {"session_id": "sess-full", "input_confidence": 0.9}
#
#     turn1 = await graph.ainvoke(
#         {**base, "user_utterance": "I want to speak to a real person"}, config=cfg
#     )
#     assert turn1["final_response_text"] == HANDOFF_TEXT
#     assert turn1["handed_off"] is True
#
#     (entry,) = await HandoffLog(handoff_redis).fetch()
#     assert entry["reason"] == "user_requested"
#     assert entry["transcript"][-1]["content"] == "I want to speak to a real person"
#
#     turn2 = await graph.ainvoke({**base, "user_utterance": "hello?"}, config=cfg)
#     assert turn2["final_response_text"] == POST_HANDOFF_TEXT

