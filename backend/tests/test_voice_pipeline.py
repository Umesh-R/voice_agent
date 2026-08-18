"""Phases 6-9 in the continuous-voice pipeline.

Semantic endpointing (soft keeps listening / complete ends early / whole
utterance re-transcribed), streaming sentence TTS with char ranges,
barge-in's three-stage cancellation plus history truncation, and the
confirmation-safety gate that keeps an early "yes" from booking anything.

Everything is injected: scripted VAD probabilities, scripted STT results,
a fake graph exposing the checkpointer surface the pipeline actually uses."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.audio.segmenter import FRAME_MS
from app.audio.stt_client import TranscriptionResult
from app.config import settings
from app.voice_pipeline import TRUNCATION_MARK, VoicePipeline

FRAME = b"\x01\x02" * 512
SILENT = b"\x00\x00" * 512


def _ms(n: int) -> int:
    return n // FRAME_MS


class FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)

    def frames(self, kind: str) -> list[dict]:
        return [f for f in self.sent if f.get("type") == kind]


@dataclass
class FakeSession:
    thread_id: str = "th-voice"
    playback: dict = field(default_factory=dict)


class FakeSTT:
    """Returns scripted results in order; records what it was asked."""

    def __init__(self, results: list[TranscriptionResult]):
        self.results = list(results)
        self._last = results[-1]
        self.calls: list[dict] = []

    async def transcribe(self, audio, prompt=None, segmented=False, suffix=None):
        self.calls.append(
            {"bytes": len(audio), "prompt": prompt, "segmented": segmented}
        )
        # Each pause gets its own interim pass, so a turn may transcribe
        # more times than a test scripts; hold the last result after that.
        if self.results:
            self._last = self.results.pop(0)
        return self._last


class FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []

    async def synthesize(self, text: str) -> bytes:
        self.spoken.append(text)
        return b"audio:" + text.encode()


class FakeGraph:
    """Only the checkpointer surface the pipeline touches."""

    def __init__(self, values: dict | None = None):
        self.values = values or {}
        self.updates: list[dict] = []

    async def aget_state(self, config):
        return type("Snapshot", (), {"values": self.values})()

    async def aupdate_state(self, config, update):
        self.updates.append(update)
        self.values.update(update)


class FakeRecorder:
    """Stands in for TurnTraceRecorder: records instead of touching Redis."""

    def __init__(self) -> None:
        self.persisted: list[tuple] = []
        self.amended: list[tuple] = []
        self._next = 0

    async def next_turn_idx(self) -> int:
        idx = self._next
        self._next += 1
        return idx

    async def persist(self, collector, trace, voice=None) -> None:
        self.persisted.append((collector, trace, voice))

    async def amend(self, turn_idx, patch) -> None:
        self.amended.append((turn_idx, patch))


def build_pipeline(
    *,
    stt: FakeSTT,
    graph: FakeGraph | None = None,
    turn_result: dict | None = None,
    stream_text: str | None = None,
    tts: FakeTTS | None = None,
    recorder=None,
):
    ws = FakeWebSocket()
    session = FakeSession()
    graph = graph or FakeGraph()
    tts = tts or FakeTTS()
    calls: list[dict] = []

    async def run_turn(**kwargs):
        calls.append(kwargs)
        if stream_text:
            from app.streaming import emit_token

            for word in stream_text.split(" "):
                await emit_token(word + " ")
        return turn_result if turn_result is not None else {
            "final_response_text": stream_text or "ok",
        }

    def vad(frame: bytes) -> float:
        return 0.0 if frame == SILENT else 0.9

    pipeline = VoicePipeline(
        ws,
        session,
        vad=vad,
        stt_client=stt,
        tts_client=tts,
        graph=graph,
        patient_id="pat-1",
        user_timezone=None,
        run_turn=run_turn,
        recorder=recorder,
    )
    return pipeline, ws, session, graph, tts, calls


async def feed(pipeline, frames: list[bytes]) -> None:
    for frame in frames:
        await pipeline.feed_frame(frame)


def _result(text: str, confidence: float = 0.9, quality: str = "ok") -> TranscriptionResult:
    return TranscriptionResult(
        text=text, confidence=confidence, quality=quality, metrics={"avg_logprob": -0.2}
    )


# ------------------------------------------------------- semantic endpointing


async def test_pause_mid_phone_number_does_not_end_the_turn():
    """The acceptance case: a 500 ms pause after digit five must not cut
    the user off, and the final transcript holds the whole number."""
    stt = FakeSTT([_result("98765"), _result("98765 43210")])
    graph = FakeGraph({"final_response_text": "What's your phone number?"})
    pipeline, ws, _, _, _, calls = build_pipeline(stt=stt, graph=graph)

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(500))  # soft endpoint fires here

    assert ws.frames("transcript_interim")[0]["text"] == "98765"
    assert calls == []  # incomplete -> agent NOT invoked
    assert pipeline.segmenter.speaking()  # still listening

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))  # hard endpoint

    assert ws.frames("transcript_final")[0]["text"] == "98765 43210"
    assert len(calls) == 1
    assert calls[0]["utterance"] == "98765 43210"


async def test_complete_utterance_ends_at_the_soft_endpoint():
    """A confirmation should not wait out the hard threshold."""
    stt = FakeSTT([_result("yes"), _result("yes")])
    graph = FakeGraph({"booking_context": {"awaiting_confirmation": True}})
    pipeline, ws, _, _, _, calls = build_pipeline(stt=stt, graph=graph)

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(450))  # soft only -- no hard yet

    assert len(calls) == 1, "complete utterance must end the turn at the soft endpoint"
    assert not pipeline.segmenter.speaking()


async def test_whole_utterance_is_retranscribed_not_concatenated():
    """Interim fragments are disposable: after a mid-utterance pause the
    turn's transcript comes from ONE clean pass over the full audio from
    onset -- "the sixteenth actually" means nothing transcribed alone."""
    stt = FakeSTT(
        [
            _result("book me for the"),  # incomplete -> keeps listening
            _result("book me for the fifteenth, actually the sixteenth"),
        ]
    )
    pipeline, ws, _, _, _, calls = build_pipeline(stt=stt, graph=FakeGraph())

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(500))  # pause mid-thought
    assert calls == []  # dangling "the" -> not a turn boundary

    await feed(pipeline, [FRAME] * _ms(600))
    await feed(pipeline, [SILENT] * _ms(950))

    # one turn, one coherent transcript -- not two glued fragments
    assert len(calls) == 1
    assert calls[0]["utterance"] == "book me for the fifteenth, actually the sixteenth"
    # the final pass saw MORE audio than the interim snapshot
    assert stt.calls[-1]["bytes"] > stt.calls[0]["bytes"]
    assert all(call["segmented"] for call in stt.calls)


async def test_hallucination_never_wakes_the_agent():
    stt = FakeSTT([_result("Thank you.", confidence=0.1, quality="hallucination")])
    pipeline, ws, _, _, _, calls = build_pipeline(stt=stt, graph=FakeGraph())

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    assert calls == []
    assert ws.frames("transcript_final") == []
    assert ws.frames("state")[-1]["value"] == "IDLE"


async def test_state_conditioned_prompt_is_passed_to_stt():
    stt = FakeSTT([_result("yes"), _result("yes")])
    graph = FakeGraph({"booking_context": {"awaiting_confirmation": True}})
    pipeline, *_ = build_pipeline(stt=stt, graph=graph)

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(450))

    assert "confirm" in stt.calls[0]["prompt"]


# ------------------------------------------------------------ streaming tts


async def test_sentences_are_synthesized_as_they_complete():
    stt = FakeSTT([_result("book me in"), _result("book me in")])
    tts = FakeTTS()
    pipeline, ws, _, _, _, _ = build_pipeline(
        stt=stt,
        tts=tts,
        stream_text="Sure thing. Dr. Rao is free at two. Shall I book it?",
        turn_result={"final_response_text": "Sure thing. Dr. Rao is free at two. Shall I book it?"},
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    chunks = ws.frames("audio_chunk")
    assert len(chunks) >= 2
    assert [c["seq"] for c in chunks] == list(range(len(chunks)))
    # char ranges are contiguous and index into the response text
    assert chunks[0]["char_start"] == 0
    for a, b in zip(chunks, chunks[1:]):
        assert b["char_start"] >= a["char_end"] - 1
    assert "Dr. Rao" in " ".join(tts.spoken)  # abbreviation not split mid-name


async def test_time_to_first_audio_is_measured():
    stt = FakeSTT([_result("hi"), _result("hi")])
    pipeline, ws, _, _, _, _ = build_pipeline(
        stt=stt, stream_text="Hello there.", turn_result={"final_response_text": "Hello there."}
    )
    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    assert pipeline.speaking_turn.metrics.time_to_first_audio_ms is not None
    assert pipeline.speaking_turn.metrics.tts_first_chunk_ms is not None


# ---------------------------------------------------------------- barge-in


async def test_barge_in_cancels_and_truncates_history():
    """The one that gets missed: history must contain only what was heard."""
    stt = FakeSTT([_result("hi"), _result("hi"), _result("stop"), _result("stop")])
    full = "Here are the available slots for Dr. Rao tomorrow morning."
    graph = FakeGraph(
        {"messages": [HumanMessage(content="hi"), AIMessage(content=full, id="ai-1")]}
    )
    pipeline, ws, session, graph, _, _ = build_pipeline(
        stt=stt, graph=graph, stream_text=full, turn_result={"final_response_text": full}
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    turn = pipeline.speaking_turn
    # the client played 20 chars before the user cut in
    session.playback[turn.turn_id] = {"chars_played": 20}

    await feed(pipeline, [FRAME] * _ms(400))  # user speaks over playback

    assert ws.frames("cancelled")[0]["reason"] == "barge_in"
    assert turn.cancelled is True

    (update,) = [u for u in graph.updates if "messages" in u]
    rewritten = update["messages"][0]
    assert rewritten.id == "ai-1"  # replaces by id, not appends
    assert rewritten.content == full[:20] + TRUNCATION_MARK
    assert len(rewritten.content) < len(full)


async def test_no_truncation_when_everything_was_heard():
    stt = FakeSTT([_result("hi"), _result("hi"), _result("more"), _result("more")])
    full = "Short reply."
    graph = FakeGraph({"messages": [AIMessage(content=full, id="ai-2")]})
    pipeline, ws, session, graph, _, _ = build_pipeline(
        stt=stt, graph=graph, stream_text=full, turn_result={"final_response_text": full}
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    turn = pipeline.speaking_turn
    session.playback[turn.turn_id] = {"chars_played": len(turn.full_text)}
    await feed(pipeline, [FRAME] * _ms(400))

    (update,) = [u for u in graph.updates if "messages" in u]
    assert update["messages"][0].content.strip() == full  # no interruption mark
    assert TRUNCATION_MARK not in update["messages"][0].content


async def test_agent_audio_alone_does_not_trigger_barge_in():
    """Silence during playback (the AEC-clean case) must not self-trigger."""
    stt = FakeSTT([_result("hi"), _result("hi")])
    pipeline, ws, _, _, _, _ = build_pipeline(stt=stt, graph=FakeGraph())
    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    pipeline.speaking = True
    await feed(pipeline, [SILENT] * _ms(2000))
    assert ws.frames("cancelled") == []


# ------------------------------------------------- confirmation safety


def _proposal_state(prompt_turn_id: str = "prompt-1") -> dict:
    return {
        "booking_context": {"in_progress": True, "awaiting_confirmation": True},
        "pending_action": {
            "kind": "create",
            "tool_name": "create_appointment",
            "readback": "Book Dr. Rao on Monday at nine -- yes or no?",
            "prompt_turn_id": prompt_turn_id,
            "args": {"doctor_id": "doc-1"},
        },
    }


async def test_yes_during_playback_does_not_book():
    """A confirmation arriving before the readback finished playing is
    discarded; the agent is never invoked and the proposal survives."""
    stt = FakeSTT([_result("yes"), _result("yes")])
    graph = FakeGraph(_proposal_state())
    pipeline, ws, session, graph, tts, calls = build_pipeline(stt=stt, graph=graph)
    session.playback["prompt-1"] = {"started_at": 1000.0}  # never completed

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(450))

    assert calls == [], "the agent must not be invoked -- nothing may move"
    assert ws.frames("cancelled")[0]["reason"] == "confirmation_reprompt"
    spoken = " ".join(tts.spoken)
    assert "read it back again" in spoken
    assert "Book Dr. Rao on Monday at nine" in spoken  # re-prompted in FULL
    assert graph.values["pending_action"] is not None  # proposal untouched


async def test_yes_after_playback_completes_proceeds(monkeypatch):
    import time as time_mod

    stt = FakeSTT([_result("yes"), _result("yes")])
    graph = FakeGraph(_proposal_state())
    pipeline, ws, session, graph, _, calls = build_pipeline(stt=stt, graph=graph)
    # playback finished well before the user started speaking
    session.playback["prompt-1"] = {"completed_at": time_mod.time() - 5}

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(450))

    assert len(calls) == 1
    assert calls[0]["utterance"] == "yes"
    assert ws.frames("cancelled") == []


async def test_low_confidence_yes_reprompts_instead_of_booking():
    import time as time_mod

    floor = settings.confirmation_confidence_floor
    stt = FakeSTT([_result("yes", confidence=floor - 0.2), _result("yes", confidence=floor - 0.2)])
    graph = FakeGraph(_proposal_state())
    pipeline, ws, session, graph, tts, calls = build_pipeline(stt=stt, graph=graph)
    session.playback["prompt-1"] = {"completed_at": time_mod.time() - 5}

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(450))

    assert calls == []
    assert "didn't catch that clearly enough" in " ".join(tts.spoken)


async def test_non_confirmation_utterance_is_not_gated():
    """Only confirmation-shaped replies are gated; a correction during a
    pending proposal still reaches the agent."""
    stt = FakeSTT([_result("actually make it tuesday"), _result("actually make it tuesday")])
    graph = FakeGraph(_proposal_state())
    pipeline, ws, session, graph, _, calls = build_pipeline(stt=stt, graph=graph)
    session.playback["prompt-1"] = {"started_at": 1000.0}  # incomplete playback

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    assert len(calls) == 1


async def test_proposal_is_tagged_with_its_prompt_turn():
    """So the next turn's gate knows which playback to require."""
    stt = FakeSTT([_result("book me in"), _result("book me in")])
    graph = FakeGraph()
    pipeline, ws, _, graph, _, _ = build_pipeline(
        stt=stt,
        graph=graph,
        turn_result={
            "final_response_text": "Book Dr. Rao? yes or no?",
            "pending_action": {"kind": "create", "readback": "Book Dr. Rao? yes or no?"},
        },
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    tagged = [u for u in graph.updates if "pending_action" in u]
    assert tagged and tagged[0]["pending_action"]["prompt_turn_id"] == pipeline.speaking_turn.turn_id


async def test_reprompt_retags_the_proposal_with_the_new_prompt_turn():
    """After a rejected confirmation the proposal is re-read on a *new*
    turn, so the gate must require that turn's playback. Left pointing at
    the original prompt -- which already completed -- a "yes" spoken over
    the re-read would be accepted, defeating the gate entirely."""
    stt = FakeSTT([_result("yes"), _result("yes")])
    graph = FakeGraph(_proposal_state())
    pipeline, ws, session, graph, tts, calls = build_pipeline(stt=stt, graph=graph)
    session.playback["prompt-1"] = {"started_at": 1000.0}  # never completed

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(450))

    assert calls == []  # rejected, as before
    tagged = [u for u in graph.updates if "pending_action" in u]
    assert tagged, "the re-read must re-tag the proposal"
    retagged = tagged[-1]["pending_action"]["prompt_turn_id"]
    assert retagged == pipeline.speaking_turn.turn_id
    assert retagged != "prompt-1"
    assert retagged not in session.playback  # nothing acked it yet -> still gated


# ------------------------------------------------- playback completion


async def test_playback_complete_clears_speaking():
    """`speaking` is set when audio is shipped, but shipping is not
    playing -- the client's completion ack is the only thing that can
    clear it."""
    stt = FakeSTT([_result("hi"), _result("hi")])
    pipeline, _, _, _, _, _ = build_pipeline(stt=stt, graph=FakeGraph())

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    assert pipeline.speaking is True
    pipeline.on_playback_complete(pipeline.speaking_turn.turn_id)
    assert pipeline.speaking is False


async def test_stale_playback_ack_does_not_reopen_the_barge_in_window():
    stt = FakeSTT([_result("hi"), _result("hi")])
    pipeline, _, _, _, _, _ = build_pipeline(stt=stt, graph=FakeGraph())

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    pipeline.on_playback_complete("some-older-turn")
    assert pipeline.speaking is True


async def test_speech_after_playback_completed_is_a_new_turn_not_a_barge_in():
    """The regression: without the completion ack clearing `speaking`,
    every utterance after the first response was read as a barge-in --
    cancelling the turn, truncating its history to nothing, and telling
    the client to drop the queue (which then suppressed the very ack that
    would have cleared the flag)."""
    stt = FakeSTT([_result("hi"), _result("hi"), _result("next"), _result("next")])
    full = "Here are the available slots."
    graph = FakeGraph({"messages": [AIMessage(content=full, id="ai-3")]})
    pipeline, ws, session, graph, _, calls = build_pipeline(
        stt=stt, graph=graph, stream_text=full, turn_result={"final_response_text": full}
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    turn_id = pipeline.speaking_turn.turn_id
    session.playback[turn_id] = {"chars_played": len(full), "completed_at": 1000.0}
    pipeline.on_playback_complete(turn_id)

    await feed(pipeline, [FRAME] * _ms(400))  # user takes their turn

    assert ws.frames("cancelled") == [], "a normal reply is not a barge-in"
    assert [u for u in graph.updates if "messages" in u] == [], "history untouched"
    assert TRUNCATION_MARK not in "".join(
        m.content for u in graph.updates for m in u.get("messages", [])
    )


# ---------------------------------------------------------- turn traces


async def test_continuous_voice_turn_produces_one_trace():
    """The gap this closed: the primary voice path emitted no TurnTrace
    at all -- only the separate `turn_metrics` log line."""
    stt = FakeSTT([_result("what are your hours"), _result("what are your hours")])
    recorder = FakeRecorder()
    pipeline, _, _, _, _, _ = build_pipeline(
        stt=stt,
        graph=FakeGraph(),
        turn_result={"final_response_text": "Nine to five.", "route": "faq"},
        recorder=recorder,
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    assert len(recorder.persisted) == 1
    collector, trace, voice = recorder.persisted[0]
    assert trace.session_id == "th-voice"
    assert trace.turn_idx == 0
    assert collector.modality == "voice"
    assert collector.stt_text == "what are your hours"
    assert collector.stt_confidence == 0.9
    assert trace.stt_ms >= 0
    # the VAD/TTFA numbers ride along as an extra
    assert voice["endpoint_reason"]
    assert voice["audio_duration_ms"] > 0


async def test_turn_idx_advances_across_turns():
    stt = FakeSTT([_result("one")] * 6)
    recorder = FakeRecorder()
    pipeline, _, _, _, _, _ = build_pipeline(
        stt=stt, graph=FakeGraph(), recorder=recorder
    )

    for _ in range(2):
        await feed(pipeline, [FRAME] * _ms(400))
        await feed(pipeline, [SILENT] * _ms(950))

    assert [t.turn_idx for _, t, _ in recorder.persisted] == [0, 1]


async def test_tts_time_lands_on_the_trace():
    stt = FakeSTT([_result("hi"), _result("hi")])
    recorder = FakeRecorder()
    pipeline, _, _, _, _, _ = build_pipeline(
        stt=stt,
        graph=FakeGraph(),
        turn_result={"final_response_text": "Hello there."},
        recorder=recorder,
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    _, trace, _ = recorder.persisted[0]
    assert trace.tts_ms > 0, "streamed sentence TTS must accumulate onto the turn"


async def test_rejected_hallucination_still_produces_a_trace():
    """The guard firing and the agent never running is exactly what an
    operator opens the viewer to see."""
    stt = FakeSTT([_result("Thank you.", quality="hallucination")] * 3)
    recorder = FakeRecorder()
    pipeline, _, _, _, _, calls = build_pipeline(
        stt=stt, graph=FakeGraph(), recorder=recorder
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    assert calls == [], "rejected audio must not wake the agent"
    assert len(recorder.persisted) == 1
    collector, trace, _ = recorder.persisted[0]
    assert trace.outcome == "clarify"
    assert collector.extras["reject_reason"] == "hallucination"


async def test_stt_failure_produces_a_fallback_trace():
    class BrokenSTT(FakeSTT):
        async def transcribe(self, *args, **kwargs):
            raise RuntimeError("stt down")

    recorder = FakeRecorder()
    pipeline, _, _, _, _, _ = build_pipeline(
        stt=BrokenSTT([_result("x")]), graph=FakeGraph(), recorder=recorder
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    _, trace, _ = recorder.persisted[0]
    assert trace.outcome == "fallback"


async def test_barge_in_amends_the_already_written_turn():
    """Generation finishes well before playback, so the barged-into turn
    is normally already retired and its record already stored -- the flag
    has to arrive as an amend, not a collector mutation."""
    stt = FakeSTT([_result("hi"), _result("hi"), _result("stop"), _result("stop")])
    full = "Here are the available slots."
    graph = FakeGraph({"messages": [AIMessage(content=full, id="ai-1")]})
    recorder = FakeRecorder()
    pipeline, _, session, _, _, _ = build_pipeline(
        stt=stt,
        graph=graph,
        stream_text=full,
        turn_result={"final_response_text": full},
        recorder=recorder,
    )

    await feed(pipeline, [FRAME] * _ms(400))
    await feed(pipeline, [SILENT] * _ms(950))

    turn_id = pipeline.speaking_turn.turn_id
    session.playback[turn_id] = {"chars_played": 10}
    await feed(pipeline, [FRAME] * _ms(400))  # user speaks over the playback

    assert len(recorder.amended) == 1
    turn_idx, patch = recorder.amended[0]
    assert turn_idx == 0
    assert patch["barge_in"] is True
    assert patch["chars_heard"] == 10
    assert patch["chars_generated"] == len(full)
