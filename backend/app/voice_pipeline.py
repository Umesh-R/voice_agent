"""Continuous-voice turn pipeline: frames in, streamed audio out.

Wires together the pieces built for phases 4-9 and owns the turn state
machine for open-mic mode. The graph is never told any of this exists.

    audio_frame -> Segmenter (server-side VAD authority)
        SOFT endpoint -> interim transcription -> completeness check
            incomplete -> keep listening (reset nothing)
            complete   -> force the segment end now, don't wait for hard
        HARD endpoint -> re-transcribe the WHOLE utterance from onset
                         (fragments are discarded, never concatenated)
                      -> confirmation-safety gate (transport-side)
                      -> graph turn, tokens streamed to the client and
                         buffered into sentences for incremental TTS
    speech during playback -> server-confirmed barge-in -> cancel
        playback, then TTS, then the LLM stream -- and truncate history
        to what the user actually heard.

Barge-in and confirmation safety ship together on purpose: barge-in
without the confirmation gate is a correctness regression, because a
"yes" can then land before the readback has finished playing.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field

from langchain_core.messages import AIMessage

from app.audio.confirmation_safety import (
    ACCEPT,
    PlaybackRecord,
    evaluate_confirmation,
    is_confirmation_shaped,
)
from app.audio.endpointing import looks_incomplete
from app.audio.segmenter import Segmenter, SegmenterConfig, pcm_to_wav
from app.audio.sentence_stream import AudioChunk, SentenceBuffer
from app.audio.speech_text import sanitize_for_speech
from app.audio.stt_prompt import AWAITING_CONFIRMATION, agent_state_for, build_prompt
from app.config import settings
from app.observability import (
    build_turn_trace,
    emit_turn_trace,
    get_tracer,
    get_collector,
    record_extra,
    record_outcome,
    record_tts_ms,
    turn_collection,
)
from app.observability.metrics import (
    BARGE_IN,
    ENDPOINT_DECISION,
    HALLUCINATION_REJECT,
    TIME_TO_FIRST_AUDIO,
)
from app.streaming import token_stream

logger = logging.getLogger("voice_pipeline")
turn_metrics_logger = logging.getLogger("turn_metrics")

TRUNCATION_MARK = " —"


@dataclass
class TurnMetrics:
    """Per-turn record for the observability phase; one log line each."""

    turn_id: str
    audio_duration_ms: float = 0.0
    speech_duration_ms: float = 0.0
    vad_soft_endpoint_ms: float | None = None
    vad_hard_endpoint_ms: float | None = None
    endpoint_reason: str = ""
    stt_total_ms: float = 0.0
    stt_interim_ms: float = 0.0
    no_speech_prob: float | None = None
    avg_logprob: float | None = None
    compression_ratio: float | None = None
    llm_ttft_ms: float | None = None
    llm_total_ms: float = 0.0
    tts_first_chunk_ms: float | None = None
    tts_total_ms: float = 0.0
    tts_cache_hit: int = 0
    time_to_first_audio_ms: float | None = None
    barge_in: bool = False
    chars_generated: int = 0
    chars_heard: int = 0


@dataclass
class ActiveTurn:
    turn_id: str
    task: asyncio.Task | None = None
    sentences: SentenceBuffer = field(default_factory=SentenceBuffer)
    chunks: list[AudioChunk] = field(default_factory=list)
    tts_tasks: list[asyncio.Task] = field(default_factory=list)
    full_text: str = ""
    seq: int = 0
    metrics: TurnMetrics | None = None
    speech_ended_at: float = 0.0
    cancelled: bool = False
    # Stamped at the hard endpoint. Barge-in usually lands after this
    # turn's trace has already been written, so it needs the index to
    # amend the stored record rather than a collector to mutate.
    turn_idx: int | None = None


class VoicePipeline:
    def __init__(
        self,
        websocket,
        session,
        *,
        vad,
        stt_client,
        tts_client,
        graph,
        patient_id: str | None,
        user_timezone: str | None,
        run_turn,
        recorder=None,
    ):
        self.ws = websocket
        self.session = session
        self.stt = stt_client
        self.tts = tts_client
        self.graph = graph
        self.patient_id = patient_id
        self.user_timezone = user_timezone
        self._run_turn = run_turn  # invoke the graph; supplied by the transport
        # Turn-trace persistence, injected for the same reason run_turn
        # is: the pipeline must not reach for Redis itself, or every test
        # that builds one would open a real connection. None = no store.
        self._recorder = recorder
        self._local_turn_idx = 0  # fallback numbering when unrecorded
        self.segmenter = Segmenter(vad, SegmenterConfig())
        self.active: ActiveTurn | None = None
        self.speaking = False  # agent audio is playing
        # The turn whose audio the client is playing. Tracked separately
        # from `active` because generation finishes long before playback
        # does: `active` is retired as soon as the response is complete,
        # but the completion ack and any barge-in still land against this
        # one. Cleared by the ack or by a stop.
        self.speaking_turn: ActiveTurn | None = None
        self.utterance_started_at: float | None = None
        self._frames_seen = 0

    # ---------------------------------------------------------- frames

    async def feed_frame(self, pcm: bytes) -> None:
        self._frames_seen += 1
        was_speaking = self.segmenter.speaking()
        event = self.segmenter.feed(pcm)

        # Server-side VAD is the authority on turn boundaries: a client
        # barge_in hint never acts on its own.
        if not was_speaking and self.segmenter.speaking():
            self.utterance_started_at = time.time()
            if self.speaking:
                await self._barge_in()

        if event is None:
            return
        if event.kind == "SOFT":
            await self._on_soft_endpoint(event)
        else:
            await self._on_hard_endpoint(event)

    async def _agent_state(self) -> tuple[str, dict]:
        """Coarse STT-facing state derived from the checkpointed booking
        context (nothing about audio ever enters the graph)."""
        try:
            snapshot = await self.graph.aget_state(
                {"configurable": {"thread_id": self.session.thread_id}}
            )
            values = snapshot.values if snapshot else {}
        except Exception:
            values = {}
        ctx = values.get("booking_context") or {}
        last_text = values.get("final_response_text") or ""
        return agent_state_for(ctx, last_text), values

    # ------------------------------------------------------ endpointing

    async def _on_soft_endpoint(self, event) -> None:
        """One transcription pass on a *copy* of the buffer: display it,
        judge completeness, and either end the turn early or keep
        listening. The interim transcript is disposable by design."""
        agent_state, _ = await self._agent_state()
        start = time.perf_counter()
        try:
            interim = await self.stt.transcribe(
                pcm_to_wav(event.audio),
                prompt=build_prompt(agent_state),
                segmented=True,
                suffix=".wav",
            )
        except Exception:
            logger.exception("interim transcription failed; waiting for hard endpoint")
            return
        elapsed_ms = (time.perf_counter() - start) * 1000

        incomplete = looks_incomplete(interim.text, agent_state)
        ENDPOINT_DECISION.labels(
            verdict="incomplete" if incomplete else "complete", agent_state=agent_state
        ).inc()
        logger.info(
            "soft endpoint: agent_state=%s verdict=%s interim=%r (%.0f ms)",
            agent_state,
            "incomplete" if incomplete else "complete",
            interim.text,
            elapsed_ms,
        )

        turn_id = self._pending_turn_id()
        await self.ws.send_json(
            {"type": "transcript_interim", "turn_id": turn_id, "text": interim.text}
        )

        if incomplete:
            return  # keep listening; the segment continues untouched

        forced = self.segmenter.force_end()
        if forced is not None:
            await self._on_hard_endpoint(forced, soft_ms=elapsed_ms)

    async def _next_turn_idx(self) -> int:
        if self._recorder is None:
            idx = self._local_turn_idx
            self._local_turn_idx += 1
            return idx
        return await self._recorder.next_turn_idx()

    async def _on_hard_endpoint(self, event, soft_ms: float | None = None) -> None:
        """Re-transcribe the whole utterance from onset in one clean pass.
        Fragments transcribed in isolation lose the context that makes
        them interpretable ("the sixteenth actually") and mangle boundary
        words, so interim results are discarded, never concatenated.

        This is also the continuous-voice turn boundary: the collector is
        opened here so STT, the confirmation gate, the graph run and the
        streamed TTS all record into one turn. Every exit below -- STT
        failure, a rejected hallucination, a rejected confirmation, or a
        completed turn -- leaves through the `finally` and produces a
        trace. An utterance that never woke the agent is exactly what you
        open the trace viewer to see.

        The graph runs inside a task created by `_start_turn`; asyncio
        copies the current context into a new task, so that task sees
        this same collector and mutates it in place (the assumption the
        token sink in app/streaming.py already relies on).
        """
        self.speech_ended_at = time.time()
        turn_id = self._pending_turn_id()
        turn_idx = await self._next_turn_idx()
        if self.active is not None:
            self.active.turn_idx = turn_idx
        with turn_collection(
            self.session.thread_id, turn_idx, turn_id, "voice"
        ) as collector:
            started = time.perf_counter()
            try:
                await self._transcribe_and_run(event, soft_ms, turn_id)
            finally:
                total_ms = (time.perf_counter() - started) * 1000
                trace = build_turn_trace(collector, total_ms)
                emit_turn_trace(trace)
                if self._recorder is not None:
                    await self._recorder.persist(
                        collector, trace, voice=collector.extras.get("voice")
                    )

    async def _transcribe_and_run(self, event, soft_ms, turn_id: str) -> None:
        metrics = TurnMetrics(turn_id=turn_id)
        try:
            await self._transcribe_and_run_inner(event, soft_ms, turn_id, metrics)
        finally:
            # The VAD/TTFA/barge-in numbers ride along on the trace as an
            # extra rather than widening TurnTrace's wire shape. The
            # `turn_metrics` log line that _emit_metrics writes is
            # untouched -- scripts/stt_latency_report.py parses it.
            record_extra(voice=asdict(metrics))

    async def _transcribe_and_run_inner(
        self, event, soft_ms, turn_id: str, metrics: TurnMetrics
    ) -> None:
        metrics.audio_duration_ms = len(event.audio) / 32.0  # 16k int16 -> ms
        metrics.speech_duration_ms = metrics.audio_duration_ms
        metrics.endpoint_reason = event.reason
        metrics.vad_soft_endpoint_ms = soft_ms
        agent_state, values = await self._agent_state()

        await self.ws.send_json({"type": "state", "value": "THINKING"})
        start = time.perf_counter()
        try:
            final = await self.stt.transcribe(
                pcm_to_wav(event.audio),
                prompt=build_prompt(agent_state),
                segmented=True,
                suffix=".wav",
            )
        except Exception:
            logger.exception("transcription failed")
            metrics.stt_total_ms = (time.perf_counter() - start) * 1000
            record_outcome("fallback")
            record_extra(stt_failed=True)
            await self.ws.send_json(
                {"type": "error", "code": "stt_failed", "message": "Sorry, I couldn't hear that."}
            )
            await self.ws.send_json({"type": "state", "value": "IDLE"})
            self._retire(self.active)
            return
        metrics.stt_total_ms = (time.perf_counter() - start) * 1000
        metrics.no_speech_prob = final.metrics.get("no_speech_prob")
        metrics.avg_logprob = final.metrics.get("avg_logprob")
        metrics.compression_ratio = final.metrics.get("compression_ratio")
        collector = get_collector()
        if collector is not None:
            collector.stt_ms = metrics.stt_total_ms
            collector.stt_text = final.text
            collector.stt_confidence = final.confidence

        if final.quality == "hallucination" or not final.text.strip():
            # Rejected audio must not wake the agent at all.
            HALLUCINATION_REJECT.labels(quality=final.quality).inc()
            logger.info(
                "utterance rejected (quality=%s, no_speech=%s) -- agent not invoked",
                final.quality,
                metrics.no_speech_prob,
            )
            # Still traced: "the guard fired and the agent never ran" is
            # a thing an operator needs to be able to see. The specific
            # reason goes in extras, never into a metric label.
            record_outcome("clarify")
            record_extra(reject_reason=final.quality or "empty")
            await self.ws.send_json({"type": "state", "value": "IDLE"})
            self._retire(self.active)
            return

        await self.ws.send_json(
            {
                "type": "transcript_final",
                "turn_id": turn_id,
                "text": final.text,
                "confidence": final.confidence,
            }
        )

        # ---- Phase 9 gate: is this utterance allowed to answer the
        # pending proposal at all? Rejected confirmations never reach the
        # graph, so no state can move.
        pending = values.get("pending_action")
        if (
            pending
            and agent_state == AWAITING_CONFIRMATION
            and is_confirmation_shaped(final.text)
        ):
            verdict = evaluate_confirmation(
                utterance=final.text,
                utterance_started_at=self.utterance_started_at or time.time(),
                confidence=final.confidence,
                playback=self._playback_for(pending.get("prompt_turn_id")),
            )
            if verdict.action != ACCEPT:
                logger.warning(
                    "confirmation rejected (%s): %s", verdict.action, verdict.reason
                )
                record_outcome("clarify")
                record_extra(
                    confirmation_rejected=verdict.action, confirmation_reason=verdict.reason
                )
                await self._stop_playback(turn_id, reason="confirmation_reprompt")
                await self._reprompt(turn_id, verdict.reprompt_text, pending)
                return

        await self._start_turn(turn_id, final, metrics, pending)

    def _pending_turn_id(self) -> str:
        if self.active is None or self.active.cancelled:
            self.active = ActiveTurn(turn_id=str(uuid.uuid4()))
        return self.active.turn_id

    def _retire(self, turn: ActiveTurn | None) -> None:
        """Drop a finished turn so the next utterance allocates a fresh one.

        An ActiveTurn accumulates per-turn state -- `full_text`, the
        sentence buffer, shipped chunks, the chunk sequence. Reusing one
        across turns is not merely untidy: `_run_streamed_turn` decides
        whether a response still needs speaking by testing `full_text`,
        so a carried-over turn looks like it already streamed and every
        response after the first goes out silently. It also pins one
        turn_id for the whole session, which collapses the client's
        playback acks (and therefore barge-in truncation) onto one entry.
        """
        if turn is None or self.active is turn:
            self.active = None

    def _playback_for(self, prompt_turn_id: str | None) -> PlaybackRecord | None:
        if not prompt_turn_id:
            return None
        ack = self.session.playback.get(prompt_turn_id)
        if not ack:
            return None
        return PlaybackRecord(
            turn_id=prompt_turn_id,
            started_at=ack.get("started_at"),
            completed_at=ack.get("completed_at"),
            chars_played=ack.get("chars_played", 0),
        )

    async def _reprompt(self, turn_id: str, notice: str, pending: dict) -> None:
        """Re-read the proposal in full. The proposal itself is untouched:
        the user still has to answer it, and the idempotency key still
        derives from the proposal, not from any utterance."""
        text = f"{notice} {pending.get('readback', '')}".strip()
        await self.ws.send_json({"type": "token", "turn_id": turn_id, "text": text})
        await self._speak(turn_id, text, char_start=0)
        # The proposal now lives on *this* turn's audio, so the gate must
        # require this playback to finish. Leaving the old prompt turn
        # tagged would judge the next answer against a readback the user
        # was no longer listening to -- and since that one already
        # completed, a "yes" spoken over the re-read would sail through.
        await self._tag_proposal_prompt({"pending_action": pending}, turn_id)
        await self.ws.send_json({"type": "turn_complete", "turn_id": turn_id, "text": text})
        await self.ws.send_json({"type": "state", "value": "IDLE"})
        self._retire(self.active)

    # ----------------------------------------------------------- turn

    async def _start_turn(self, turn_id, transcription, metrics, pending) -> None:
        turn = self.active or ActiveTurn(turn_id=turn_id)
        turn.turn_id = turn_id
        turn.metrics = metrics
        turn.speech_ended_at = self.speech_ended_at
        turn.cancelled = False
        self.active = turn

        turn.task = asyncio.create_task(
            self._run_streamed_turn(turn, transcription, pending)
        )
        try:
            await turn.task
        except asyncio.CancelledError:
            logger.info("turn %s cancelled", turn_id)
        finally:
            # Whether it finished, failed or was barged into, this turn is
            # over -- see _retire(). Barge-in holds its own reference, so
            # truncation still runs against the right turn.
            self._retire(turn)

    async def _run_streamed_turn(self, turn, transcription, pending) -> None:
        llm_start = time.perf_counter()

        async def sink(delta: str) -> None:
            if turn.cancelled:
                return
            if turn.metrics and turn.metrics.llm_ttft_ms is None:
                turn.metrics.llm_ttft_ms = (time.perf_counter() - llm_start) * 1000
            turn.full_text += delta
            await self.ws.send_json(
                {"type": "token", "turn_id": turn.turn_id, "text": delta}
            )
            for span in turn.sentences.feed(delta):
                await self._speak(turn.turn_id, span.text, span.char_start, turn=turn)

        playback_meta = {}
        if pending:
            ack = self.session.playback.get(pending.get("prompt_turn_id")) or {}
            playback_meta = {
                "completed_at": ack.get("completed_at"),
                "utterance_started_at": self.utterance_started_at,
            }

        with token_stream(sink):
            result = await self._run_turn(
                utterance=transcription.text,
                turn_id=turn.turn_id,
                modality="voice",
                input_confidence=transcription.confidence,
                prompt_playback=playback_meta,
            )
        if result is None or turn.cancelled:
            return

        final_text = result.get("final_response_text") or ""
        if turn.metrics:
            turn.metrics.llm_total_ms = (time.perf_counter() - llm_start) * 1000
            turn.metrics.chars_generated = len(final_text)

        # Responses that never streamed (cache hits, canned control
        # replies, confirmation readbacks) still need speaking.
        if not turn.full_text:
            turn.full_text = final_text
            await self.ws.send_json(
                {"type": "token", "turn_id": turn.turn_id, "text": final_text}
            )
            await self._speak(turn.turn_id, final_text, 0, turn=turn)
        else:
            for span in turn.sentences.flush():
                await self._speak(turn.turn_id, span.text, span.char_start, turn=turn)

        # Remember which prompt turn a proposal was read back on, so the
        # confirmation gate can require *that* playback to have finished.
        if result.get("pending_action"):
            await self._tag_proposal_prompt(result, turn.turn_id)

        await self.ws.send_json(
            {"type": "turn_complete", "turn_id": turn.turn_id, "text": final_text}
        )
        await self.ws.send_json({"type": "state", "value": "IDLE"})
        self._emit_metrics(turn, route=result.get("route"))

    def _emit_metrics(self, turn: ActiveTurn, route: str | None = None) -> None:
        """One structured record per turn, keyed on turn_id -- the input to
        the latency-vs-duration analysis (scripts/stt_latency_report.py)."""
        if turn.metrics is None:
            return
        if not turn.metrics.chars_heard:
            turn.metrics.chars_heard = self._heard_chars(turn)
        record = asdict(turn.metrics)
        record["modality"] = "voice"
        record["route"] = route
        record["thread_id"] = self.session.thread_id
        record["tts_cache_hit"] = turn.metrics.tts_cache_hit
        turn_metrics_logger.info(json.dumps(record, default=str))

    async def _tag_proposal_prompt(self, result: dict, turn_id: str) -> None:
        pending = dict(result["pending_action"])
        pending["prompt_turn_id"] = turn_id
        try:
            await self.graph.aupdate_state(
                {"configurable": {"thread_id": self.session.thread_id}},
                {"pending_action": pending},
            )
        except Exception:
            logger.exception("could not tag proposal with prompt turn id")

    # ------------------------------------------------------------ tts

    async def _speak(self, turn_id: str, text: str, char_start: int, turn=None) -> None:
        """Synthesize one sentence and ship it with its character range --
        the range is what makes history truncation possible after a
        barge-in."""
        speakable = sanitize_for_speech(text)
        if not speakable:
            return
        turn = turn or self.active
        if turn is None or turn.cancelled:
            return

        self.speaking = True
        self.speaking_turn = turn
        await self.ws.send_json({"type": "state", "value": "SPEAKING"})
        start = time.perf_counter()
        try:
            audio = await self.tts.synthesize(speakable)
        except Exception:
            logger.exception("TTS failed for turn %s -- continuing text-only", turn_id)
            return
        if turn.cancelled:
            return

        elapsed_ms = (time.perf_counter() - start) * 1000
        # Streaming mode synthesizes per sentence, so the turn's tts_ms is
        # the sum across sentences. Without this the trace's tts segment
        # is empty on the continuous path.
        record_tts_ms(elapsed_ms)
        if turn.metrics:
            if turn.metrics.tts_first_chunk_ms is None:
                turn.metrics.tts_first_chunk_ms = elapsed_ms
                if turn.speech_ended_at:
                    ttfa = (time.time() - turn.speech_ended_at) * 1000
                    turn.metrics.time_to_first_audio_ms = ttfa
                    TIME_TO_FIRST_AUDIO.labels(modality="voice").observe(ttfa / 1000)
            turn.metrics.tts_total_ms += elapsed_ms

        chunk = AudioChunk(
            turn_id=turn_id,
            seq=turn.seq,
            text=text,
            char_start=char_start,
            char_end=char_start + len(text),
            pcm=audio,
        )
        turn.seq += 1
        turn.chunks.append(chunk)
        await self.ws.send_json(
            {
                "type": "audio_chunk",
                "turn_id": chunk.turn_id,
                "seq": chunk.seq,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                # `pcm` per protocol; carries whatever the TTS service
                # emits (MP3 with edge-tts, PCM with Piper) -- `codec`
                # tells the client which.
                "codec": "mp3",
                "pcm": base64.b64encode(audio).decode(),
            }
        )

    # -------------------------------------------------------- barge-in

    async def _barge_in(self) -> None:
        """Confirmed by the server's own VAD. Cancel all three stages in
        order, then truncate history to what was actually heard.

        The target is the turn whose audio is *playing*, which is usually
        already retired from `active` -- generation finishes well before
        playback does, and barging in on a fully-generated response is the
        common case, not the exception.
        """
        turn = self.speaking_turn or self.active
        if turn is None or turn.cancelled:
            return
        turn.cancelled = True
        turn.metrics and setattr(turn.metrics, "barge_in", True)
        BARGE_IN.inc()
        logger.info("barge-in confirmed for turn %s", turn.turn_id)

        # 1. client playback
        await self._stop_playback(turn.turn_id, reason="barge_in")
        # 2. TTS synthesis (in-flight + queued)
        for task in turn.tts_tasks:
            task.cancel()
        turn.tts_tasks.clear()
        # 3. LLM stream
        if turn.task is not None and not turn.task.done():
            turn.task.cancel()

        await self._truncate_history(turn)
        self._emit_metrics(turn, route="barge_in")
        # This usually runs long after the turn's trace was written --
        # generation finishes well before playback, so the barged-into
        # turn is normally already retired -- and it runs from
        # feed_frame's stack, where the turn's collector is not the
        # active one. Hence an amend against the stored record rather
        # than a collector mutation. It no-ops if the turn was never
        # stored, so it is safe to call unconditionally.
        if self._recorder is not None and turn.metrics is not None:
            await self._recorder.amend(
                turn.turn_idx,
                {
                    "barge_in": True,
                    "chars_heard": turn.metrics.chars_heard,
                    "chars_generated": turn.metrics.chars_generated,
                },
            )

    async def _stop_playback(self, turn_id: str, reason: str) -> None:
        self.speaking = False
        self.speaking_turn = None
        await self.ws.send_json(
            {"type": "cancelled", "turn_id": turn_id, "reason": reason}
        )

    def on_playback_complete(self, turn_id: str) -> None:
        """The client finished playing a turn's audio.

        This is the *only* signal that the agent stopped speaking on a
        normal turn -- `_speak` sets `speaking` when audio is shipped, but
        shipping is not playing, and the server has no other way to know
        the sound stopped. Without this the flag stays True for the rest
        of the session and every following utterance is misread as a
        barge-in: the turn is cancelled, its history truncated to nothing,
        and the client is told to drop the queue -- which then suppresses
        the very `playback_complete` that would have cleared the flag.

        Stale acks for an older turn are ignored, so an ack arriving after
        the next response already started speaking cannot silently reopen
        the barge-in window. The match is against `speaking_turn`, not
        `active`: the turn is retired the moment the server finishes
        generating it, which is normally *before* its audio has finished
        playing.
        """
        if self.speaking_turn is None or self.speaking_turn.turn_id != turn_id:
            return
        self.speaking = False
        self.speaking_turn = None

    async def _truncate_history(self, turn: ActiveTurn) -> None:
        """Truncate the assistant message to what the user actually heard.

        Without this the agent believes it said things the user never
        heard; in a booking flow that means believing it read back details
        it did not, and the divergence compounds silently.
        """
        heard = self._heard_chars(turn)
        if turn.metrics:
            turn.metrics.chars_heard = heard
        full = turn.full_text
        if not full:
            return
        truncated = full[:heard]
        if heard < len(full):
            truncated += TRUNCATION_MARK

        try:
            config = {"configurable": {"thread_id": self.session.thread_id}}
            snapshot = await self.graph.aget_state(config)
            messages = (snapshot.values if snapshot else {}).get("messages") or []
            last_ai = next(
                (m for m in reversed(messages) if isinstance(m, AIMessage) and m.content),
                None,
            )
            if last_ai is None:
                return
            # add_messages replaces by id, so re-emitting the same id
            # rewrites that message in the checkpoint.
            await self.graph.aupdate_state(
                config, {"messages": [AIMessage(content=truncated, id=last_ai.id)]}
            )
            logger.info(
                "history truncated for turn %s: %d/%d chars heard",
                turn.turn_id,
                heard,
                len(full),
            )
        except Exception:
            logger.exception("history truncation failed for turn %s", turn.turn_id)

    def _heard_chars(self, turn: ActiveTurn) -> int:
        """Highest char_end the client acknowledged playing. Falls back to
        the last fully-shipped chunk when progress acks are absent."""
        ack = self.session.playback.get(turn.turn_id) or {}
        played = int(ack.get("chars_played") or 0)
        if played:
            return min(played, len(turn.full_text))
        if ack.get("completed_at") and turn.chunks:
            return turn.chunks[-1].char_end
        return 0
