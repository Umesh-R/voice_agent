"""Bidirectional session transport: /ws/session/{thread_id}.

The Phase 2 protocol of the chatbot conversion. Text is the base path:
`text_input` -> graph (modality="text") -> `token` stream ->
`turn_complete` (carrying the authoritative final text, post-finalizer).
Voice arrives today as a legacy binary push-to-talk blob -- a documented
bridge until Phase 4 replaces it with `audio_frame` streaming + VAD;
`audio_frame` messages are validated and rate-limited now but their
payload is discarded.

Server owns all turn state. Turns are processed inline off the receive
loop, which enforces "max 1 concurrent turn per session" structurally --
a second turn physically cannot start while one runs. Reconnects with
the same thread_id rehydrate history from the Redis checkpointer;
in-flight turns are abandoned, not resumed.

Session limits (config-driven): idle timeout and max session duration
close cleanly with a `turn_complete` and an app close code; excess audio
frames are dropped and logged, never fatal. Malformed input earns an
`error` frame, not a disconnect.

Playback acks (`playback_started/progress/complete`) and advisory
`barge_in` are recorded per turn now so Phases 8-9 (barge-in, confirmation
safety) have their plumbing; nothing acts on them yet.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from fastapi import WebSocket, WebSocketDisconnect

from app.agent.graph import get_compiled_graph
from app.audio.segmenter import load_silero_vad
from app.audio.speech_text import sanitize_for_speech
from app.audio.stt_client import STTClient
from app.audio.tts_client import TTSClient
from app.config import settings
from app.observability import build_turn_trace, emit_turn_trace, get_tracer, turn_collection
from app.observability.trace_sink import TurnTraceRecorder, persist_turn_trace
from app.observability.metrics import ACTIVE_WS_SESSIONS
from app.services.redis_client import get_redis
from app.services.session_replay import SessionReplayStore
from app.streaming import token_stream

logger = logging.getLogger("session_ws")

_stt_client = STTClient()

CLOSE_IDLE_TIMEOUT = 4001
CLOSE_SESSION_LIMIT = 4002
CLOSE_DRAINING = 4003

_AUDIO_FRAME_BYTES = 1024  # 512 samples * int16, mono, 16 kHz (32 ms)

# Flipped by the SIGTERM handler: new sessions are refused while existing
# ones drain, so a rolling deploy never cuts a conversation mid-turn.
_draining = False


def request_drain() -> None:
    global _draining
    _draining = True


def is_draining() -> bool:
    return _draining


@dataclass
class SessionState:
    thread_id: str
    started: float = field(default_factory=time.monotonic)
    mode: str = "text"  # advisory session default; each turn sets its own modality
    frame_times: deque = field(default_factory=deque)
    dropped_frames: int = 0
    playback: dict[str, dict] = field(default_factory=dict)  # turn_id -> ack state
    pipeline: object | None = None  # lazily built VoicePipeline


def _build_pipeline(websocket, session, patient_id, user_timezone, tts_client):
    """Continuous-voice pipeline, built on the first audio frame so
    text-only sessions never load a VAD model."""
    from app.voice_pipeline import VoicePipeline

    async def run_turn(*, utterance, turn_id, modality, input_confidence, prompt_playback):
        return await _invoke_graph(
            websocket, session, patient_id, utterance, turn_id, user_timezone,
            modality, input_confidence, prompt_playback,
        )

    return VoicePipeline(
        websocket,
        session,
        vad=load_silero_vad(),
        stt_client=_stt_client,
        tts_client=tts_client,
        graph=get_compiled_graph(),
        patient_id=patient_id,
        user_timezone=user_timezone,
        run_turn=run_turn,
        recorder=TurnTraceRecorder(get_redis(), session.thread_id, patient_id),
    )


async def handle_session(websocket: WebSocket, thread_id: str) -> None:
    if _draining:
        # Graceful shutdown: stop accepting new sessions, let in-flight
        # turns finish (see request_drain()).
        await websocket.close(code=CLOSE_DRAINING)
        return

    await websocket.accept()
    patient_id = websocket.query_params.get("patient_id")
    user_timezone = websocket.query_params.get("tz")
    session = SessionState(thread_id=thread_id)
    tts_client = TTSClient(get_redis())
    ACTIVE_WS_SESSIONS.inc()

    await websocket.send_json({"type": "state", "value": "IDLE"})

    try:
        while True:
            elapsed = time.monotonic() - session.started
            remaining = settings.ws_max_session_seconds - elapsed
            if remaining <= 0:
                await _close(websocket, CLOSE_SESSION_LIMIT)
                return
            timeout = min(settings.ws_idle_timeout_seconds, remaining)
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=timeout)
            except asyncio.TimeoutError:
                code = (
                    CLOSE_IDLE_TIMEOUT
                    if settings.ws_idle_timeout_seconds <= remaining
                    else CLOSE_SESSION_LIMIT
                )
                await _close(websocket, code)
                return

            if message.get("type") == "websocket.disconnect":
                return

            if message.get("bytes") is not None:
                # Legacy push-to-talk voice blob -- Phase 4 bridge.
                await _voice_blob_turn(
                    websocket, session, patient_id, message["bytes"], tts_client, user_timezone
                )
                continue

            frame = _parse_frame(message.get("text"))
            if frame is None:
                await _error(websocket, "bad_message", "frames must be JSON objects with a type")
                continue
            await _dispatch(websocket, session, frame, patient_id, user_timezone, tts_client)

    except WebSocketDisconnect:
        logger.info("session %s disconnected", thread_id)
    finally:
        ACTIVE_WS_SESSIONS.dec()


def _parse_frame(raw: str | None) -> dict | None:
    if not raw:
        return None
    try:
        frame = json.loads(raw)
    except ValueError:
        return None
    return frame if isinstance(frame, dict) and isinstance(frame.get("type"), str) else None


async def _dispatch(
    websocket: WebSocket,
    session: SessionState,
    frame: dict,
    patient_id: str | None,
    user_timezone: str | None,
    tts_client: TTSClient,
) -> None:
    kind = frame["type"]

    if kind == "text_input":
        text = (frame.get("text") or "").strip()
        if not text:
            await _error(websocket, "empty_text", "text_input requires non-empty text")
            return
        turn_id = frame.get("turn_id") or str(uuid.uuid4())
        await _text_turn(websocket, session, patient_id, text, turn_id, user_timezone)
        return

    if kind == "audio_frame":
        await _accept_audio_frame(
            websocket, session, frame, patient_id, user_timezone, tts_client
        )
        return

    if kind == "mode_change":
        mode = frame.get("mode")
        if mode not in ("text", "voice"):
            await _error(websocket, "bad_mode", "mode must be 'text' or 'voice'")
            return
        session.mode = mode
        await websocket.send_json({"type": "state", "value": "IDLE"})
        return

    if kind in ("playback_started", "playback_progress", "playback_complete"):
        turn_id = frame.get("turn_id")
        if not turn_id:
            await _error(websocket, "missing_turn_id", f"{kind} requires turn_id")
            return
        ack = session.playback.setdefault(turn_id, {})
        if kind == "playback_started":
            ack["started_at"] = time.time()
        elif kind == "playback_progress":
            ack["chars_played"] = int(frame.get("chars_played") or 0)
        else:
            ack["completed_at"] = time.time()
            # The pipeline can only learn that the sound stopped from
            # here; without it `speaking` never clears and every later
            # utterance is mistaken for a barge-in.
            if session.pipeline is not None:
                session.pipeline.on_playback_complete(turn_id)
        return

    if kind == "barge_in":
        # Advisory only: a latency hint, never authority. The server acts
        # on its own VAD confirming speech onset (voice_pipeline).
        logger.info(
            "session %s: advisory barge_in for turn %s",
            session.thread_id,
            frame.get("turn_id"),
        )
        return

    await _error(websocket, "unknown_type", f"unknown message type {kind!r}")


async def _accept_audio_frame(
    websocket: WebSocket,
    session: SessionState,
    frame: dict,
    patient_id: str | None,
    user_timezone: str | None,
    tts_client: TTSClient,
) -> None:
    now = time.monotonic()
    window = session.frame_times
    window.append(now)
    while window and now - window[0] > 1.0:
        window.popleft()
    if len(window) > settings.ws_max_audio_frames_per_second:
        session.dropped_frames += 1
        if session.dropped_frames % 100 == 1:
            logger.warning(
                "session %s: dropping excess audio frames (%d dropped so far)",
                session.thread_id,
                session.dropped_frames,
            )
        return

    try:
        pcm = base64.b64decode(frame.get("pcm") or "", validate=True)
    except Exception:
        await _error(websocket, "bad_frame", "audio_frame pcm must be valid base64")
        return
    if len(pcm) != _AUDIO_FRAME_BYTES:
        await _error(
            websocket,
            "bad_frame_size",
            f"audio_frame must be exactly {_AUDIO_FRAME_BYTES} bytes "
            "(512 samples, int16, mono, 16 kHz)",
        )
        return

    if session.pipeline is None:
        try:
            session.pipeline = _build_pipeline(
                websocket, session, patient_id, user_timezone, tts_client
            )
        except Exception:
            logger.exception("session %s: VAD unavailable, dropping audio", session.thread_id)
            await _error(
                websocket, "vad_unavailable", "Voice input is unavailable; please type instead."
            )
            return
    await session.pipeline.feed_frame(pcm)


async def _error(websocket: WebSocket, code: str, message: str) -> None:
    await websocket.send_json({"type": "error", "code": code, "message": message})


async def _close(websocket: WebSocket, code: int) -> None:
    try:
        await websocket.send_json({"type": "turn_complete", "turn_id": None})
        await websocket.close(code=code)
    except Exception:  # already gone
        pass


async def _text_turn(
    websocket: WebSocket,
    session: SessionState,
    patient_id: str | None,
    text: str,
    turn_id: str,
    user_timezone: str | None,
) -> None:
    replay = SessionReplayStore(get_redis())
    turn_idx = await replay.next_turn_idx(session.thread_id)

    with turn_collection(session.thread_id, turn_idx, turn_id, "text") as collector:
        with get_tracer().start_as_current_span("turn") as span:
            span.set_attribute("session_id", session.thread_id)
            span.set_attribute("turn_idx", turn_idx)
            span.set_attribute("turn_id", turn_id)
            start = time.perf_counter()
            try:
                collector.stt_text = text
                await websocket.send_json({"type": "state", "value": "THINKING"})
                result = await _invoke_graph(
                    websocket, session, patient_id, text, turn_id, user_timezone, "text", None
                )
                if result is None:
                    return
                final_text = result.get("final_response_text") or "Sorry, something went wrong."
                await _finish_turn(websocket, session, turn_id, final_text, result)
                if settings.session_replay_enabled:
                    await replay.append(
                        session.thread_id, turn_idx, b"", text,
                        {
                            "route": result.get("route"),
                            "booking_context": result.get("booking_context") or {},
                            "final_response_text": final_text,
                        },
                    )
            finally:
                total_ms = (time.perf_counter() - start) * 1000
                trace = build_turn_trace(collector, total_ms)
                emit_turn_trace(trace)
                await persist_turn_trace(
                    get_redis(), collector, trace, patient_id=patient_id
                )
                span.set_attribute("route", trace.route)
                span.set_attribute("outcome", trace.outcome)


async def _voice_blob_turn(
    websocket: WebSocket,
    session: SessionState,
    patient_id: str | None,
    audio_bytes: bytes,
    tts_client: TTSClient,
    user_timezone: str | None,
) -> None:
    """Legacy push-to-talk bridge: one binary message = one utterance.
    Replaced by audio_frame streaming + VAD in Phase 4."""
    replay = SessionReplayStore(get_redis())
    turn_idx = await replay.next_turn_idx(session.thread_id)
    turn_id = str(uuid.uuid4())
    tracer = get_tracer()

    with turn_collection(session.thread_id, turn_idx, turn_id, "voice") as collector:
        with tracer.start_as_current_span("turn") as span:
            span.set_attribute("session_id", session.thread_id)
            span.set_attribute("turn_idx", turn_idx)
            span.set_attribute("turn_id", turn_id)
            start = time.perf_counter()
            try:
                await websocket.send_json({"type": "state", "value": "LISTENING"})
                stt_start = time.perf_counter()
                try:
                    with tracer.start_as_current_span("stt"):
                        stt_result = await _stt_client.transcribe(audio_bytes)
                except Exception:
                    collector.outcome = "fallback"
                    logger.exception("STT failed for session %s", session.thread_id)
                    await _error(websocket, "stt_failed", "Sorry, I couldn't hear that.")
                    return
                finally:
                    collector.stt_ms = (time.perf_counter() - stt_start) * 1000

                transcript = stt_result.text
                collector.stt_text = transcript
                collector.stt_confidence = stt_result.confidence
                if not transcript.strip():
                    collector.outcome = "clarify"
                    await _error(websocket, "no_speech", "I didn't catch any speech.")
                    return

                await websocket.send_json(
                    {
                        "type": "transcript_final",
                        "turn_id": turn_id,
                        "text": transcript,
                        "confidence": stt_result.confidence,
                    }
                )
                await websocket.send_json({"type": "state", "value": "THINKING"})
                result = await _invoke_graph(
                    websocket, session, patient_id, transcript, turn_id, user_timezone,
                    "voice", stt_result.confidence,
                )
                if result is None:
                    return
                final_text = result.get("final_response_text") or "Sorry, something went wrong."

                await websocket.send_json({"type": "state", "value": "SPEAKING"})
                tts_start = time.perf_counter()
                try:
                    with tracer.start_as_current_span("tts"):
                        audio_reply = await tts_client.synthesize(sanitize_for_speech(final_text))
                    await websocket.send_bytes(audio_reply)
                except Exception:
                    logger.exception(
                        "TTS failed for session %s -- degrading to text-only", session.thread_id
                    )
                finally:
                    collector.tts_ms = (time.perf_counter() - tts_start) * 1000

                await _finish_turn(websocket, session, turn_id, final_text, result)
                if settings.session_replay_enabled:
                    await replay.append(
                        session.thread_id, turn_idx, audio_bytes, transcript,
                        {
                            "route": result.get("route"),
                            "booking_context": result.get("booking_context") or {},
                            "final_response_text": final_text,
                        },
                    )
            finally:
                total_ms = (time.perf_counter() - start) * 1000
                trace = build_turn_trace(collector, total_ms)
                emit_turn_trace(trace)
                await persist_turn_trace(
                    get_redis(), collector, trace, patient_id=patient_id
                )
                span.set_attribute("route", trace.route)
                span.set_attribute("outcome", trace.outcome)


async def _invoke_graph(
    websocket: WebSocket,
    session: SessionState,
    patient_id: str | None,
    utterance: str,
    turn_id: str,
    user_timezone: str | None,
    modality: str,
    input_confidence: float | None,
    prompt_playback: dict | None = None,
) -> dict | None:
    redis = get_redis()
    streak_key = f"session:{session.thread_id}:tool_error_streak"
    tool_error_streak = int(await redis.get(streak_key) or 0)
    tokens_sent = False

    async def sink(delta: str) -> None:
        nonlocal tokens_sent
        tokens_sent = True
        await websocket.send_json({"type": "token", "turn_id": turn_id, "text": delta})

    from app.observability import get_collector

    collector = get_collector()
    try:
        graph = get_compiled_graph()
        with token_stream(sink):
            result = await graph.ainvoke(
                {
                    "session_id": session.thread_id,
                    "patient_id": patient_id,
                    "user_utterance": utterance,
                    "modality": modality,
                    "turn_id": turn_id,
                    "input_confidence": input_confidence,
                    "user_timezone": user_timezone,
                    "turn_idx": collector.turn_idx if collector else 0,
                    "tool_error_streak": tool_error_streak,
                    "prompt_playback": prompt_playback,
                },
                config={"configurable": {"thread_id": session.thread_id}},
            )
    except Exception:
        if collector:
            collector.outcome = "fallback"
        logger.exception("graph failed for session %s", session.thread_id)
        await _error(websocket, "agent_error", "Sorry, something went wrong on our end.")
        await websocket.send_json({"type": "state", "value": "IDLE"})
        return None

    if collector and collector.tool_errors:
        await redis.incr(streak_key)
        await redis.expire(streak_key, settings.session_replay_ttl_seconds)
    else:
        await redis.delete(streak_key)

    result["_tokens_sent"] = tokens_sent
    return result


async def _finish_turn(
    websocket: WebSocket, session: SessionState, turn_id: str, final_text: str, result: dict
) -> None:
    # Non-streamed responses (cache hits, canned control replies) still get
    # one token frame so clients have a single rendering path; the
    # turn_complete text is authoritative either way (post-finalizer).
    if not result.get("_tokens_sent"):
        await websocket.send_json({"type": "token", "turn_id": turn_id, "text": final_text})
    # handoff (disabled):
    # if result.get("handed_off"):
    #     await websocket.send_json(
    #         {"type": "handoff", "reason": result.get("handoff_reason") or "unspecified"}
    #     )
    await websocket.send_json(
        {"type": "turn_complete", "turn_id": turn_id, "text": final_text}
    )
    await websocket.send_json({"type": "state", "value": "IDLE"})
