"""WebSocket session lifecycle for /ws/voice.

Protocol (deliberately simple push-to-talk, not continuous streaming):
- Client sends one binary WS message per utterance: the full recorded
  audio blob for that turn (browser records while the mic button is
  held/toggled, sends the complete blob on release).
- Server replies with JSON control frames (`transcript`, `agent_text`,
  `booking_update`, `error`, `turn_end`) interleaved with one binary WS
  message carrying the synthesized reply audio.

Each browser tab/session gets a session_id (used as the LangGraph
thread_id) so conversation state survives across turns via the Redis
checkpointer -- the gateway itself holds no per-session state, which is
what lets it scale horizontally.

Every turn runs inside a `turn` OTel span + TurnCollector (see
app/observability/): STT and TTS are timed here, route/llm/tool timings
are recorded inside the graph nodes via the shared collector, and the
finished TurnTrace is emitted (metrics + JSON log) on every exit path.
"""

from __future__ import annotations

import json
import logging
import time
import uuid

from fastapi import WebSocket, WebSocketDisconnect

from app.agent.graph import get_compiled_graph
from app.audio.speech_text import sanitize_for_speech
from app.audio.stt_client import STTClient
from app.audio.tts_client import TTSClient
from app.config import settings
from app.observability import (
    TurnCollector,
    build_turn_trace,
    emit_turn_trace,
    get_tracer,
    turn_collection,
)
from app.observability.trace_sink import persist_turn_trace
from app.services.redis_client import get_redis
from app.services.session_replay import SessionReplayStore

logger = logging.getLogger("ws_handler")

_stt_client = STTClient()

# Deterministic on purpose: the exact-match TTS cache makes this clip
# effectively pre-synthesized after its first use.
ONE_MOMENT_TEXT = "One moment please, I'm on it."


async def handle_voice_session(websocket: WebSocket) -> None:
    await websocket.accept()

    session_id = websocket.query_params.get("session_id") or str(uuid.uuid4())
    patient_id = websocket.query_params.get("patient_id")
    # Browser timezone (Intl.DateTimeFormat().resolvedOptions().timeZone),
    # captured once per session; relative dates resolve in this zone.
    user_timezone = websocket.query_params.get("tz")
    tts_client = TTSClient(get_redis())

    await websocket.send_json({"type": "session_started", "session_id": session_id})

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            audio_bytes = message.get("bytes")
            if audio_bytes is not None:
                await _handle_turn(
                    websocket, session_id, patient_id, audio_bytes, tts_client, user_timezone
                )
                continue

            # Text frames: the degradation ladder's typed-input fallback
            # (revealed in the UI after repeated failures). Anything else
            # (e.g. keepalives) is ignored.
            typed = _parse_text_input(message.get("text"))
            if typed:
                await _handle_turn(
                    websocket, session_id, patient_id, None, tts_client, user_timezone,
                    text_input=typed,
                )

    except WebSocketDisconnect:
        logger.info("session %s disconnected", session_id)


async def _shed_load_if_backlogged(websocket, redis, tts_client: TTSClient, session_id: str) -> None:
    """When the STT queue is deep, play a pre-synthesized acknowledgment
    immediately -- silence reads as a broken system; an acknowledgment buys
    several seconds of patience. Only meaningful on the queue transport."""
    if settings.stt_transport != "queue":
        return
    from app.observability.metrics import LOAD_SHED, STT_QUEUE_DEPTH

    try:
        depth = int(await redis.llen(settings.stt_queue_name))
        STT_QUEUE_DEPTH.set(depth)
        if depth > settings.stt_queue_depth_ceiling:
            LOAD_SHED.inc()
            await websocket.send_bytes(await tts_client.synthesize(ONE_MOMENT_TEXT))
    except Exception:
        # shedding is best-effort; never let it break the turn itself
        logger.exception("load-shed acknowledgment failed for session %s", session_id)


def _parse_text_input(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        frame = json.loads(raw)
    except ValueError:
        return None
    if isinstance(frame, dict) and frame.get("type") == "text_input":
        text = (frame.get("text") or "").strip()
        return text or None
    return None


async def _handle_turn(
    websocket: WebSocket,
    session_id: str,
    patient_id: str | None,
    audio_bytes: bytes | None,
    tts_client: TTSClient,
    user_timezone: str | None = None,
    text_input: str | None = None,
) -> None:
    replay = SessionReplayStore(get_redis())
    turn_idx = await replay.next_turn_idx(session_id)
    tracer = get_tracer()

    modality = "text" if text_input is not None else "voice"
    with turn_collection(session_id, turn_idx, modality=modality) as collector:
        with tracer.start_as_current_span("turn") as turn_span:
            turn_span.set_attribute("session_id", session_id)
            turn_span.set_attribute("turn_idx", turn_idx)
            start = time.perf_counter()
            try:
                await _run_turn(
                    websocket, session_id, patient_id, audio_bytes, tts_client,
                    collector, replay, turn_idx, user_timezone, text_input,
                )
            finally:
                total_ms = (time.perf_counter() - start) * 1000
                trace = build_turn_trace(collector, total_ms)
                emit_turn_trace(trace)
                await persist_turn_trace(
                    get_redis(), collector, trace, patient_id=patient_id
                )
                turn_span.set_attribute("route", trace.route)
                turn_span.set_attribute("outcome", trace.outcome)


async def _run_turn(
    websocket: WebSocket,
    session_id: str,
    patient_id: str | None,
    audio_bytes: bytes,
    tts_client: TTSClient,
    collector: TurnCollector,
    replay: SessionReplayStore,
    turn_idx: int,
    user_timezone: str | None = None,
    text_input: str | None = None,
) -> None:
    tracer = get_tracer()
    redis = get_redis()
    # Modality is a per-turn transport decision: typed input is a text
    # turn, mic audio is a voice turn. The graph itself never branches on
    # it (except system-prompt selection).
    modality = "text" if text_input is not None else "voice"
    turn_id = str(uuid.uuid4())

    if text_input is not None:
        # Text turn: no STT, no confidence gating (None proceeds).
        transcript = text_input
        input_confidence: float | None = None
    else:
        await _shed_load_if_backlogged(websocket, redis, tts_client, session_id)
        stt_start = time.perf_counter()
        try:
            with tracer.start_as_current_span("stt"):
                stt_result = await _stt_client.transcribe(audio_bytes)
        except Exception:
            collector.outcome = "fallback"
            logger.exception("STT failed for session %s", session_id)
            await websocket.send_json(
                {"type": "error", "message": "Sorry, I couldn't hear that -- please try again."}
            )
            return
        finally:
            collector.stt_ms = (time.perf_counter() - stt_start) * 1000
        transcript = stt_result.text
        input_confidence = stt_result.confidence

    collector.stt_text = transcript
    collector.stt_confidence = input_confidence

    if not transcript.strip():
        collector.outcome = "clarify"
        await websocket.send_json({"type": "error", "message": "I didn't catch any speech."})
        return

    # modality lets the UI tag voice bubbles with a mic icon; the server
    # frame is the single source of truth for the transcript bubble.
    await websocket.send_json({"type": "transcript", "text": transcript, "modality": modality})

    streak_key = f"session:{session_id}:tool_error_streak"
    tool_error_streak = int(await redis.get(streak_key) or 0)

    try:
        graph = get_compiled_graph()
        config = {"configurable": {"thread_id": session_id}}
        result = await graph.ainvoke(
            {
                "session_id": session_id,
                "patient_id": patient_id,
                "user_utterance": transcript,
                "modality": modality,
                "turn_id": turn_id,
                "input_confidence": input_confidence,
                "user_timezone": user_timezone,
                "turn_idx": turn_idx,
                "tool_error_streak": tool_error_streak,
            },
            config=config,
        )
    except Exception:
        collector.outcome = "fallback"
        logger.exception("Agent graph failed for session %s", session_id)
        await websocket.send_json(
            {
                "type": "error",
                "message": "Sorry, something went wrong on our end. Please try again in a moment.",
            }
        )
        return

    # Tool-error streak lives in Redis (not graph state) so it survives
    # turns that abort before the graph commits; the gate reads it next turn.
    if collector.tool_errors:
        await redis.incr(streak_key)
        await redis.expire(streak_key, settings.session_replay_ttl_seconds)
    else:
        await redis.delete(streak_key)

    response_text = result.get("final_response_text") or "Sorry, I didn't catch that."
    await websocket.send_json({"type": "agent_text", "text": response_text})

    if not result.get("booking_context"):
        await websocket.send_json({"type": "booking_update", "in_progress": False})

    # Degradation ladder UI frames: reveal the typed-input fallback after
    # repeated failures.
    # handoff (disabled): announcing the handoff so the UI can show it.
    # if result.get("handed_off"):
    #     await websocket.send_json(
    #         {"type": "handoff", "reason": result.get("handoff_reason") or "unspecified"}
    #     )
    #     await websocket.send_json({"type": "show_text_input"})
    # elif (
    if (
        result.get("consecutive_low_confidence", 0)
        >= settings.stt_low_confidence_spell_offer_after
    ):
        await websocket.send_json({"type": "show_text_input"})

    if settings.session_replay_enabled:
        try:
            await replay.append(
                session_id,
                turn_idx,
                audio_bytes or b"",
                transcript,
                {
                    "route": result.get("route"),
                    "booking_context": result.get("booking_context") or {},
                    "final_response_text": response_text,
                },
            )
        except Exception:
            logger.exception("session replay write failed for session %s", session_id)

    # Text turns are text-first: the transcript bubble is the product;
    # no synthesis, no audio bytes. Voice turns get TTS, with the reply
    # sanitized for speech -- a cached answer generated in text mode may
    # legally contain markdown, and modality formatting is applied here
    # in the adapter, never inside the graph.
    if modality == "voice":
        tts_start = time.perf_counter()
        try:
            with tracer.start_as_current_span("tts"):
                audio_reply = await tts_client.synthesize(sanitize_for_speech(response_text))
            await websocket.send_bytes(audio_reply)
        except Exception:
            logger.exception("TTS failed for session %s -- degrading to text-only", session_id)
            await websocket.send_json(
                {"type": "error", "message": "(voice playback unavailable, showing text only)"}
            )
        finally:
            collector.tts_ms = (time.perf_counter() - tts_start) * 1000

    await websocket.send_json({"type": "turn_end"})
