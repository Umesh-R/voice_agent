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
"""

from __future__ import annotations

import logging
import uuid

from fastapi import WebSocket, WebSocketDisconnect

from app.agent.graph import get_compiled_graph
from app.audio.stt_client import STTClient
from app.audio.tts_client import TTSClient
from app.services.redis_client import get_redis

logger = logging.getLogger("ws_handler")

_stt_client = STTClient()


async def handle_voice_session(websocket: WebSocket) -> None:
    await websocket.accept()

    session_id = websocket.query_params.get("session_id") or str(uuid.uuid4())
    patient_id = websocket.query_params.get("patient_id")
    tts_client = TTSClient(get_redis())

    await websocket.send_json({"type": "session_started", "session_id": session_id})

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            audio_bytes = message.get("bytes")
            if audio_bytes is None:
                # ignore stray text frames from the client (e.g. keepalives)
                continue

            await _handle_turn(websocket, session_id, patient_id, audio_bytes, tts_client)

    except WebSocketDisconnect:
        logger.info("session %s disconnected", session_id)


async def _handle_turn(
    websocket: WebSocket,
    session_id: str,
    patient_id: str | None,
    audio_bytes: bytes,
    tts_client: TTSClient,
) -> None:
    try:
        transcript = await _stt_client.transcribe(audio_bytes)
    except Exception:
        logger.exception("STT failed for session %s", session_id)
        await websocket.send_json(
            {"type": "error", "message": "Sorry, I couldn't hear that -- please try again."}
        )
        return

    if not transcript.strip():
        await websocket.send_json({"type": "error", "message": "I didn't catch any speech."})
        return

    await websocket.send_json({"type": "transcript", "text": transcript})

    try:
        graph = get_compiled_graph()
        config = {"configurable": {"thread_id": session_id}}
        result = await graph.ainvoke(
            {"session_id": session_id, "patient_id": patient_id, "user_utterance": transcript},
            config=config,
        )
    except Exception:
        logger.exception("Agent graph failed for session %s", session_id)
        await websocket.send_json(
            {
                "type": "error",
                "message": "Sorry, something went wrong on our end. Please try again in a moment.",
            }
        )
        return

    response_text = result.get("final_response_text") or "Sorry, I didn't catch that."
    await websocket.send_json({"type": "agent_text", "text": response_text})

    if not result.get("booking_context"):
        await websocket.send_json({"type": "booking_update", "in_progress": False})

    try:
        audio_reply = await tts_client.synthesize(response_text)
        await websocket.send_bytes(audio_reply)
    except Exception:
        logger.exception("TTS failed for session %s -- degrading to text-only", session_id)
        await websocket.send_json(
            {"type": "error", "message": "(voice playback unavailable, showing text only)"}
        )

    await websocket.send_json({"type": "turn_end"})
