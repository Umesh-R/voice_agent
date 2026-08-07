"""TTS service: Microsoft Edge's online neural voices via the `edge-tts`
package. Free, no API key, no model to host or bake into the image --
much lighter than the earlier self-hosted Piper setup. The tradeoff is
that this pod now makes an outbound network call to Microsoft's Edge
read-aloud service on every synthesis, so it needs egress access and is
no longer fully self-contained the way the STT service (faster-whisper,
baked-in model) is.
"""

from __future__ import annotations

import logging
import os

import edge_tts
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tts-service")

DEFAULT_VOICE = os.environ.get("TTS_VOICE", "en-IN-NeerjaNeural")

app = FastAPI(title="TTS Service (edge-tts)")


class SynthesizeRequest(BaseModel):
    text: str
    voice: str | None = None


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "default_voice": DEFAULT_VOICE}


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest) -> Response:
    voice = req.voice or DEFAULT_VOICE
    communicate = edge_tts.Communicate(req.text, voice)

    audio_bytes = bytearray()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes.extend(chunk["data"])

    return Response(content=bytes(audio_bytes), media_type="audio/mpeg")
