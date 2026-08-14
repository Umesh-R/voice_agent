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
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tts-service")

DEFAULT_VOICE = os.environ.get("TTS_VOICE", "en-IN-NeerjaNeural")

app = FastAPI(title="TTS Service (edge-tts)")

# edge-tts is network-I/O bound, so CPU says nothing about load here.
# In-flight request count is the honest signal -- KEDA's prometheus
# trigger scales this deployment on it (deploy/k8s/tts-scaledobject.yaml).
IN_FLIGHT = Gauge("tts_in_flight_requests", "Synthesis requests currently in flight")
REQUESTS = Counter("tts_requests", "Synthesis requests served")


class SynthesizeRequest(BaseModel):
    text: str
    voice: str | None = None
    rate: str | None = None  # edge-tts rate adjustment, e.g. "+10%"


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "default_voice": DEFAULT_VOICE}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest) -> Response:
    voice = req.voice or DEFAULT_VOICE
    if req.rate:
        communicate = edge_tts.Communicate(req.text, voice, rate=req.rate)
    else:
        communicate = edge_tts.Communicate(req.text, voice)

    REQUESTS.inc()
    audio_bytes = bytearray()
    with IN_FLIGHT.track_inprogress():
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes.extend(chunk["data"])

    return Response(content=bytes(audio_bytes), media_type="audio/mpeg")
