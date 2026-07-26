"""Self-hosted TTS service: Piper on CPU. Budget-friendly default for the
local-k8s deployment (open-source, Apache-2.0, near-zero marginal cost vs.
a cloud TTS API). Voices are keyed by name so /synthesize can support more
than one voice if added later; only the one baked into the image at build
time (see Dockerfile) is available by default.
"""

from __future__ import annotations

import io
import logging
import os
import wave

from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tts-service")

VOICE_DIR = os.environ.get("PIPER_VOICE_DIR", "/app/voices")
DEFAULT_VOICE = os.environ.get("PIPER_VOICE", "en_US-lessac-medium")

app = FastAPI(title="TTS Service (Piper)")
_voices: dict = {}


class SynthesizeRequest(BaseModel):
    text: str
    voice: str | None = None


def _load_voice(voice_name: str):
    from piper import PiperVoice

    if voice_name not in _voices:
        model_path = os.path.join(VOICE_DIR, f"{voice_name}.onnx")
        logger.info("Loading Piper voice %s from %s", voice_name, model_path)
        _voices[voice_name] = PiperVoice.load(model_path)
    return _voices[voice_name]


@app.on_event("startup")
def load_default_voice() -> None:
    _load_voice(DEFAULT_VOICE)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "voices_loaded": list(_voices.keys())}


@app.post("/synthesize")
def synthesize(req: SynthesizeRequest) -> Response:
    voice = _load_voice(req.voice or DEFAULT_VOICE)

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        voice.synthesize_wav(req.text, wav_file)

    return Response(content=buffer.getvalue(), media_type="audio/wav")
