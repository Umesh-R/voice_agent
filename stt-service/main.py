"""Self-hosted STT service: faster-whisper on CPU. Budget-friendly default
for the local-k8s deployment (near-zero marginal cost vs. a cloud STT API).
English-only per the project's language scope, so base.en/small.en are
enough -- no need for the larger multilingual checkpoints.
"""

from __future__ import annotations

import logging
import os
import tempfile

from fastapi import FastAPI, File, UploadFile
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stt-service")

MODEL_NAME = os.environ.get("WHISPER_MODEL", "base.en")
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")

app = FastAPI(title="STT Service (faster-whisper)")
_model: WhisperModel | None = None


@app.on_event("startup")
def load_model() -> None:
    global _model
    logger.info("Loading faster-whisper model=%s compute_type=%s", MODEL_NAME, COMPUTE_TYPE)
    _model = WhisperModel(MODEL_NAME, device="cpu", compute_type=COMPUTE_TYPE)
    logger.info("Model loaded")


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "model_loaded": _model is not None}


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)) -> dict:
    assert _model is not None, "model not loaded"

    suffix = os.path.splitext(audio.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    try:
        segments, _info = _model.transcribe(tmp_path, language="en", vad_filter=True)
        text = " ".join(segment.text.strip() for segment in segments).strip()
    finally:
        os.unlink(tmp_path)

    return {"text": text}
