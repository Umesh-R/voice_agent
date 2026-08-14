"""Self-hosted STT service: faster-whisper on CPU. Budget-friendly default
for the local-k8s deployment (near-zero marginal cost vs. a cloud STT API).
English-only per the project's language scope, so base.en/small.en are
enough -- no need for the larger multilingual checkpoints.

Two front doors:

- POST /transcribe: direct HTTP (local dev / docker-compose).
- Redis work queue (enabled by REDIS_URL): BLPOP job ids from STT_QUEUE,
  read the audio blob from `stt:job:{id}:audio`, RPUSH the result JSON to
  `stt:result:{id}`. One job at a time per pod -- whisper pins a core at
  concurrency 1, so per-pod parallelism would only add contention. Queue
  length is the KEDA scaling signal (deploy/k8s/stt-scaledobject.yaml).

Readiness: /readyz stays 503 until the model is loaded AND a dummy
inference has run -- k8s must not route (or count as ready for scaling)
a pod that would spend its first request on model warmup.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import tempfile
import wave

from fastapi import FastAPI, File, Form, Response, UploadFile
from faster_whisper import WhisperModel

from quality import is_hallucination, stt_quality

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stt-service")

MODEL_NAME = os.environ.get("WHISPER_MODEL", "base.en")
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
NO_SPEECH_THRESHOLD = float(os.environ.get("STT_NO_SPEECH_THRESHOLD", "0.6"))
REDIS_URL = os.environ.get("REDIS_URL", "")
STT_QUEUE = os.environ.get("STT_QUEUE", "stt:queue")

app = FastAPI(title="STT Service (faster-whisper)")
_model: WhisperModel | None = None
_warmed = False


def _silence_wav(seconds: float = 0.5, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def _transcribe_bytes(
    audio: bytes,
    suffix: str = ".webm",
    prompt: str | None = None,
    segmented: bool = False,
) -> dict:
    """`segmented=True` is the continuous-voice path: audio was already
    VAD-segmented by the gateway, so decode with the latency-first
    parameters -- greedy, single temperature (the default fallback ladder
    re-decodes exactly the short confirmation turns that matter most),
    no double-VAD, no cross-segment conditioning (initial_prompt carries
    context instead; condition_on_previous_text hallucination-loops).
    The hallucination guard only runs on this path: an open mic feeds the
    decoder near-silence constantly; push-to-talk never did."""
    assert _model is not None, "model not loaded"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio)
        tmp_path = tmp.name
    try:
        if segmented:
            segment_iter, _info = _model.transcribe(
                tmp_path,
                beam_size=1,
                temperature=[0.0],
                condition_on_previous_text=False,
                vad_filter=False,
                language="en",
                without_timestamps=True,
                no_speech_threshold=0.8,
                initial_prompt=prompt or None,
            )
        else:
            segment_iter, _info = _model.transcribe(
                tmp_path, language="en", vad_filter=True, initial_prompt=prompt or None
            )
        segments = list(segment_iter)  # materialize: needed for both text and confidence
    finally:
        os.unlink(tmp_path)

    rejected = []
    if segmented:
        kept = [s for s in segments if not is_hallucination(s)]
        rejected = [s for s in segments if is_hallucination(s)]
        for seg in rejected:
            logger.info(
                "hallucination rejected: %r no_speech=%.3f avg_logprob=%.3f cr=%.2f",
                seg.text, seg.no_speech_prob, seg.avg_logprob,
                getattr(seg, "compression_ratio", 0.0),
            )
        segments = kept

    text = " ".join(segment.text.strip() for segment in segments).strip()
    confidence, quality = stt_quality(segments, no_speech_threshold=NO_SPEECH_THRESHOLD)
    if not segments and rejected:
        quality = "hallucination"
    metrics = {
        "no_speech_prob": max((s.no_speech_prob for s in segments), default=1.0),
        "avg_logprob": (
            sum(s.avg_logprob * len(s.text) for s in segments)
            / max(1, sum(len(s.text) for s in segments))
        ),
        "compression_ratio": max(
            (getattr(s, "compression_ratio", 0.0) for s in segments), default=0.0
        ),
        "rejected_segments": len(rejected),
    }
    return {"text": text, "confidence": confidence, "quality": quality, "metrics": metrics}


def _load_and_warm() -> None:
    global _model, _warmed
    logger.info("Loading faster-whisper model=%s compute_type=%s", MODEL_NAME, COMPUTE_TYPE)
    _model = WhisperModel(MODEL_NAME, device="cpu", compute_type=COMPUTE_TYPE)
    logger.info("Model loaded; running warmup inference")
    _transcribe_bytes(_silence_wav(), suffix=".wav")
    _warmed = True
    logger.info("Warmup complete -- pod is ready")


async def _worker_loop() -> None:
    from redis.asyncio import Redis

    redis = Redis.from_url(REDIS_URL)
    loop = asyncio.get_running_loop()
    logger.info("Queue worker consuming %s", STT_QUEUE)
    while True:
        try:
            if not _warmed:
                await asyncio.sleep(0.5)
                continue
            item = await redis.blpop(STT_QUEUE, timeout=5)
            if item is None:
                continue
            job_id = item[1].decode()
            audio = await redis.get(f"stt:job:{job_id}:audio")
            if audio is None:
                logger.warning("job %s had no audio blob (expired?)", job_id)
                continue
            raw_meta = await redis.get(f"stt:job:{job_id}:meta")
            meta = json.loads(raw_meta) if raw_meta else {}
            result = await loop.run_in_executor(
                None,
                lambda: _transcribe_bytes(
                    audio,
                    suffix=meta.get("suffix", ".webm"),
                    prompt=meta.get("prompt"),
                    segmented=bool(meta.get("segmented")),
                ),
            )
            await redis.rpush(f"stt:result:{job_id}", json.dumps(result))
            await redis.expire(f"stt:result:{job_id}", 60)
            await redis.delete(f"stt:job:{job_id}:audio")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("queue worker error; continuing")
            await asyncio.sleep(1)


@app.on_event("startup")
async def startup() -> None:
    loop = asyncio.get_running_loop()
    # load+warm in a thread so /healthz responds while weights load
    loop.run_in_executor(None, _load_and_warm)
    if REDIS_URL:
        asyncio.create_task(_worker_loop())


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "model_loaded": _model is not None, "warmed": _warmed}


@app.get("/readyz")
def readyz(response: Response) -> dict:
    """Readiness gate: only route traffic (and count this pod toward the
    scaler) once a real inference has run."""
    if not _warmed:
        response.status_code = 503
    return {"ready": _warmed}


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    prompt: str = Form(""),
    segmented: bool = Form(False),
) -> dict:
    suffix = os.path.splitext(audio.filename or "")[1] or ".wav"
    payload = await audio.read()
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, lambda: _transcribe_bytes(payload, suffix, prompt or None, segmented)
    )
