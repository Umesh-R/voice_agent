"""Standalone voice-to-text capture script.

Records from the microphone and transcribes using faster-whisper — the same
model the stt-service uses. No running service needed; runs entirely locally.

Usage:
    python stt_capture.py                  # records until you press Enter
    python stt_capture.py --model small.en # use a more accurate model
    python stt_capture.py --seconds 5      # fixed 5-second recording

Install deps if missing:
    pip install faster-whisper sounddevice numpy scipy
"""

from __future__ import annotations

import argparse
import io
import sys
import tempfile
import threading
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000  # Hz — what Whisper expects
CHANNELS = 1


@dataclass
class TranscriptionResult:
    text: str
    confidence: float | None
    quality: str              # "ok" | "empty" | "no_speech" | "hallucination"
    metrics: dict = field(default_factory=dict)


def record_until_enter(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Stream mic frames into a list; stop when the user presses Enter."""
    frames: list[np.ndarray] = []
    stop_event = threading.Event()

    def _callback(indata: np.ndarray, _frames, _time, _status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=sample_rate, channels=CHANNELS,
                        dtype="int16", callback=_callback):
        print("Recording... press Enter to stop.")
        input()  # blocks until Enter
        stop_event.set()

    return np.concatenate(frames, axis=0).flatten() if frames else np.array([], dtype="int16")


def record_fixed(seconds: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Record for a fixed number of seconds."""
    print(f"Recording for {seconds}s...")
    audio = sd.rec(
        int(seconds * sample_rate),
        samplerate=sample_rate,
        channels=CHANNELS,
        dtype="int16",
    )
    sd.wait()
    print("Done.")
    return audio.flatten()


def samples_to_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)  # int16 = 2 bytes
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    return buf.getvalue()


def transcribe(wav_bytes: bytes, model_name: str = "base.en") -> TranscriptionResult:
    from faster_whisper import WhisperModel

    print(f"Loading model '{model_name}' (first run downloads weights)...")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = tmp.name

    try:
        segment_iter, _info = model.transcribe(
            tmp_path, language="en", vad_filter=True
        )
        segments = list(segment_iter)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    text = " ".join(s.text.strip() for s in segments).strip()

    if not segments:
        return TranscriptionResult(text="", confidence=None, quality="empty")

    avg_no_speech = sum(s.no_speech_prob for s in segments) / len(segments)
    avg_logprob = sum(s.avg_logprob for s in segments) / len(segments)

    # Mirror the quality logic in stt-service/quality.py
    if avg_no_speech > 0.6:
        quality = "no_speech"
    elif avg_logprob < -1.0:
        quality = "hallucination"
    elif not text:
        quality = "empty"
    else:
        quality = "ok"

    confidence = round(1.0 - avg_no_speech, 3)

    return TranscriptionResult(
        text=text,
        confidence=confidence,
        quality=quality,
        metrics={"no_speech_prob": avg_no_speech, "avg_logprob": avg_logprob},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Mic → text via faster-whisper")
    parser.add_argument("--model", default="base.en",
                        help="Whisper model name (default: base.en)")
    parser.add_argument("--seconds", type=float, default=None,
                        help="Fixed recording length in seconds (default: press-Enter mode)")
    args = parser.parse_args()

    if args.seconds:
        samples = record_fixed(args.seconds)
    else:
        samples = record_until_enter()

    duration = len(samples) / SAMPLE_RATE
    print(f"Captured {duration:.1f}s of audio ({len(samples):,} samples)\n")

    if len(samples) == 0 or duration < 0.3:
        print("Audio too short — nothing to transcribe.")
        sys.exit(1)

    wav_bytes = samples_to_wav(samples)
    result = transcribe(wav_bytes, model_name=args.model)

    print("─" * 50)
    print(f"Text       : {result.text!r}")
    print(f"Quality    : {result.quality}")
    print(f"Confidence : {result.confidence}")
    print(f"Metrics    : {result.metrics}")
    print("─" * 50)

    if result.quality != "ok":
        print(f"\n[Gate] BLOCKED — quality={result.quality!r}, turn would end here.")
    else:
        print("\n[Gate] PASS — ready to send to agent.")


if __name__ == "__main__":
    main()
