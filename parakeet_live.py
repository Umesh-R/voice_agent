"""Live transcription using NVIDIA Parakeet (NeMo).

How it works:
  - Mic audio is captured continuously in 100 ms chunks.
  - While you're speaking, the growing audio buffer is re-transcribed every
    REFRESH_INTERVAL seconds and the interim text is printed in place (\r).
  - When silence persists for SILENCE_SECONDS, the utterance is finalised,
    printed on its own line, and the buffer resets for the next sentence.
  - Ctrl+C to stop.

Growing-buffer re-transcription gives clean, complete sentences rather than
choppy independent fragments. Each refresh transcribes everything since the
last utterance boundary, so word context is always available.

Models (first run downloads weights to ~/.cache/torch/NeMo/):
  nvidia/parakeet-tdt-0.6b-v2   ~ 600 MB  — default, fastest
  nvidia/parakeet-tdt-1.1b-v2   ~ 1.1 GB  — more accurate, slower
  nvidia/parakeet-ctc-0.6b-v2   ~ 600 MB  — CTC variant (no TDT streaming)
  nvidia/parakeet-ctc-1.1b-v2   ~ 1.1 GB

Install:
  pip install "nemo_toolkit[asr]" sounddevice numpy
  # CPU-only torch (saves ~3 GB vs CUDA build):
  pip install torch --index-url https://download.pytorch.org/whl/cpu
"""

from __future__ import annotations

import argparse
import io
import queue
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000      # Hz — Parakeet / NeMo expectation
CHUNK_MS = 100            # sounddevice block size in milliseconds
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_MS / 1000)

SILENCE_SECONDS = 1.2     # consecutive silence before finalising utterance
REFRESH_INTERVAL = 1.5    # re-transcribe the buffer every N seconds while speaking
SILENCE_RMS_THRESHOLD = 80.0  # int16 RMS below this → silence frame


def load_model(model_name: str):
    import nemo.collections.asr as nemo_asr  # type: ignore

    print(f"Loading {model_name} …  (first run downloads weights, may take a minute)")
    model = nemo_asr.models.EncDecRNNTBPEModel.from_pretrained(model_name)
    model.eval()
    print("Model ready.\n")
    return model


def _samples_to_wav_file(samples: np.ndarray, path: str) -> None:
    """Write int16 mono samples to a WAV file that NeMo can read."""
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)      # int16 = 2 bytes
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(samples.tobytes())


def transcribe_buffer(model, samples: np.ndarray) -> str:
    """Transcribe a numpy int16 array. Returns the transcript string."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        _samples_to_wav_file(samples, tmp.name)
        tmp_path = tmp.name
    try:
        results = model.transcribe([tmp_path])
        # NeMo returns either strings or Hypothesis objects depending on version
        text = results[0]
        if hasattr(text, "text"):
            text = text.text
        return (text or "").strip()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def rms(chunk: np.ndarray) -> float:
    return float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))


def live_loop(model, args) -> None:
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def _callback(indata: np.ndarray, _frames, _time, _status):
        audio_queue.put(indata.copy().flatten())

    buffer: list[np.ndarray] = []          # current utterance accumulation
    silence_chunks = 0                      # consecutive silent chunks
    silence_limit = int(SILENCE_SECONDS * 1000 / CHUNK_MS)
    last_refresh = time.monotonic()
    interim_printed = False                 # whether we have an active \r line

    def _print_interim(text: str) -> None:
        nonlocal interim_printed
        cols = 80
        display = f"  {text}"[:cols - 4] + "…" if len(text) > cols - 4 else f"  {text}"
        sys.stdout.write(f"\r\033[33m[…]\033[0m {display:<{cols}}")
        sys.stdout.flush()
        interim_printed = True

    def _finalise(text: str) -> None:
        nonlocal interim_printed
        if interim_printed:
            sys.stdout.write("\r" + " " * 90 + "\r")  # clear interim line
        if text:
            print(f"\033[32m[✓]\033[0m {text}")
        interim_printed = False

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SAMPLES,
        callback=_callback,
    ):
        print("Listening … (Ctrl+C to stop)\n")
        try:
            while True:
                try:
                    chunk = audio_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                chunk_rms = rms(chunk)
                is_silent = chunk_rms < args.silence_threshold

                if is_silent:
                    silence_chunks += 1
                    if buffer:
                        buffer.append(chunk)   # keep trailing silence in buffer
                else:
                    silence_chunks = 0
                    buffer.append(chunk)

                # Utterance finalisation: enough silence after speech
                if silence_chunks >= silence_limit and buffer:
                    samples = np.concatenate(buffer)
                    if len(samples) / SAMPLE_RATE >= 0.3:
                        text = transcribe_buffer(model, samples)
                        _finalise(text)
                    else:
                        _finalise("")
                    buffer.clear()
                    last_refresh = time.monotonic()
                    continue

                # Interim refresh while speaking
                if buffer and not is_silent:
                    now = time.monotonic()
                    if now - last_refresh >= args.refresh_interval:
                        samples = np.concatenate(buffer)
                        if len(samples) / SAMPLE_RATE >= 0.3:
                            text = transcribe_buffer(model, samples)
                            if text:
                                _print_interim(text)
                        last_refresh = now

        except KeyboardInterrupt:
            # Flush any remaining buffer
            if buffer:
                samples = np.concatenate(buffer)
                if len(samples) / SAMPLE_RATE >= 0.3:
                    text = transcribe_buffer(model, samples)
                    _finalise(text)

    print("\nStopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live transcription — NVIDIA Parakeet")
    parser.add_argument(
        "--model",
        default="nvidia/parakeet-tdt-0.6b-v2",
        help="NeMo model name (default: nvidia/parakeet-tdt-0.6b-v2)",
    )
    parser.add_argument(
        "--silence-threshold",
        type=float,
        default=SILENCE_RMS_THRESHOLD,
        help=f"RMS energy below which a chunk counts as silence (default: {SILENCE_RMS_THRESHOLD}). "
             "Lower = more sensitive to quiet rooms; raise if background noise triggers false finalisations.",
    )
    parser.add_argument(
        "--silence-seconds",
        type=float,
        default=SILENCE_SECONDS,
        help=f"Seconds of silence before finalising an utterance (default: {SILENCE_SECONDS})",
    )
    parser.add_argument(
        "--refresh-interval",
        type=float,
        default=REFRESH_INTERVAL,
        help=f"How often (seconds) to update interim text while speaking (default: {REFRESH_INTERVAL})",
    )
    args = parser.parse_args()

    model = load_model(args.model)
    live_loop(model, args)


if __name__ == "__main__":
    main()
