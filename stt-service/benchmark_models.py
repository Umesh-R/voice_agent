"""Benchmark STT models on REAL browser-recorded audio at production bitrate.

LibriSpeech numbers do not transfer to this system: the browser's
MediaRecorder produces webm/opus at ~32-48 kbps mono, and those codec
artifacts change WER materially. Collect samples from the actual product
(session replay stores per-turn audio -- see /internal/sessions/{id}/replay)
before trusting any number this prints.

Usage (from stt-service/, with faster-whisper installed):

    python benchmark_models.py --audio-dir ./samples \
        --models base.en distil-small.en

For each audio file `x.webm` (or .wav/.ogg), an optional reference
transcript `x.txt` beside it enables WER; without references you get
latency only. Output: per-model WER + latency p50/p95. REPORT-ONLY:
this script never changes WHISPER_MODEL -- swap models only after
comparing both columns on production audio.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from benchlib import percentile, wer

AUDIO_SUFFIXES = {".webm", ".wav", ".ogg", ".mp3", ".m4a"}


def find_samples(audio_dir: Path) -> list[tuple[Path, str | None]]:
    samples = []
    for path in sorted(audio_dir.iterdir()):
        if path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        ref_path = path.with_suffix(".txt")
        reference = ref_path.read_text(encoding="utf-8").strip() if ref_path.exists() else None
        samples.append((path, reference))
    return samples


def run_model(model_name: str, samples: list[tuple[Path, str | None]], compute_type: str) -> dict:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type=compute_type)
    # warmup on the first file so its load cost doesn't pollute latency
    model.transcribe(str(samples[0][0]), language="en")

    latencies_ms: list[float] = []
    wers: list[float] = []
    for path, reference in samples:
        start = time.perf_counter()
        segments, _info = model.transcribe(str(path), language="en", vad_filter=True)
        text = " ".join(s.text.strip() for s in segments).strip()
        latencies_ms.append((time.perf_counter() - start) * 1000)
        if reference is not None:
            wers.append(wer(reference, text))

    return {
        "model": model_name,
        "files": len(samples),
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "wer": (sum(wers) / len(wers)) if wers else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--models", nargs="+", default=["base.en", "distil-small.en"])
    parser.add_argument("--compute-type", default="int8")
    args = parser.parse_args()

    samples = find_samples(Path(args.audio_dir))
    if not samples:
        raise SystemExit(f"no audio files found in {args.audio_dir}")
    with_refs = sum(1 for _, ref in samples if ref)
    print(f"{len(samples)} samples ({with_refs} with reference transcripts)\n")

    print(f"{'model':<18} {'files':>5} {'p50 ms':>8} {'p95 ms':>8} {'WER':>7}")
    print("-" * 50)
    for model_name in args.models:
        row = run_model(model_name, samples, args.compute_type)
        wer_col = f"{row['wer']:.3f}" if row["wer"] is not None else "n/a"
        print(
            f"{row['model']:<18} {row['files']:>5} {row['p50_ms']:>8.0f} "
            f"{row['p95_ms']:>8.0f} {wer_col:>7}"
        )
    print(
        "\nReport-only. Swap WHISPER_MODEL only if both WER and p95 justify it "
        "on this production-bitrate dataset."
    )


if __name__ == "__main__":
    main()
