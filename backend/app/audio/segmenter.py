"""VAD-driven utterance segmenter for continuous voice mode.

A state machine over frame-level speech probabilities -- the speaker, not
a fixed chunk size, determines segment length:

    SILENCE -> (accumulating onset) -> SPEECH -> (accumulating silence)
            -> SOFT event (snapshot, keep listening)
            -> HARD event (flush, turn ends)

Design points that are not optional:

- **Pre-roll**: VAD fires *after* speech onset, so a ring buffer of the
  last `preroll_ms` of audio is kept at all times and prepended to the
  segment -- without it, short confirmations lose their first phoneme.
- **SOFT vs HARD**: a soft event returns a *copy* of the buffer and
  resets nothing; it feeds interim transcription and the completeness
  check (Phase 6). A hard event flushes and resets. This distinction is
  the whole design.
- **End padding**: trailing silence is trimmed at flush but `end_pad_ms`
  of it is preserved so final fricatives survive ("six" -> "si").
- **max_segment_ms** (12 s) keeps segments well inside Whisper's 30 s mel
  window, avoiding its internal sliding-window seeking.

The VAD callable is injected (production: Silero, loaded lazily via
`load_silero_vad`; tests: scripted probabilities). Frames are 512 samples
of int16 mono at 16 kHz -- 32 ms, Silero's expected frame size.
"""

from __future__ import annotations

import io
import wave
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from app.config import settings

FRAME_MS = 32
FRAME_BYTES = 1024  # 512 samples * int16


@dataclass
class SegmenterConfig:
    onset_threshold: float = field(default_factory=lambda: settings.vad_onset_threshold)
    offset_threshold: float = field(default_factory=lambda: settings.vad_offset_threshold)
    min_speech_ms: int = field(default_factory=lambda: settings.seg_min_speech_ms)
    preroll_ms: int = field(default_factory=lambda: settings.seg_preroll_ms)
    end_pad_ms: int = field(default_factory=lambda: settings.seg_end_pad_ms)
    soft_silence_ms: int = field(default_factory=lambda: settings.seg_soft_silence_ms)
    hard_silence_ms: int = field(default_factory=lambda: settings.seg_hard_silence_ms)
    max_segment_ms: int = field(default_factory=lambda: settings.seg_max_segment_ms)


@dataclass
class Event:
    kind: str  # "SOFT" | "HARD"
    audio: bytes  # concatenated PCM frames
    reason: str  # "silence" | "max_segment" | "forced"


def load_silero_vad() -> Callable[[bytes], float]:
    """Production VAD: Silero via the `silero-vad` package (optional
    dependency, `pip install voice extras`). Returns a frame->probability
    callable."""
    import numpy as np
    from silero_vad import load_silero_vad as _load

    model = _load(onnx=True)

    def probability(frame: bytes) -> float:
        import torch

        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        return float(model(torch.from_numpy(samples), 16000).item())

    return probability


class Segmenter:
    def __init__(
        self,
        vad: Callable[[bytes], float],
        cfg: SegmenterConfig | None = None,
    ):
        self.vad = vad
        self.cfg = cfg or SegmenterConfig()
        self.preroll: deque[bytes] = deque(maxlen=max(1, self.cfg.preroll_ms // FRAME_MS))
        self.buf: list[bytes] = []
        self.state = "SILENCE"
        self.speech_ms = 0
        self.silence_ms = 0
        self.soft_fired = False
        # Confirmation turns lower the onset requirement (a clipped "yes"
        # must not be rejected as noise); set by the transport per turn.
        self.min_speech_ms = self.cfg.min_speech_ms

    def set_confirmation_mode(self, awaiting_confirmation: bool) -> None:
        self.min_speech_ms = (
            settings.seg_min_speech_confirmation_ms
            if awaiting_confirmation
            else self.cfg.min_speech_ms
        )

    def feed(self, frame: bytes) -> Event | None:
        """frame: 512 samples int16 @16k. Returns a SOFT/HARD event or None."""
        p = self.vad(frame)

        if self.state != "SPEECH":
            self.preroll.append(frame)
            if p > self.cfg.onset_threshold:
                self.speech_ms += FRAME_MS
                if self.speech_ms >= self.min_speech_ms:
                    self.state = "SPEECH"
                    self.buf = list(self.preroll)
                    self.silence_ms = 0
                    self.soft_fired = False
            else:
                self.speech_ms = 0
            return None

        # state == SPEECH
        self.buf.append(frame)

        if len(self.buf) * FRAME_MS >= self.cfg.max_segment_ms:
            return Event("HARD", self._flush(), "max_segment")

        if p < self.cfg.offset_threshold:
            self.silence_ms += FRAME_MS
            if self.silence_ms >= self.cfg.hard_silence_ms:
                return Event("HARD", self._flush(), "silence")
            if self.silence_ms >= self.cfg.soft_silence_ms and not self.soft_fired:
                self.soft_fired = True
                return Event("SOFT", self._snapshot(), "silence")
        else:
            self.silence_ms = 0
            self.soft_fired = False  # speech resumed; a new pause may soft-fire again

        return None

    def force_end(self) -> Event | None:
        """End the current segment now (Phase 6: a soft endpoint judged
        complete ends the turn without waiting for the hard threshold)."""
        if self.state != "SPEECH":
            return None
        return Event("HARD", self._flush(), "forced")

    def speaking(self) -> bool:
        return self.state == "SPEECH"

    def _snapshot(self) -> bytes:
        """Copy of the buffer; resets NOTHING -- the segment continues."""
        return b"".join(self._trim_tail(list(self.buf)))

    def _flush(self) -> bytes:
        frames = self._trim_tail(self.buf)
        self.buf = []
        self.state = "SILENCE"
        self.speech_ms = 0
        self.silence_ms = 0
        self.soft_fired = False
        self.preroll.clear()
        return b"".join(frames)

    def _trim_tail(self, frames: list[bytes]) -> list[bytes]:
        """Trim trailing silence down to end_pad_ms (preserves trailing
        fricatives without shipping a second of dead air)."""
        pad_frames = self.cfg.end_pad_ms // FRAME_MS
        excess = (self.silence_ms // FRAME_MS) - pad_frames
        if excess > 0:
            frames = frames[:-excess] if excess < len(frames) else frames[:1]
        return frames


def pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw int16 mono PCM in a WAV container for the STT service."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()
