"""Phase 4: VAD segmentation over synthetic audio.

The VAD is injected as a scripted probability sequence, so these tests
pin the state machine's behaviour exactly -- no model, no audio files."""

from __future__ import annotations

import pytest

from app.audio.segmenter import FRAME_MS, Segmenter, SegmenterConfig, pcm_to_wav
from app.config import settings

FRAME = b"\x01\x02" * 512  # 512 samples int16
SILENT = b"\x00\x00" * 512


def _segmenter(**overrides) -> Segmenter:
    """VAD probability comes from the frame itself: speech frames are
    non-zero, silence frames are zeroed. Lets tests write audio directly."""
    cfg = SegmenterConfig(**overrides)

    def vad(frame: bytes) -> float:
        return 0.0 if frame == SILENT else 0.9

    return Segmenter(vad, cfg)


def _feed(seg: Segmenter, frames: list[bytes]) -> list:
    events = []
    for frame in frames:
        event = seg.feed(frame)
        if event is not None:
            events.append(event)
    return events


def _ms(n: int) -> int:
    return n // FRAME_MS


# ------------------------------------------------------------- rejection


def test_pure_silence_produces_nothing():
    seg = _segmenter()
    assert _feed(seg, [SILENT] * 200) == []
    assert not seg.speaking()


def test_single_cough_is_rejected_as_noise():
    """A 96 ms blip is below min_speech_ms (250) -- never becomes a turn."""
    seg = _segmenter()
    events = _feed(seg, [SILENT] * 10 + [FRAME] * 3 + [SILENT] * 60)
    assert events == []
    assert not seg.speaking()


def test_short_yes_at_400ms_is_accepted():
    seg = _segmenter()
    events = _feed(seg, [SILENT] * 10 + [FRAME] * _ms(400) + [SILENT] * _ms(1000))
    assert [e.kind for e in events] == ["SOFT", "HARD"]
    assert events[-1].reason == "silence"


# ------------------------------------------------------------- pre-roll


def test_preroll_precedes_vad_onset():
    """The flushed buffer must start *before* the frames that tripped the
    onset -- without pre-roll the first phoneme is lost."""
    seg = _segmenter(preroll_ms=400, min_speech_ms=250)
    # 12 silent frames of runway, then speech
    _feed(seg, [SILENT] * 12)
    _feed(seg, [FRAME] * _ms(400))
    (event,) = _feed(seg, [SILENT] * _ms(1000))[-1:]

    frames = [event.audio[i : i + 1024] for i in range(0, len(event.audio), 1024)]
    preroll_frames = settings.seg_preroll_ms // FRAME_MS
    # the head of the segment is pre-roll audio captured before onset
    assert frames[0] == SILENT
    assert sum(1 for f in frames[:preroll_frames] if f == SILENT) > 0
    # and the speech itself survived intact
    assert any(f == FRAME for f in frames)


# ------------------------------------------------------- soft vs hard


def test_soft_endpoint_snapshot_does_not_reset_the_segment():
    """The whole design: SOFT copies, HARD flushes."""
    seg = _segmenter()
    _feed(seg, [FRAME] * _ms(500))
    soft = [e for e in _feed(seg, [SILENT] * _ms(450)) if e.kind == "SOFT"]
    assert len(soft) == 1
    assert seg.speaking()  # still mid-segment

    # speech resumes and the final segment contains BOTH halves
    _feed(seg, [FRAME] * _ms(500))
    hard = _feed(seg, [SILENT] * _ms(1000))[-1]
    assert hard.kind == "HARD"
    assert len(hard.audio) > len(soft[0].audio)


def test_mid_sentence_600ms_pause_does_not_end_the_turn():
    seg = _segmenter()
    _feed(seg, [FRAME] * _ms(500))
    events = _feed(seg, [SILENT] * _ms(600))
    assert [e.kind for e in events] == ["SOFT"]  # soft only; no hard yet
    assert seg.speaking()


def test_second_pause_can_soft_fire_again():
    seg = _segmenter()
    _feed(seg, [FRAME] * _ms(400))
    _feed(seg, [SILENT] * _ms(450))  # first SOFT
    _feed(seg, [FRAME] * _ms(400))  # speech resumes
    events = _feed(seg, [SILENT] * _ms(450))
    assert [e.kind for e in events] == ["SOFT"]


def test_hard_endpoint_at_900ms():
    seg = _segmenter()
    _feed(seg, [FRAME] * _ms(400))
    events = _feed(seg, [SILENT] * _ms(950))
    assert [e.kind for e in events] == ["SOFT", "HARD"]
    assert not seg.speaking()


# ------------------------------------------------------------- ceilings


def test_no_segment_exceeds_max_segment_ms():
    seg = _segmenter()
    events = _feed(seg, [FRAME] * _ms(20000))  # 20 s monologue
    assert events, "a 20 s monologue must be force-flushed"
    for event in events:
        assert len(event.audio) / 32.0 <= settings.seg_max_segment_ms + FRAME_MS
    assert events[0].reason == "max_segment"


def test_end_padding_preserves_trailing_audio_but_trims_dead_air():
    seg = _segmenter(end_pad_ms=250, hard_silence_ms=900)
    _feed(seg, [FRAME] * _ms(500))
    event = _feed(seg, [SILENT] * _ms(950))[-1]
    frames = [event.audio[i : i + 1024] for i in range(0, len(event.audio), 1024)]
    trailing_silence = 0
    for frame in reversed(frames):
        if frame != SILENT:
            break
        trailing_silence += 1
    # roughly end_pad_ms of silence kept, not the full 900+ ms
    assert trailing_silence * FRAME_MS <= 400
    assert trailing_silence > 0


# ------------------------------------------------------ confirmation mode


def test_confirmation_mode_lowers_the_onset_requirement():
    seg = _segmenter()
    seg.set_confirmation_mode(True)
    assert seg.min_speech_ms == settings.seg_min_speech_confirmation_ms
    # a 160 ms "yes" now registers where 250 ms would have rejected it
    _feed(seg, [FRAME] * _ms(160))
    assert seg.speaking()

    seg.set_confirmation_mode(False)
    assert seg.min_speech_ms == settings.seg_min_speech_ms


def test_force_end_flushes_current_segment():
    seg = _segmenter()
    _feed(seg, [FRAME] * _ms(400))
    event = seg.force_end()
    assert event is not None and event.kind == "HARD" and event.reason == "forced"
    assert not seg.speaking()
    assert seg.force_end() is None  # nothing left to flush


def test_pcm_to_wav_roundtrip():
    wav = pcm_to_wav(FRAME * 10)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert len(wav) > len(FRAME) * 10
