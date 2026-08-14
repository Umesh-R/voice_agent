"""Phase 7: semantic cache tuning -- lexical guard, namespacing/versioning,
eligibility, near-threshold sampling, the sweep harness math, and the
audio-cache key. Everything here runs offline: the embedder is faked
(test_semantic_cache.py exercises the real model)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fakeredis import FakeAsyncRedis
from prometheus_client import REGISTRY

import app.services.semantic_cache as sc
from app.agent.nodes.semantic_cache_check import semantic_cache_check
from app.services.cache_tuning import (
    ScoredPair,
    load_pairs,
    score_pairs,
    suggest_threshold,
    sweep,
)
from app.services.lexical_guard import lexical_guard
from app.services.semantic_cache import SemanticCache, cache_eligible, fetch_cache_samples
from app.services.tts_cache import TTSCache

# ------------------------------------------------------------ lexical guard


@pytest.mark.parametrize(
    "query,cached,allowed",
    [
        # benign paraphrases must pass
        ("When are you open?", "What are your business hours?", True),
        ("How can I schedule a visit?", "How do I book an appointment?", True),
        # negation asymmetry blocks
        ("Can I cancel same day?", "Can I cancel without a fee same day?", False),
        ("Is parking free?", "Is there no parking?", False),
        # quantity mismatch blocks
        ("Can I reschedule within 24 hours?", "Can I reschedule within 48 hours?", False),
        ("Can I book two appointments?", "Can I book an appointment?", False),
        # policy class present on one side only blocks...
        ("Can I cancel?", "Is there a cancellation fee?", False),
        ("Do you accept insurance?", "Do you accept walk-ins?", False),
        # ...but the same class through synonyms passes
        ("What does a visit cost?", "How much do you charge for a visit?", True),
        ("Is there a fee for cancelling?", "Do you charge for cancellation?", True),
    ],
)
def test_lexical_guard(query, cached, allowed):
    assert lexical_guard(query, cached) is allowed


# ------------------------------------------------------------- sweep math


SCORED = [
    ScoredPair(0.90, True),
    ScoredPair(0.80, True),
    ScoredPair(0.78, False),
    ScoredPair(0.60, False),
]


def test_sweep_counts_and_metrics():
    rows = sweep(SCORED, thresholds=[0.70, 0.79, 0.85])
    by_thr = {r["threshold"]: r for r in rows}
    assert by_thr[0.70]["tp"] == 2 and by_thr[0.70]["fp"] == 1
    assert by_thr[0.70]["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert by_thr[0.70]["recall"] == 1.0
    assert by_thr[0.79]["precision"] == 1.0 and by_thr[0.79]["recall"] == 1.0
    assert by_thr[0.85]["recall"] == 0.5


def test_suggest_threshold_picks_lowest_meeting_target():
    rows = sweep(SCORED, thresholds=[0.70, 0.79, 0.85])
    suggestion = suggest_threshold(rows, precision_target=0.98)
    assert suggestion["threshold"] == 0.79


def test_suggest_threshold_none_when_unreachable():
    rows = sweep([ScoredPair(0.9, False), ScoredPair(0.85, True)], thresholds=[0.8])
    assert suggest_threshold(rows, precision_target=0.98) is None


def test_score_pairs_with_fake_embedder():
    def embed(text: str) -> np.ndarray:
        return np.array([1.0, 0.0]) if "hours" in text else np.array([0.0, 1.0])

    scored = score_pairs(
        [
            {"a": "your hours?", "b": "opening hours?", "duplicate": True},
            {"a": "your hours?", "b": "refund policy?", "duplicate": False},
        ],
        embed,
    )
    assert scored[0].similarity == pytest.approx(1.0)
    assert scored[1].similarity == pytest.approx(0.0)


def test_example_labeled_pairs_file_is_valid():
    path = Path(__file__).resolve().parents[1] / "scripts" / "data" / "labeled_pairs.example.jsonl"
    pairs = load_pairs(path)
    assert len(pairs) >= 20
    assert all({"a", "b", "duplicate"} <= set(p) for p in pairs)
    assert {p["duplicate"] for p in pairs} == {True, False}


# ------------------------------------------------- cache with fake embedder


_VECS = {
    "default": np.array([0.0, 1.0], dtype=np.float32),
    "stored": np.array([1.0, 0.0], dtype=np.float32),
    "near": np.array([0.76, 0.6499], dtype=np.float32),  # cosine 0.76 vs stored
}


@pytest.fixture
def fake_embed(monkeypatch):
    def embed(text: str) -> np.ndarray:
        if "cancel" in text.lower() or text == "__stored__":
            return _VECS["stored"]
        if text == "__near__":
            return _VECS["near"]
        return _VECS["default"]

    monkeypatch.setattr(sc, "_embed", embed)
    return embed


def _cache(redis, version="vtest", threshold=0.75) -> SemanticCache:
    return SemanticCache(redis, threshold=threshold, version=version)


async def test_version_change_orphans_old_entries(fake_embed):
    redis = FakeAsyncRedis()
    await _cache(redis, version="v-old").store("__stored__", "old answer")
    assert await _cache(redis, version="v-old").lookup("__stored__") == "old answer"
    # same redis, new source version: the old namespace is invisible
    assert await _cache(redis, version="v-new").lookup("__stored__") is None


def test_source_version_tracks_content():
    assert sc._version_of("corpus A") != sc._version_of("corpus B")
    assert sc._version_of("corpus A") == sc._version_of("corpus A")


async def test_guard_blocks_confusable_hit_and_counts_it(fake_embed, caplog):
    redis = FakeAsyncRedis()
    cache = _cache(redis)
    await cache.store("Can I cancel same day?", "Yes, up to 2 hours before.")

    before = REGISTRY.get_sample_value("semantic_cache_guard_block_total") or 0.0
    with caplog.at_level("INFO", logger="semantic_cache"):
        answer = await cache.lookup("Can I cancel without a fee same day?")

    assert answer is None  # embeds identically, but the guard refuses
    assert (REGISTRY.get_sample_value("semantic_cache_guard_block_total") or 0.0) == before + 1
    logged = json.loads(caplog.records[-1].message)
    assert logged["served"] is False


async def test_served_hit_is_logged(fake_embed, caplog):
    redis = FakeAsyncRedis()
    cache = _cache(redis)
    await cache.store("Can I cancel my appointment?", "Yes, anytime.")
    with caplog.at_level("INFO", logger="semantic_cache"):
        answer = await cache.lookup("How do I cancel my appointment?")
    assert answer == "Yes, anytime."
    logged = json.loads(caplog.records[-1].message)
    assert logged["served"] is True
    assert logged["matched_question"] == "Can I cancel my appointment?"
    assert 0 <= logged["score"] <= 1


async def test_near_threshold_lookups_are_sampled(fake_embed):
    redis = FakeAsyncRedis()
    cache = _cache(redis)  # threshold 0.75, window 0.05
    await cache.store("__stored__", "the answer")

    await cache.lookup("__near__")  # cosine 0.76 -> inside the window
    await cache.lookup("something else entirely")  # cosine 0 -> outside

    samples = await fetch_cache_samples(redis)
    assert len(samples) == 1
    assert samples[0]["query"] == "__near__"
    assert samples[0]["served"] is True
    assert samples[0]["score"] == pytest.approx(0.76, abs=0.01)


# ---------------------------------------------------------- eligibility


@pytest.mark.parametrize(
    "state,eligible",
    [
        ({}, True),
        ({"booking_context": {}}, True),
        ({"booking_context": {"in_progress": True}}, False),
        ({"booking_context": {"in_progress": True, "paused": True}}, False),
        ({"pending_action": {"kind": "create"}}, False),
    ],
)
def test_cache_eligible(state, eligible):
    assert cache_eligible(state) is eligible


async def test_cache_check_node_skips_lookup_mid_booking(monkeypatch):
    class Boom:
        def __init__(self, *args, **kwargs):
            raise AssertionError("cache must not be touched mid-booking")

    monkeypatch.setattr("app.agent.nodes.semantic_cache_check.SemanticCache", Boom)
    result = await semantic_cache_check(
        {"user_utterance": "what are your hours", "booking_context": {"in_progress": True}}
    )
    assert result == {"cache_hit": False, "cache_answer": None}


async def test_faq_answer_does_not_store_mid_booking(monkeypatch):
    from types import SimpleNamespace

    class FakeLLM:
        async def ainvoke(self, _messages):
            return SimpleNamespace(content="an answer", usage_metadata=None)

    class Boom:
        def __init__(self, *args, **kwargs):
            raise AssertionError("cache must not be written mid-booking")

    monkeypatch.setattr("app.agent.nodes.faq_answer.get_llm", lambda: FakeLLM())
    monkeypatch.setattr("app.agent.nodes.faq_answer.SemanticCache", Boom)

    from app.agent.nodes.faq_answer import faq_answer

    result = await faq_answer(
        {
            "user_utterance": "what are your hours",
            "messages": [],
            "booking_context": {"in_progress": True, "paused": True},
        }
    )
    assert result["final_response_text"] == "an answer"


# ---------------------------------------------------------- audio cache


async def test_audio_cache_key_includes_speed():
    redis = FakeAsyncRedis()
    cache = TTSCache(redis)
    await cache.set("hello", "en-IN-NeerjaNeural", "+0%", b"normal-speed")
    assert await cache.get("hello", "en-IN-NeerjaNeural", "+0%") == b"normal-speed"
    assert await cache.get("hello", "en-IN-NeerjaNeural", "+10%") is None
    assert await cache.get("hello", "en-IN-SomethingElse", "+0%") is None
