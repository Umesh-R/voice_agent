"""Semantic cache for recurring FAQ/company-info questions.

Uses a lightweight local embedding model (fastembed, ONNX-based -- no torch
dependency, small footprint) so the whole thing stays $0 marginal cost and
fits a budget CPU-only pod. Similarity search is brute-force cosine over the
cached entries, done in Python: plain `redis:7-alpine` (no RediSearch/vector
module) is enough for a company FAQ corpus of realistic size (tens to low
hundreds of Q&A pairs). If the corpus grows much larger, swap this for
RedisVL/Redis Stack vector search -- the public methods here would not need
to change.

Correctness controls (Phase 7):

- **Namespace + version**: entries live under
  `faq_cache:{namespace}:{version}:...`. Only the `generic_faq` namespace
  is ever semantically matched, and the version is a content hash of the
  FAQ source (the system prompt incl. corpus) -- editing the corpus
  changes the version, orphaning every stale entry instantly (TTL then
  garbage-collects them). TTL alone cannot detect source changes.

- **Eligibility**: anything conditioned on user state is excluded --
  `cache_eligible` refuses lookup/store while a booking (or pending
  confirmation) exists, because those answers may lean on conversation
  context. See semantic_cache_check / faq_answer.

- **Lexical guard**: a similarity hit is only served if the query and the
  cached question agree on negation, numbers, and policy-term classes
  (app/services/lexical_guard.py) -- embeddings alone are nearly blind to
  "with/without a fee" scale differences.

- **Observability**: every hit (served or guard-blocked) is logged with
  query, matched question, and score; lookups scoring within
  `semantic_cache_sample_window` of the threshold are pushed to a capped
  Redis list for weekly near-threshold review (GET /internal/cache-samples).
  The threshold itself stays config-driven -- tune it with
  scripts/cache_threshold_sweep.py, which emits a precision/recall curve.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from functools import lru_cache

import numpy as np
from redis.asyncio import Redis

from app.config import settings
from app.services.lexical_guard import lexical_guard

logger = logging.getLogger("semantic_cache")

GENERIC_FAQ_NAMESPACE = "generic_faq"
_SAMPLES_KEY = "faq_cache:samples"

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding

        _embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _embedder


def _embed(text: str) -> np.ndarray:
    (vec,) = list(_get_embedder().embed([text]))
    return np.asarray(vec, dtype=np.float32)


async def _embed_async(text: str) -> np.ndarray:
    """ONNX inference is blocking, CPU-bound work. The gateway runs a
    single uvicorn worker, so running it inline would stall every other
    session's audio frames for the duration -- not just this turn."""
    from app.observability import record_embed

    start = time.perf_counter()
    try:
        return await asyncio.to_thread(_embed, text)
    finally:
        record_embed((time.perf_counter() - start) * 1000)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
    return float(np.dot(a, b) / denom)


def _version_of(source_text: str) -> str:
    return hashlib.sha256(source_text.encode()).hexdigest()[:12]


@lru_cache
def source_version() -> str:
    """Content hash of the FAQ source; changes whenever the corpus or
    either modality's formatting contract does (both alter answers)."""
    from app.agent.prompts.system_prompt import (
        FAQ_SYSTEM_PROMPT_TEXT,
        FAQ_SYSTEM_PROMPT_VOICE,
    )

    return _version_of(FAQ_SYSTEM_PROMPT_TEXT + FAQ_SYSTEM_PROMPT_VOICE)


def normalize_question(question: str) -> str:
    """Modality-independent cache key basis: a spoken question and a typed
    one differ in whitespace, case, and trailing punctuation, not meaning.
    The stored answer is raw; modality formatting happens after retrieval
    (speech sanitization in the TTS adapter)."""
    collapsed = re.sub(r"\s+", " ", question).strip().lower()
    return collapsed.rstrip(" ?.!")


def cache_eligible(state: dict) -> bool:
    """Only user-state-free turns may read or write the generic_faq
    namespace: an active/paused booking or pending confirmation means the
    answer may be conditioned on this user's context."""
    return not state.get("booking_context") and not state.get("pending_action")


class SemanticCache:
    def __init__(
        self,
        redis: Redis,
        threshold: float | None = None,
        namespace: str = GENERIC_FAQ_NAMESPACE,
        version: str | None = None,
    ):
        self._redis = redis
        self._threshold = threshold or settings.semantic_cache_similarity_threshold
        self._namespace = namespace
        self._version = version or source_version()
        prefix = f"faq_cache:{self._namespace}:{self._version}"
        self._index_key = f"{prefix}:index"
        self._entry_prefix = f"{prefix}:entry:"

    async def lookup(self, question: str) -> str | None:
        query_vec = await _embed_async(normalize_question(question))
        entry_ids = await self._redis.smembers(self._index_key)

        best_score = -1.0
        best_entry: dict | None = None
        # One MGET rather than a GET per id: the index set carries no TTL
        # of its own, so it accumulates ids whose entries have expired, and
        # a per-id round trip made the lookup cost scale with the *dead*
        # population as much as the live one. Expired ids come back None
        # and are skipped exactly as before.
        keys = [self._entry_prefix + entry_id.decode() for entry_id in entry_ids]
        raws = await self._redis.mget(keys) if keys else []
        for raw in raws:
            if raw is None:
                continue
            entry = json.loads(raw)
            cached_vec = np.asarray(entry["embedding"], dtype=np.float32)
            score = _cosine_similarity(query_vec, cached_vec)
            if score > best_score:
                best_score, best_entry = score, entry

        if best_entry is None:
            return None

        over_threshold = best_score >= self._threshold
        served = over_threshold and lexical_guard(question, best_entry["question"])

        await self._maybe_sample(question, best_entry["question"], best_score, served)

        if not over_threshold:
            return None
        if not served:
            from app.observability.metrics import SEMANTIC_GUARD_BLOCK

            SEMANTIC_GUARD_BLOCK.inc()
            self._log_hit(question, best_entry["question"], best_score, served=False)
            return None

        self._log_hit(question, best_entry["question"], best_score, served=True)
        return best_entry["answer"]

    async def store(self, question: str, answer: str) -> None:
        entry_id = str(uuid.uuid4())
        vec = await _embed_async(normalize_question(question))
        entry = {
            "question": question,
            "answer": answer,
            "embedding": vec.tolist(),
            "created_at": time.time(),
        }
        key = self._entry_prefix + entry_id
        await self._redis.set(key, json.dumps(entry), ex=settings.semantic_cache_ttl_seconds)
        await self._redis.sadd(self._index_key, entry_id)

    def _log_hit(self, query: str, matched: str, score: float, served: bool) -> None:
        logger.info(
            json.dumps(
                {
                    "query": query,
                    "matched_question": matched,
                    "score": round(score, 4),
                    "threshold": self._threshold,
                    "served": served,
                    "namespace": self._namespace,
                    "version": self._version,
                },
                ensure_ascii=False,
            )
        )

    async def _maybe_sample(
        self, query: str, matched: str, score: float, served: bool
    ) -> None:
        """Near-threshold lookups are the interesting ones for tuning --
        keep a capped sample for weekly review."""
        if abs(score - self._threshold) > settings.semantic_cache_sample_window:
            return
        record = {
            "ts": time.time(),
            "query": query,
            "matched_question": matched,
            "score": round(score, 4),
            "threshold": self._threshold,
            "served": served,
        }
        await self._redis.lpush(_SAMPLES_KEY, json.dumps(record, ensure_ascii=False))
        await self._redis.ltrim(_SAMPLES_KEY, 0, settings.semantic_cache_sample_max_entries - 1)
        await self._redis.expire(_SAMPLES_KEY, settings.semantic_cache_sample_ttl_seconds)


async def fetch_cache_samples(redis: Redis, limit: int = 100) -> list[dict]:
    raw = await redis.lrange(_SAMPLES_KEY, 0, limit - 1)
    return [json.loads(entry) for entry in raw]
