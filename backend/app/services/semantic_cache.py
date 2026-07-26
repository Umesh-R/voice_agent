"""Semantic cache for recurring FAQ/company-info questions.

Uses a lightweight local embedding model (fastembed, ONNX-based -- no torch
dependency, small footprint) so the whole thing stays $0 marginal cost and
fits a budget CPU-only pod. Similarity search is brute-force cosine over the
cached entries, done in Python: plain `redis:7-alpine` (no RediSearch/vector
module) is enough for a company FAQ corpus of realistic size (tens to low
hundreds of Q&A pairs). If the corpus grows much larger, swap this for
RedisVL/Redis Stack vector search -- the public methods here would not need
to change.

Only the `faq` branch of the LangGraph graph reads/writes this cache.
Booking-transaction answers (user/date-specific) must never be cached here.
"""

from __future__ import annotations

import json
import time
import uuid

import numpy as np
from redis.asyncio import Redis

from app.config import settings

_INDEX_KEY = "faq_cache:index"
_ENTRY_KEY_PREFIX = "faq_cache:entry:"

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


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
    return float(np.dot(a, b) / denom)


class SemanticCache:
    def __init__(self, redis: Redis, threshold: float | None = None):
        self._redis = redis
        self._threshold = threshold or settings.semantic_cache_similarity_threshold

    async def lookup(self, question: str) -> str | None:
        query_vec = _embed(question)
        entry_ids = await self._redis.smembers(_INDEX_KEY)

        best_score = -1.0
        best_answer: str | None = None
        for entry_id in entry_ids:
            raw = await self._redis.get(_ENTRY_KEY_PREFIX + entry_id.decode())
            if raw is None:
                continue
            entry = json.loads(raw)
            cached_vec = np.asarray(entry["embedding"], dtype=np.float32)
            score = _cosine_similarity(query_vec, cached_vec)
            if score > best_score:
                best_score, best_answer = score, entry["answer"]

        if best_score >= self._threshold:
            return best_answer
        return None

    async def store(self, question: str, answer: str) -> None:
        entry_id = str(uuid.uuid4())
        vec = _embed(question)
        entry = {
            "question": question,
            "answer": answer,
            "embedding": vec.tolist(),
            "created_at": time.time(),
        }
        key = _ENTRY_KEY_PREFIX + entry_id
        await self._redis.set(key, json.dumps(entry), ex=settings.semantic_cache_ttl_seconds)
        await self._redis.sadd(_INDEX_KEY, entry_id)
