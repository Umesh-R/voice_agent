"""Exercises the semantic cache against fakeredis. Requires network access
on first run only, to download the small fastembed ONNX model (cached
locally afterwards) -- if that's not available in your environment, this
test module will fail to collect; everything else in tests/ is unaffected.
"""

import pytest
from fakeredis import aioredis as fakeredis_aioredis

from app.services.semantic_cache import SemanticCache

pytest.importorskip("fastembed")


@pytest.fixture
async def cache():
    redis = fakeredis_aioredis.FakeRedis()
    # 0.72: matches app.config's default (0.75) with a small margin so this
    # test isn't flaky against minor embedding-version drift.
    yield SemanticCache(redis, threshold=0.72)
    await redis.aclose()


async def test_miss_on_empty_cache(cache):
    assert await cache.lookup("How do I book an appointment?") is None


async def test_exact_repeat_is_a_hit(cache):
    await cache.store("How do I book an appointment?", "Just tell me the doctor and time.")
    answer = await cache.lookup("How do I book an appointment?")
    assert answer == "Just tell me the doctor and time."


async def test_paraphrase_is_a_hit(cache):
    await cache.store(
        "What are your business hours?", "We're available 8 AM to 10 PM IST every day."
    )
    answer = await cache.lookup("When are you open?")
    assert answer == "We're available 8 AM to 10 PM IST every day."


async def test_unrelated_question_is_a_miss(cache):
    await cache.store("What are your business hours?", "8 AM to 10 PM IST.")
    answer = await cache.lookup("Can I cancel my appointment with Dr. Rao tomorrow?")
    assert answer is None
