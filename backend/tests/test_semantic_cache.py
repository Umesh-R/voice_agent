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


async def test_expired_entry_still_in_the_index_is_skipped(cache):
    """The :index set carries no TTL of its own, so ids outlive the entries
    they point at. The lookup must step over the resulting holes -- with
    MGET those arrive as None in the middle of the batch, not as a short
    result."""
    await cache.store("What are your business hours?", "8 AM to 10 PM IST.")
    await cache.store("Is parking available?", "Yes, free parking on site.")
    entry_ids = await cache._redis.smembers(cache._index_key)
    assert len(entry_ids) == 2

    # Expire one entry without touching the index, exactly as the TTL does.
    doomed = sorted(entry_ids)[0]
    await cache._redis.delete(cache._entry_prefix + doomed.decode())

    # The surviving entry is still reachable, and the dead id doesn't
    # poison the scan.
    assert await cache.lookup("Totally unrelated question about llamas") is None
    hits = [
        await cache.lookup("When are you open?"),
        await cache.lookup("Can I park there?"),
    ]
    assert any(hit is not None for hit in hits)
