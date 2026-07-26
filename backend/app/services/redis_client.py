from functools import lru_cache

from redis.asyncio import Redis

from app.config import settings


@lru_cache
def get_redis() -> Redis:
    """Shared async Redis connection pool for the process."""
    return Redis.from_url(settings.redis_url, decode_responses=False)
