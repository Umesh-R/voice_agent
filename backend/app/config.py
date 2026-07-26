from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    anthropic_api_key: str = ""
    llm_model: str = "claude-haiku-4-5"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    # STT / TTS services
    stt_service_url: str = "http://localhost:8001"
    tts_service_url: str = "http://localhost:8002"
    tts_voice: str = "en_US-lessac-medium"

    # Booking API
    booking_api_base_url: str = "http://localhost:8003"
    booking_api_key: str = "dev-key"

    # Cache tuning. 0.75 calibrated against bge-small-en-v1.5 cosine
    # similarity (fastembed default model): FAQ paraphrases land ~0.75-0.78,
    # unrelated questions ~0.65-0.70. Re-tune if the embedding model changes.
    semantic_cache_similarity_threshold: float = 0.75
    semantic_cache_ttl_seconds: int = 86400
    tts_cache_ttl_seconds: int = 604800

    log_level: str = "INFO"

    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


settings = Settings()
