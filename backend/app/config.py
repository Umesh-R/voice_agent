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
    tts_voice: str = "en-IN-NeerjaNeural"

    # STT transport (Phase 8): "http" calls the service directly (local
    # dev); "queue" pushes jobs through a Redis list so backlog is a real,
    # measurable signal -- KEDA scales STT pods on this list's length, and
    # the gateway sheds load above the depth ceiling by playing an
    # acknowledgment clip instead of leaving the user in silence.
    stt_transport: str = "http"  # "http" | "queue"
    stt_queue_name: str = "stt:queue"
    stt_queue_timeout_seconds: int = 30
    stt_queue_depth_ceiling: int = 10

    # Booking API
    booking_api_base_url: str = "http://localhost:8003"
    booking_api_key: str = "dev-key"
    # Client-side idempotency claim lifetime: retries of the same semantic
    # operation within this window are served the stored result.
    idempotency_ttl_seconds: int = 900

    # Slot validation (Phase 4). clinic_timezone governs business-hours
    # checks and is the fallback when the browser doesn't report a zone.
    # Open weekdays are Python weekday numbers (Mon=0 .. Sun=6), comma-sep.
    clinic_timezone: str = "Asia/Kolkata"
    booking_min_lead_minutes: int = 60
    booking_business_hour_start: int = 9
    booking_business_hour_end: int = 18
    booking_open_weekdays: str = "0,1,2,3,4"
    # How far ahead bookings are accepted. Doubles as the guard against a
    # model-invented year: with a window this short, a date that is off by
    # a year fails in either direction. It also bounds what a bare day of
    # month ("the 5th") can mean -- see _rewrite_bare_day in slot_parser.
    booking_max_horizon_days: int = 30

    # Explicit confirmation (Phase 5): unclear answers re-prompt until this
    # many failed attempts, then the proposal is abandoned unchanged.
    confirmation_max_attempts: int = 2

    # Degradation & handoff (Phase 6). Streaks are consecutive occurrences;
    # the turn-count trigger only fires while a booking is in progress (a
    # long FAQ chat alone is not a failure). Handoff packages are kept in a
    # capped Redis list for review/queries.
    tool_error_handoff_streak: int = 2
    router_unclassified_handoff_streak: int = 2
    handoff_turn_count_threshold: int = 12
    handoff_log_max_entries: int = 1000
    handoff_log_ttl_seconds: int = 2592000  # 30 days

    # Cache tuning. 0.75 calibrated against bge-small-en-v1.5 cosine
    # similarity (fastembed default model): FAQ paraphrases land ~0.75-0.78,
    # unrelated questions ~0.65-0.70. Re-tune if the embedding model changes.
    semantic_cache_similarity_threshold: float = 0.75
    semantic_cache_ttl_seconds: int = 86400
    # Lookups scoring within this window of the threshold are sampled to a
    # capped Redis list for weekly review (GET /internal/cache-samples).
    semantic_cache_sample_window: float = 0.05
    semantic_cache_sample_max_entries: int = 500
    semantic_cache_sample_ttl_seconds: int = 2592000  # 30 days
    tts_cache_ttl_seconds: int = 604800
    # edge-tts rate adjustment (e.g. "+10%"); part of the audio cache key.
    tts_speed: str = "+0%"

    # STT confidence gating (Phase 2). Tiers: >= high -> proceed;
    # [low, high) -> stake-dependent (see confidence_gate node); < low ->
    # re-prompt. Escalation counts are consecutive gated (re-prompted)
    # turns: at spell_offer_after the re-prompt offers spelled/digit-by-digit
    # input, at handoff_after the turn requests human handoff (Phase 6).
    #
    # Calibrated against the confidence stt-service actually reports:
    # clamp(length-weighted avg_logprob + 1) (stt-service/quality.py). On
    # faster-whisper base.en over browser-bitrate audio, measured on real
    # sessions, that lands much lower than the [0,1] range suggests --
    # clean short utterances score 0.79-0.94, but a perfectly correct
    # 3-word reply ("I quit booking", "Tuesday at two") routinely scores
    # 0.15-0.55 purely because short decodes have few tokens to average
    # over. The original 0.7/0.4 pair therefore graded correct
    # transcriptions as mid/low and re-prompted them -- worst on
    # confirmation turns, where mid alone is enough to gate.
    #
    # Note the honest limit: avg_logprob does not cleanly separate good
    # from bad at this length on base.en (a correct "I quit booking" can
    # score below a garbled one), so these are set to fire only on the
    # clearly-bad tail. If gating needs to be sharper than that, the fix
    # is a better-calibrated model (WHISPER_MODEL=small.en), not a
    # higher threshold.
    stt_confidence_high_threshold: float = 0.45
    stt_confidence_low_threshold: float = 0.15
    stt_low_confidence_spell_offer_after: int = 2
    stt_low_confidence_handoff_after: int = 3

    # /ws/session transport limits (Phase 2 of the chatbot conversion).
    # Concurrent turns per session are capped at 1 structurally: the
    # handler processes messages inline, so a second turn cannot start
    # while one is running.
    ws_idle_timeout_seconds: float = 120
    ws_max_session_seconds: float = 1800
    ws_max_audio_frames_per_second: int = 40

    # VAD segmentation (chatbot conversion Phase 4). All values are ms
    # except the thresholds (Silero frame probabilities). Confirmation
    # turns lower min_speech so a clipped "yes" isn't rejected as noise.
    vad_onset_threshold: float = 0.5
    vad_offset_threshold: float = 0.35
    seg_min_speech_ms: int = 250
    seg_min_speech_confirmation_ms: int = 150
    seg_preroll_ms: int = 400
    seg_end_pad_ms: int = 250
    seg_soft_silence_ms: int = 400
    seg_hard_silence_ms: int = 900
    seg_max_segment_ms: int = 12000

    # Confirmation turns get a stricter STT confidence floor than the
    # ordinary gate thresholds (chatbot conversion Phase 9).
    confirmation_confidence_floor: float = 0.5
    audit_log_max_entries: int = 5000
    audit_log_ttl_seconds: int = 7776000  # 90 days

    # Conversation trace store -- one record per turn, feeding the
    # read-only trace viewer (app/trace_viewer, port 8004). Records carry
    # transcripts and the agent's replies: the same data already in the
    # turn_trace log line, but a new surface, so keep the viewer
    # cluster-local like /internal/*.
    #
    # Sizing: a record with nodes and state deltas runs ~2-6 KB, so the
    # defaults below cap the store around 200 x 100 x 4 KB ~= 80 MB. The
    # node deltas dominate that, which is why state_delta.py truncates
    # strings at 200 chars and turn_context caps the node list at 64.
    # Re-do the arithmetic before raising trace_max_sessions.
    trace_store_enabled: bool = True
    trace_ttl_seconds: int = 604800  # 7 days, slid forward on each write
    trace_max_turns_per_session: int = 100
    trace_max_sessions: int = 200
    trace_viewer_poll_seconds: int = 5

    # Observability
    otel_exporter: str = "none"  # "none" | "console" | "otlp"
    otel_otlp_endpoint: str = "http://localhost:4318/v1/traces"
    otel_service_name: str = "voice-booking-gateway"
    session_replay_enabled: bool = False
    session_replay_ttl_seconds: int = 604800  # 7 days

    log_level: str = "INFO"

    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


settings = Settings()
