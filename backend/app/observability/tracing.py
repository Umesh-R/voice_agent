"""OpenTelemetry tracer setup.

Span layout per turn (one conversation = one trace-per-turn waterfall,
correlated by the `session_id` attribute on every `turn` span):

    turn
      +-- stt
      +-- route            (intent_router, includes any classifier llm call)
      |     +-- llm
      +-- llm              (faq_answer / booking_agent calls)
      +-- tool.<name>
      +-- tts

Exporter choice is config-driven (`OTEL_EXPORTER`): "none" leaves the
global no-op tracer in place (spans cost almost nothing), "console" prints
spans for local dev, "otlp" ships to `OTEL_OTLP_ENDPOINT`.
"""

from __future__ import annotations

import logging

from opentelemetry import trace

from app.config import settings

logger = logging.getLogger("observability")

_initialized = False


def init_tracing() -> None:
    """Install a real TracerProvider if an exporter is configured. Safe to
    call more than once; only the first call wins (OTel's global provider
    can only be set once per process)."""
    global _initialized
    if _initialized or settings.otel_exporter == "none":
        _initialized = True
        return

    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name})
    )
    if settings.otel_exporter == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    elif settings.otel_exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_otlp_endpoint))
        )
    else:
        logger.warning("Unknown OTEL_EXPORTER %r -- tracing disabled", settings.otel_exporter)
        _initialized = True
        return

    trace.set_tracer_provider(provider)
    _initialized = True


def get_tracer() -> trace.Tracer:
    """Resolved at call time so tests can install their own provider."""
    return trace.get_tracer("voice-booking-gateway")
