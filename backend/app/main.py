from __future__ import annotations

import asyncio
import logging
import signal
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException, Response, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from app.agent.checkpointer import close_checkpointer, init_checkpointer
from app.config import settings
from app.observability import init_tracing, render_metrics
# from app.services.handoff_log import HandoffLog  # handoff (disabled)
from app.services.redis_client import get_redis
from app.services.session_replay import SessionReplayStore
from app.services.audit_log import AuditLog
from app.session_ws import handle_session, is_draining, request_drain
from app.ws_handler import handle_voice_session

logging.basicConfig(level=settings.log_level)


async def _warm_models() -> None:
    """Load the local models before the pod reports ready.

    Both are lazily constructed at their first use -- the embedder inside
    a graph node, the VAD inside the first audio frame -- and both are
    blocking, CPU-bound loads. Left lazy, that cost lands in a user's turn
    and stalls the whole event loop while it happens; the gateway runs one
    uvicorn worker, so it stalls every *other* session too. Paying it here
    keeps /readyz false until the pod can actually serve a fast first turn.

    The two warm differently. `_get_embedder` memoizes a module-level
    instance, so this call *is* the load every later turn reuses. The VAD
    deliberately does not memoize -- Silero carries RNN state between
    frames, so sessions must not share one -- and this call warms the
    expensive shared part instead: importing torch, importing silero_vad,
    and initializing the onnxruntime provider.

    Each is best-effort: a text-only install has no `voice` extra, and a
    failure to pre-warm must not stop the gateway from starting -- both
    call sites still construct lazily and handle their own absence.
    """
    from app.services.semantic_cache import _get_embedder

    with suppress(Exception):
        await asyncio.to_thread(_get_embedder)
    with suppress(Exception):
        from app.audio.segmenter import load_silero_vad

        await asyncio.to_thread(load_silero_vad)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_tracing()
    await init_checkpointer()
    await _warm_models()
    # Graceful shutdown: on SIGTERM stop accepting new sessions while
    # in-flight turns finish. terminationGracePeriodSeconds must exceed
    # the longest turn (see deploy/k8s/gateway-deployment.yaml).
    with suppress(NotImplementedError, RuntimeError):  # no signals on Windows/threads
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, request_drain)
    yield
    await close_checkpointer()


app = FastAPI(title="Voice Booking Agent Gateway", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to the real frontend origin before production use
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz(response: Response) -> dict:
    """Readiness flips false while draining so the load balancer stops
    sending new sessions before the pod goes away."""
    if is_draining():
        response.status_code = 503
    return {"ready": not is_draining()}


@app.get("/internal/audit")
async def audit(limit: int = 50, thread_id: str | None = None) -> dict:
    """Audit records for state-changing booking operations, newest first.
    An operator must be able to reconstruct a booking decision entirely
    from these. Cluster-local only."""
    records = await AuditLog(get_redis()).fetch(limit=limit, thread_id=thread_id)
    return {"count": len(records), "audit": records}


@app.get("/metrics")
def metrics() -> Response:
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)


@app.get("/internal/sessions/{session_id}/replay")
async def session_replay(session_id: str, include_audio: bool = False) -> dict:
    """Internal debugging endpoint -- must not be exposed on the public
    ingress (the k8s Service only routes /ws and /healthz externally;
    keep /internal/* cluster-local)."""
    if not settings.session_replay_enabled:
        raise HTTPException(status_code=404, detail="session replay is disabled")
    store = SessionReplayStore(get_redis())
    turns = await store.fetch(session_id, include_audio=include_audio)
    if not turns:
        raise HTTPException(status_code=404, detail="no replay data for this session")
    return {"session_id": session_id, "turns": turns}


@app.get("/internal/cache-samples")
async def cache_samples(limit: int = 100) -> dict:
    """Near-threshold semantic-cache lookups (newest first), for the weekly
    review of borderline hits/misses -- the labeling source for the
    threshold-sweep harness. Cluster-local only."""
    from app.services.semantic_cache import fetch_cache_samples

    entries = await fetch_cache_samples(get_redis(), limit=limit)
    return {"count": len(entries), "samples": entries}


# handoff (disabled): nothing writes the log while the handoff node is
# unwired, so the endpoint is off too.
# @app.get("/internal/handoffs")
# async def handoffs(limit: int = 50) -> dict:
#     """Queryable handoff log, newest first -- the roadmap for what to fix
#     next. Cluster-local only, like the replay endpoint."""
#     entries = await HandoffLog(get_redis()).fetch(limit=limit)
#     return {"count": len(entries), "handoffs": entries}


@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket) -> None:
    """Legacy push-to-talk endpoint; superseded by /ws/session/{thread_id}
    and kept only until the Phase 4 voice-streaming cut-over."""
    await handle_voice_session(websocket)


@app.websocket("/ws/session/{thread_id}")
async def ws_session(websocket: WebSocket, thread_id: str) -> None:
    await handle_session(websocket, thread_id)
