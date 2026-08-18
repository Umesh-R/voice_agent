"""Read-only conversation trace viewer -- a second uvicorn app on :8004.

Runs from the same image as the gateway but as its own process, so
browser polling never touches the latency-critical one. It reads Redis
directly rather than calling the gateway's /internal/* endpoints: it
needs no gateway state, and those endpoints are deliberately
cluster-local (the ingress routes only /ws to the gateway -- keep it that
way).

**This process issues no Redis writes and defines no non-GET routes.**
`tests/test_trace_viewer.py` asserts the second half structurally, by
walking `app.routes`; the first half is on you to keep true.

Reachability is the security model, same as /internal/*: do not put this
behind the public ingress. Trace records carry transcripts and the
agent's replies.

Run with:
    uvicorn app.trace_viewer.main:app --host 0.0.0.0 --port 8004
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.config import settings
from app.services.audit_log import AuditLog
from app.services.redis_client import get_redis
from app.services.trace_store import TraceStore

_STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Conversation Trace Viewer", docs_url=None, redoc_url=None)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/api/config")
def config() -> dict:
    """So the page carries no hardcoded constants of its own."""
    return {
        "poll_seconds": settings.trace_viewer_poll_seconds,
        "ttl_days": round(settings.trace_ttl_seconds / 86400, 1),
        "max_turns": settings.trace_max_turns_per_session,
        "max_sessions": settings.trace_max_sessions,
        "trace_store_enabled": settings.trace_store_enabled,
    }


@app.get("/api/conversations")
async def conversations(limit: int = 50, offset: int = 0) -> dict:
    sessions = await TraceStore(get_redis()).list_sessions(limit=limit, offset=offset)
    return {"count": len(sessions), "conversations": sessions}


@app.get("/api/conversations/{session_id}")
async def conversation(session_id: str) -> dict:
    store = TraceStore(get_redis())
    turns = await store.fetch(session_id)
    if not turns:
        raise HTTPException(status_code=404, detail="no trace data for this session")
    return {
        "session_id": session_id,
        "summary": await store.summary(session_id) or {},
        "turns": turns,
    }


@app.get("/api/conversations/{session_id}/audit")
async def conversation_audit(session_id: str, limit: int = 50) -> dict:
    """Booking decisions for this conversation.

    Joins to the conversation by thread_id and to an individual turn by
    turn_id -- which is why the trace record stores turn_id alongside
    turn_idx, since neither record carried both before.
    """
    records = await AuditLog(get_redis()).fetch(limit=limit, thread_id=session_id)
    return {"count": len(records), "audit": records}


@app.get("/")
def index() -> FileResponse:
    # A stale viewer page is a silent bug that looks like a backend one,
    # so it is served no-store for the same reason frontend/nginx-dev.conf
    # does it.
    return FileResponse(
        _STATIC / "index.html", headers={"Cache-Control": "no-store, must-revalidate"}
    )
