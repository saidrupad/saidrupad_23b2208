"""FastAPI entrypoint: WebSocket /ws, health/metrics API, and the built React frontend."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .metrics import MetricsLog
from .pipeline.hub import ModelHub
from .pipeline.session import Session

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rva")


@asynccontextmanager
async def lifespan(app: FastAPI):
    hub = ModelHub(settings)
    app.state.hub = hub
    app.state.metrics = MetricsLog(settings.metrics_log_path)
    app.state.sessions = set()
    loader = asyncio.create_task(hub.load())
    yield
    loader.cancel()
    await hub.close()


app = FastAPI(title="Real-Time Multimodal Voice Agent", lifespan=lifespan)


@app.get("/api/health")
async def health():
    hub: ModelHub = app.state.hub
    status = "error" if hub.error else "ready" if hub.ready.is_set() else "loading"
    return JSONResponse({"status": status, "error": hub.error, "models": hub.describe() if status == "ready" else None,
                         "sessions": len(app.state.sessions)}, status_code=200 if status != "error" else 503)


@app.get("/api/metrics")
async def metrics():
    m: MetricsLog = app.state.metrics
    return {"turns": len(m.turns), "stats": m.stats(), "recent": m.turns[-20:]}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    hub: ModelHub = app.state.hub
    if not hub.ready.is_set():
        await ws.send_json({"type": "status", "state": "loading_models"})
        await hub.ready.wait()
    if hub.error:
        await ws.send_json({"type": "error", "message": f"model loading failed: {hub.error}"})
        await ws.close(code=1011)
        return
    session = Session(ws, hub, settings, app.state.metrics)
    app.state.sessions.add(session)
    log.info("session %s connected", session.id)
    try:
        await session.run()
    finally:
        app.state.sessions.discard(session)


if settings.frontend_dist.exists():
    app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")
