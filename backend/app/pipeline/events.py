"""Typed events and a minimal async publish/subscribe bus.

Ingestion (audio/vision pipelines) only *publishes*; inference/rendering (turn manager, UI
notifier, metrics) only *subscribe*. Each subscriber gets its own queue and consumer task, so a
slow subscriber never blocks ingestion.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)


@dataclass(slots=True)
class SpeechStarted:
    t_ms: float            # decision time (server)
    onset_ms: float        # server time of the first voiced window
    onset_client_ms: float
    barge_in: bool


@dataclass(slots=True)
class SpeechPaused:
    t_ms: float
    last_voiced_ms: float
    last_voiced_client_ms: float
    partial: str                 # final-quality transcript from the shadow ASR stream
    t_ready_ms: float = 0.0      # when that transcript was available


@dataclass(slots=True)
class SpeechResumed:
    t_ms: float


@dataclass(slots=True)
class SpeechEnded:
    t_ms: float                  # endpoint decision time
    last_voiced_ms: float
    last_voiced_client_ms: float
    text: str
    asr_final_ms: float          # time ASR finalisation completed
    duration_ms: float


@dataclass(slots=True)
class PartialTranscript:
    text: str
    t_ms: float


@dataclass(slots=True)
class KeyframeAdded:
    keyframe: Any


@dataclass(slots=True)
class CaptionReady:
    keyframe_id: int
    caption: str
    timing: dict = field(default_factory=dict)


Handler = Callable[[Any], Awaitable[None]]


class EventBus:
    def __init__(self) -> None:
        self._subs: list[tuple[asyncio.Queue, Handler, tuple[type, ...]]] = []
        self._tasks: list[asyncio.Task] = []

    def subscribe(self, handler: Handler, *types: type) -> None:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.append((q, handler, types))
        self._tasks.append(asyncio.create_task(self._consume(q, handler), name=f"sub:{handler.__qualname__}"))

    def publish(self, event: Any) -> None:
        for q, _, types in self._subs:
            if not types or isinstance(event, types):
                q.put_nowait(event)

    async def _consume(self, q: asyncio.Queue, handler: Handler) -> None:
        while True:
            ev = await q.get()
            try:
                await handler(ev)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("event handler %s failed on %s", handler.__qualname__, type(ev).__name__)

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
