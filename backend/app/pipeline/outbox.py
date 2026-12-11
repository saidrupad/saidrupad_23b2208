"""Prioritised, single-writer WebSocket outbox.

Priority 0: control (interrupt, pong) - must never wait behind media.
Priority 1: TTS audio - latency critical.
Priority 2: UI events (VAD level, transcripts, stats).
Audio for a cancelled turn can be purged before it is written.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
from typing import Callable

from ..metrics import now_ms

log = logging.getLogger(__name__)

CONTROL, AUDIO, EVENT = 0, 1, 2


class Outbox:
    def __init__(self, send_text, send_bytes):
        self._send_text = send_text
        self._send_bytes = send_bytes
        self._q: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._seq = itertools.count()
        self.closed = False
        self.bytes_sent = 0

    def control(self, msg: dict, on_sent: Callable[[float], None] | None = None) -> None:
        self._put(CONTROL, ("json", msg, None, on_sent))

    def event(self, msg: dict) -> None:
        self._put(EVENT, ("json", msg, None, None))

    def audio(self, data: bytes, turn_id: int, on_sent: Callable[[float], None] | None = None) -> None:
        self._put(AUDIO, ("bin", data, turn_id, on_sent))

    def _put(self, prio: int, item: tuple) -> None:
        if not self.closed:
            self._q.put_nowait((prio, next(self._seq), item))

    def purge_turn(self, turn_id: int) -> int:
        """Drop queued (not yet written) audio of ``turn_id``. Returns the number dropped."""
        keep, dropped = [], 0
        while not self._q.empty():
            entry = self._q.get_nowait()
            if entry[2][0] == "bin" and entry[2][2] == turn_id:
                dropped += 1
            else:
                keep.append(entry)
        for e in keep:
            self._q.put_nowait(e)
        return dropped

    async def run(self) -> None:
        try:
            while True:
                _, _, (kind, payload, _turn, on_sent) = await self._q.get()
                if kind == "json":
                    await self._send_text(json.dumps(payload, separators=(",", ":")))
                    if on_sent is not None:
                        on_sent(now_ms())
                else:
                    await self._send_bytes(payload)
                    self.bytes_sent += len(payload)
                    if on_sent is not None:
                        on_sent(now_ms())
        finally:
            self.closed = True
