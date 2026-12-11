"""One WebSocket connection = one Session. Wires ingestion, inference and rendering together.

    reader ──audio──> AudioPipeline ──┐
           ──video──> VisionPipeline ─┼─> EventBus ──> TurnManager ──> Outbox ──> writer
           ──json───> control         ┘            └─> (UI events)
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid

from starlette.websockets import WebSocket, WebSocketDisconnect

from ..config import Settings
from ..metrics import MetricsLog, now_ms
from ..protocol import AudioFrame, ProtocolError, VideoFrame, decode_client_frame
from .audio_pipeline import AudioPipeline
from .events import EventBus, PartialTranscript, SpeechEnded, SpeechPaused, SpeechResumed, SpeechStarted
from .hub import ModelHub
from .outbox import Outbox
from .turn_manager import TurnManager
from .vision_pipeline import VisionPipeline

log = logging.getLogger(__name__)


MAX_CONTROL_BYTES = 16_384   # control messages are small JSON objects; anything larger is rejected


class Session:
    def __init__(self, ws: WebSocket, hub: ModelHub, settings: Settings, metrics_log: MetricsLog):
        self.id = uuid.uuid4().hex[:8]
        self.ws = ws
        self.hub = hub
        self.s = settings
        self.out = Outbox(ws.send_text, ws.send_bytes)
        self.bus = EventBus()
        self.started = time.time()
        self.protocol_errors = 0
        self.turns = TurnManager(settings, hub.llm, hub.tts, hub.tts_pool, self.out, metrics_log,
                                 scene_note=lambda: self.vision.scene.note(),
                                 latest_jpeg=lambda: self.vision.scene.latest.jpeg if self.vision.scene.latest else None,
                                 on_speech_start=lambda: self.vision.request_fresh_caption())
        self.audio = AudioPipeline(settings, self.bus, hub.asr, self.out.event, self.turns.assistant_active,
                                   self.turns.far_end_level)
        self.vision = VisionPipeline(settings, self.bus, hub.captioner, self.out.event, self.turns.llm_busy,
                                     lambda: self.turns.user_speaking)

    async def run(self) -> None:
        self.bus.subscribe(self.turns.on_event, SpeechStarted, SpeechPaused, SpeechResumed, SpeechEnded,
                           PartialTranscript)
        tasks = [
            asyncio.create_task(self.out.run(), name="writer"),
            asyncio.create_task(self.audio.run(), name="audio"),
            asyncio.create_task(self.vision.run(), name="vision"),
            asyncio.create_task(self.vision.caption_loop(), name="captioner"),
            asyncio.create_task(self._stats_loop(), name="stats"),
        ]
        self.out.control({"type": "ready", "session_id": self.id, "server_time_ms": now_ms(),
                          "sample_rate_in": self.s.sample_rate, "tts_sample_rate": self.hub.tts.sample_rate,
                          "video": {"fps": self.s.video_fps_active, "max_side": self.s.video_max_side, "quality": 0.7},
                          "models": self.hub.describe(),
                          "vad": {"start": self.s.vad_start_threshold, "end": self.s.vad_end_threshold,
                                  "speculative_ms": self.s.vad_speculative_silence_ms,
                                  "endpoint_ms": self.s.vad_endpoint_silence_ms}})
        reader = asyncio.create_task(self._reader(), name="reader")
        try:
            done, _ = await asyncio.wait([reader, *tasks], return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                    log.error("session %s task %s crashed: %r", self.id, t.get_name(), t.exception())
        finally:
            for t in [reader, *tasks]:
                t.cancel()
            await self.turns.close()
            await self.bus.close()
            self.audio.close()
            log.info("session %s closed", self.id)

    async def _reader(self) -> None:
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            t = now_ms()
            data = msg.get("bytes")
            if data is not None:
                try:
                    frame = decode_client_frame(data)
                except ProtocolError as e:
                    self.protocol_errors += 1
                    if self.protocol_errors < 20:
                        log.warning("bad frame: %s", e)
                    continue
                if isinstance(frame, AudioFrame):
                    self.audio.push(frame, t)
                elif isinstance(frame, VideoFrame):
                    self.vision.push(frame, t)
                continue
            text = msg.get("text")
            if text:
                try:
                    if len(text) > MAX_CONTROL_BYTES:
                        raise ValueError(f"control message too large ({len(text)} bytes)")
                    m = json.loads(text)
                    if not isinstance(m, dict):
                        raise TypeError(f"control message must be a JSON object, got {type(m).__name__}")
                    self._control(m, t)
                except (ValueError, KeyError, TypeError, AttributeError) as e:
                    self.protocol_errors += 1
                    if self.protocol_errors < 20:
                        log.warning("bad control message: %s", e)

    def _control(self, m: dict, t: float) -> None:
        kind = m.get("type")
        if kind == "ping":
            self.out.control({"type": "pong", "t_client": m.get("t_client"), "t_server": t})
        elif kind == "playback":
            self.turns.on_playback(m.get("state", ""))
        elif kind == "interrupt_ack":
            log.info("client flushed playback for turn %s (%.1f ms after receipt)", m.get("turn_id"),
                     m.get("flush_ms", -1))
        elif kind == "text_input" and m.get("text"):
            self.turns.submit_text(str(m["text"])[:500])
        elif kind == "reset":
            self.turns.reset()
            self.out.event({"type": "reset_done"})
        elif kind == "hello":
            log.info("session %s client hello: %s", self.id, m.get("client", "?"))

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            a = self.audio.stats
            self.out.event({
                "type": "stats",
                "audio": {"frames": a["frames"], "gaps": a["gaps"], "windows": a["windows"],
                          "avg_vad_ms": round(a["vad_ms_total"] / max(1, a["windows"]), 3),
                          "max_vad_ms": round(a["max_vad_ms"], 3), "echo_gated": a["echo_gated"]},
                "video": self.vision.stats(),
                "speculation": self.turns.spec,
                "bytes_out": self.out.bytes_sent,
                "protocol_errors": self.protocol_errors,
            })
