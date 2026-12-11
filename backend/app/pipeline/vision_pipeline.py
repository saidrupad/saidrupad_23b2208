"""Phase 2 - video ingestion: latest-frame slot -> analyse -> keyframe selection -> scene memory,
with an asynchronous, priority-aware VLM captioner.

* Frames are never queued: a single slot holds the newest frame, older unprocessed frames are
  dropped (counted), so video can never build latency or memory pressure.
* The captioner only runs on keyframes, newest first, and yields the CPU while the LLM is
  generating a response. When the user starts talking it refreshes the caption of the newest
  keyframe so the scene description is fresh by the time the utterance ends.
"""
from __future__ import annotations

import asyncio
import base64
import logging
from typing import Callable

import cv2
import numpy as np

from ..config import Settings
from ..metrics import now_ms
from ..protocol import VideoFrame
from ..vision.keyframes import Keyframe, KeyframeSelector, RateController, analyze
from ..vision.scene import SceneMemory
from .events import CaptionReady, EventBus, KeyframeAdded

log = logging.getLogger(__name__)


class VisionPipeline:
    def __init__(self, settings: Settings, bus: EventBus, captioner, emit: Callable[[dict], None],
                 llm_busy: Callable[[], bool], user_speaking: Callable[[], bool]):
        self.s = settings
        self.bus = bus
        self.captioner = captioner
        self.emit = emit
        self.llm_busy = llm_busy
        self.user_speaking = user_speaking
        self.selector = KeyframeSelector(settings.keyframe_change_threshold, settings.keyframe_min_interval_s * 1000,
                                         settings.keyframe_max_interval_s * 1000, settings.keyframe_blur_threshold)
        self.rate = RateController(settings.video_fps_active, settings.video_fps_idle)
        self.scene = SceneMemory(settings.keyframe_buffer_size)
        self._slot: tuple[VideoFrame, float] | None = None
        self._frame_evt = asyncio.Event()
        self._caption_evt = asyncio.Event()
        self._kf_id = 0
        self.dropped = 0
        self.caption_stats = {"count": 0, "total_ms": 0.0, "last_ms": 0.0}
        self.bytes_in = 0

    # ---- ingestion ------------------------------------------------------------------------------
    def push(self, frame: VideoFrame, t_recv: float) -> None:
        self.selector.stats.frames_in += 1
        self.bytes_in += len(frame.jpeg)
        if self._slot is not None:
            self.dropped += 1
        self._slot = (frame, t_recv)
        self._frame_evt.set()

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await self._frame_evt.wait()
            self._frame_evt.clear()
            if self._slot is None:
                continue
            frame, t_recv = self._slot
            self._slot = None
            t0 = now_ms()
            bgr = await loop.run_in_executor(None, _decode, frame.jpeg)
            if bgr is None:
                continue
            feats = await loop.run_in_executor(None, analyze, bgr)
            self.selector.stats.analyze_ms_total += now_ms() - t0
            new_fps = self.rate.update(feats, t_recv, boost=self.user_speaking())
            if new_fps is not None:
                self.emit({"type": "video_rate", "fps": new_fps, "max_side": self.s.video_max_side})
            keep, reason, score = self.selector.consider(feats, t_recv)
            if keep:
                self._kf_id += 1
                kf = Keyframe(self._kf_id, t_recv, frame.jpeg, bgr, feats, reason, score)
                prev = self.scene.latest
                inherited = reason == "refresh" and prev is not None and prev.caption is not None
                if inherited:
                    # drift refresh without a semantic change: reuse the caption, skip the VLM entirely
                    kf.caption = prev.caption
                    self.caption_stats["inherited"] = self.caption_stats.get("inherited", 0) + 1
                self.scene.add(kf)
                self.bus.publish(KeyframeAdded(kf))
                self.emit({"type": "keyframe", "id": kf.id, "reason": reason, "score": round(score, 3),
                           "facts": kf.facts, "thumb": _thumb_b64(bgr), "analyze_ms": round(now_ms() - t0, 1),
                           "caption_inherited": inherited})
                if not inherited:
                    self._caption_evt.set()

    # ---- captioning ----------------------------------------------------------------------------
    def request_fresh_caption(self) -> None:
        """Called on speech start: make sure the newest keyframe gets a caption soon."""
        if self.scene.latest_uncaptioned() is not None:
            self._caption_evt.set()

    async def caption_loop(self) -> None:
        if self.captioner is None:
            return
        loop = asyncio.get_running_loop()
        while True:
            await self._caption_evt.wait()
            self._caption_evt.clear()
            # yield to the response pipeline: never compete with LLM decoding for the CPU
            while self.llm_busy():
                await asyncio.sleep(0.05)
            kf = self.scene.latest_uncaptioned()
            if kf is None:
                continue
            rgb = cv2.cvtColor(kf.bgr, cv2.COLOR_BGR2RGB)
            try:
                caption, timing = await loop.run_in_executor(None, self.captioner.caption, rgb)
            except Exception:
                log.exception("captioning failed")
                continue
            self.scene.set_caption(kf.id, caption)
            cs = self.caption_stats
            cs["count"] += 1
            cs["total_ms"] += timing["total_ms"]
            cs["last_ms"] = timing["total_ms"]
            self.bus.publish(CaptionReady(kf.id, caption, timing))
            self.emit({"type": "caption", "id": kf.id, "caption": caption, "timing": timing,
                       "note": self.scene.note()})
            if self.scene.latest_uncaptioned() is not None:
                self._caption_evt.set()  # a newer keyframe arrived meanwhile

    def stats(self) -> dict:
        d = self.selector.stats.as_dict()
        d.update(dropped_slot=self.dropped, fps=self.rate.fps, kb_in=round(self.bytes_in / 1024, 1),
                 captions=self.caption_stats["count"], captions_inherited=self.caption_stats.get("inherited", 0),
                 avg_caption_ms=round(self.caption_stats["total_ms"] / max(1, self.caption_stats["count"]), 1))
        return d


def _decode(jpeg: bytes) -> np.ndarray | None:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def _thumb_b64(bgr: np.ndarray) -> str:
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (160, max(1, int(160 * h / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""
