"""Headless client that behaves like the browser: streams microphone audio in real time (32 ms
frames, paced by the wall clock) and webcam frames (JPEG, server-controlled fps), receives TTS
audio and events, and simulates real-time playback.

All timestamps are taken on the client's monotonic clock, so end-to-end latencies include both
network directions (loopback here) and every server-side stage.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field

import numpy as np
import websockets

from backend.app.protocol import TTS_AUDIO, decode_tts, encode_audio, encode_video
from benchmarks.synthetic import encode_jpeg, render_scene

FRAME = 512          # samples per audio frame (32 ms @ 16 kHz)


def now() -> float:
    return time.perf_counter() * 1000.0


@dataclass
class TurnObs:
    turn_id: int | None = None
    t_first_audio: float | None = None
    t_last_audio: float | None = None
    audio_ms: float = 0.0
    text: str = ""
    user_text: str = ""
    end_msg: dict | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)


class BenchClient:
    def __init__(self, url: str = "ws://127.0.0.1:8000/ws"):
        self.url = url
        self.ws = None
        self.ready: dict | None = None
        self.events: list[tuple[float, dict]] = []
        self.turns: dict[int, TurnObs] = {}
        self.current: TurnObs | None = None
        self.interrupts: list[tuple[float, dict]] = []
        self.audio_after_interrupt: dict[int, int] = {}
        self.ignored_turns: set[int] = set()
        self.captions: list[tuple[float, dict]] = []
        self.keyframes: list[tuple[float, dict]] = []
        self.fps = 4.0
        self.scene = "red_circle"
        self.seq_a = 0
        self.seq_v = 0
        self._tasks: list[asyncio.Task] = []
        self._ready_evt = asyncio.Event()
        self.video_on = True
        self.rng = np.random.default_rng(0)
        # optional residual-echo simulation: received TTS audio is mixed back into the mic stream
        self.echo_gain = 0.0
        self.echo_delay_ms = 60.0
        self._echo_segs: list[tuple[float, np.ndarray]] = []   # (playback start ms, 16 kHz samples)
        self._echo_cursor = 0.0

    def _mix_echo(self, chunk: np.ndarray, t0_ms: float) -> None:
        """Add the echo that was audible while this frame (starting at t0_ms) was being captured."""
        n = len(chunk)
        keep = []
        for start, seg in self._echo_segs:
            end = start + len(seg) / 16.0
            if end <= t0_ms:
                continue                      # already played out
            keep.append((start, seg))
            a = int(round((t0_ms - start) * 16))
            lo, hi = max(a, 0), min(a + n, len(seg))
            if hi > lo:
                chunk[lo - a:hi - a] += seg[lo:hi]
        self._echo_segs = keep

    async def connect(self) -> None:
        self.ws = await websockets.connect(self.url, max_size=None, ping_interval=None)
        self._tasks.append(asyncio.create_task(self._reader()))
        await asyncio.wait_for(self._ready_evt.wait(), 120)
        self._tasks.append(asyncio.create_task(self._video_loop()))

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        if self.ws is not None:
            await self.ws.close()

    # ---- receive ---------------------------------------------------------------------------------
    async def _reader(self) -> None:
        async for msg in self.ws:
            t = now()
            if isinstance(msg, bytes):
                if msg and msg[0] == TTS_AUDIO:
                    turn_id, _seq, sr, _ts, pcm = decode_tts(msg)
                    if turn_id in self.ignored_turns:
                        self.audio_after_interrupt[turn_id] = self.audio_after_interrupt.get(turn_id, 0) + 1
                        continue
                    ob = self.turns.setdefault(turn_id, TurnObs(turn_id))
                    if ob.t_first_audio is None:
                        ob.t_first_audio = t
                    ob.t_last_audio = t
                    ob.audio_ms += len(pcm) / sr * 1000
                    if self.echo_gain > 0:
                        from scipy.signal import resample_poly
                        x = resample_poly(pcm.astype(np.float32) / 32768.0, 160, sr // 100).astype(np.float32)
                        # a player plays received audio back-to-back in real time; the echo reaches the
                        # mic echo_delay_ms after it is played
                        start = max(self._echo_cursor, t + self.echo_delay_ms)
                        self._echo_segs.append((start, x * self.echo_gain))
                        self._echo_cursor = start + len(x) / 16.0
                continue
            m = json.loads(msg)
            self.events.append((t, m))
            kind = m.get("type")
            if kind == "ready":
                self.ready = m
                self._ready_evt.set()
            elif kind == "video_rate":
                self.fps = float(m["fps"])
            elif kind == "assistant_start":
                ob = self.turns.setdefault(m["turn_id"], TurnObs(m["turn_id"]))
                ob.user_text = m.get("user_text", "")
                self.current = ob
            elif kind == "assistant_delta":
                self.turns.setdefault(m["turn_id"], TurnObs(m["turn_id"])).text += m["delta"]
            elif kind == "assistant_end":
                ob = self.turns.setdefault(m["turn_id"], TurnObs(m["turn_id"]))
                ob.end_msg = m
                ob.done.set()
            elif kind == "interrupt":
                self.interrupts.append((t, m))
                self._echo_segs.clear()       # the player flushes its queue, so the echo stops too
                self._echo_cursor = 0.0
                if m.get("turn_id") is not None:
                    self.ignored_turns.add(m["turn_id"])   # client drops any late audio of that turn
                await self.send_json({"type": "interrupt_ack", "turn_id": m.get("turn_id"), "flush_ms": 0.0})
            elif kind == "caption":
                self.captions.append((t, m))
            elif kind == "keyframe":
                self.keyframes.append((t, m))

    async def sync_clock(self, n: int = 8) -> float:
        """Estimate server_clock - client_clock from the min-RTT ping/pong (NTP-style)."""
        best = None
        for _ in range(n):
            t0 = now()
            await self.send_json({"type": "ping", "t_client": t0})
            while True:
                await asyncio.sleep(0.005)
                pongs = [m for _, m in self.events if m.get("type") == "pong" and m.get("t_client") == t0]
                if pongs:
                    break
            t1 = now()
            off = pongs[0]["t_server"] - (t0 + t1) / 2
            if best is None or t1 - t0 < best[0]:
                best = (t1 - t0, off)
        self.rtt_ms, self.clock_offset = best
        return self.clock_offset

    async def send_json(self, m: dict) -> None:
        if m.get("type") == "playback" and m.get("state") == "idle":
            self._echo_segs.clear()           # an idle player emits nothing, so there is no echo either
            self._echo_cursor = 0.0
        await self.ws.send(json.dumps(m))

    # ---- send ------------------------------------------------------------------------------------
    async def _video_loop(self) -> None:
        t0 = time.perf_counter()
        while True:
            if self.video_on:
                frame = render_scene(self.scene, time.perf_counter() - t0, self.rng)
                jpeg = encode_jpeg(frame)
                self.seq_v += 1
                await self.ws.send(encode_video(self.seq_v, now(), frame.shape[1], frame.shape[0], jpeg))
            await asyncio.sleep(1.0 / max(self.fps, 0.5))

    async def stream_audio(self, pcm_f32: np.ndarray, speech_end_sample: int | None = None,
                           speech_start_sample: int | None = None) -> dict:
        """Stream audio in real time. Returns client send times of the speech start / end samples."""
        pcm16 = None
        n = len(pcm_f32) // FRAME
        t_start = time.perf_counter()
        marks: dict = {}
        for i in range(n):
            target = t_start + (i + 1) * FRAME / 16000   # frame i is "captured" at the end of its 32 ms
            delay = target - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            ts = now()
            self.seq_a += 1
            chunk = pcm_f32[i * FRAME:(i + 1) * FRAME]
            if self._echo_segs:
                chunk = chunk.copy()
                self._mix_echo(chunk, ts - FRAME / 16.0)
            pcm16 = (np.clip(chunk, -1, 1) * 32767).astype(np.int16)
            await self.ws.send(encode_audio(self.seq_a, ts, pcm16))
            end = (i + 1) * FRAME
            if speech_start_sample is not None and "t_speech_start" not in marks and end > speech_start_sample:
                # frame containing the onset was sent now; onset itself was captured earlier within it
                marks["t_speech_start"] = ts - (end - speech_start_sample) / 16.0
            if speech_end_sample is not None and "t_speech_end" not in marks and end >= speech_end_sample:
                marks["t_speech_end"] = ts - (end - speech_end_sample) / 16.0
        return marks

    async def stream_silence(self, seconds: float) -> None:
        await self.stream_audio(np.zeros(int(seconds * 16000), np.float32))

    async def silence_until(self, cond, timeout: float) -> bool:
        """Keep the microphone stream alive (silence) until ``cond()`` is true."""
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            if cond():
                return True
            await self.stream_silence(0.064)
        return cond()

    def turn_after(self, t: float) -> TurnObs | None:
        """The first assistant turn whose audio started after client time t."""
        cands = [o for o in self.turns.values() if o.t_first_audio and o.t_first_audio > t
                 and o.turn_id not in self.ignored_turns]
        return min(cands, key=lambda o: o.t_first_audio) if cands else None
