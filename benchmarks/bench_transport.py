"""Phase 1 benchmark: WebSocket transport robustness against a running server.

Scenarios (each over a real WebSocket to ``/ws``, audio = 4 recorded utterances separated by silence):

  baseline      frames sent in real time (32 ms cadence)
  jitter        every frame delayed by a random 0-120 ms, plus a 400 ms stall-then-burst every 2 s
                (Wi-Fi / mobile uplink behaviour); arrival order is preserved, as TCP guarantees
  loss_2pct     2 % of audio frames never sent (simulates a client-side capture drop); the server must
                count them as sequence gaps and keep segmenting speech
  malformed     garbage binary, truncated headers, unknown frame types, invalid JSON, a huge text message:
                the connection must survive (ping still answered) and the errors must be counted
  reconnect     socket dropped abruptly mid-utterance, then a new connection: time to ``ready`` and a full
                voice turn on the new session; server health checked afterwards
  concurrent    two sessions streaming at the same time: both must segment their speech

    python -m benchmarks.bench_transport
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.protocol import encode_audio  # noqa: E402

DATA = ROOT / "benchmarks" / "data"
RESULTS = ROOT / "benchmarks" / "results"
FRAME = 512


def now() -> float:
    return time.perf_counter() * 1000


def build_audio(n_utts: int = 4, gap_s: float = 1.6) -> tuple[np.ndarray, int]:
    meta = json.loads((DATA / "utterances.json").read_text())
    parts = [np.zeros(int(0.5 * 16000), np.float32)]
    for m in meta[:n_utts]:
        x, _ = sf.read(DATA / "utterances" / m["file"], dtype="float32")
        parts += [x, np.zeros(int(gap_s * 16000), np.float32)]
    return np.concatenate(parts), n_utts


class RawSession:
    def __init__(self, url: str):
        self.url = url
        self.events: list[tuple[float, dict]] = []
        self.ws = None
        self._reader_task = None
        self.ready = asyncio.Event()
        self.t_connect = 0.0
        self.t_ready = 0.0

    async def open(self) -> None:
        self.t_connect = now()
        self.ws = await websockets.connect(self.url, max_size=None, ping_interval=None)
        self._reader_task = asyncio.create_task(self._reader())
        await asyncio.wait_for(self.ready.wait(), 60)
        await self.send({"type": "reset"})

    async def _reader(self) -> None:
        try:
            async for msg in self.ws:
                if isinstance(msg, bytes):
                    continue
                m = json.loads(msg)
                self.events.append((now(), m))
                if m.get("type") == "ready":
                    self.t_ready = now()
                    self.ready.set()
        except websockets.ConnectionClosed:
            pass

    async def send(self, m: dict) -> None:
        await self.ws.send(json.dumps(m))

    def count(self, kind: str) -> int:
        return sum(1 for _, m in self.events if m.get("type") == kind)

    def last_stats(self) -> dict:
        return next((m for _, m in reversed(self.events) if m.get("type") == "stats"), {})

    async def ping(self, timeout: float = 2.0) -> float | None:
        n = self.count("pong")
        t = now()
        await self.send({"type": "ping", "t_client": t})
        while now() - t < timeout * 1000:
            if self.count("pong") > n:
                return now() - t
            await asyncio.sleep(0.005)
        return None

    async def stream(self, pcm: np.ndarray, jitter_ms: float = 0.0, burst_every_s: float = 0.0,
                     drop_p: float = 0.0, rng=None, stop_after_s: float | None = None) -> dict:
        """Send PCM as 32 ms frames paced by capture time; optional jitter / stall-burst / drops."""
        rng = rng or np.random.default_rng(0)
        n = len(pcm) // FRAME
        t0 = time.perf_counter()
        sent = dropped = 0
        next_stall = burst_every_s
        for i in range(n):
            cap_t = (i + 1) * FRAME / 16000
            if stop_after_s is not None and cap_t > stop_after_s:
                break
            delay = jitter_ms / 1000 * rng.random() if jitter_ms else 0.0
            if burst_every_s and cap_t >= next_stall:
                delay += 0.4                      # uplink stalls 400 ms, then everything queued flushes
                next_stall += burst_every_s
            target = t0 + cap_t + delay
            wait = target - time.perf_counter()
            if wait > 0:
                await asyncio.sleep(wait)
            if drop_p and rng.random() < drop_p:
                dropped += 1
                continue
            frame = (np.clip(pcm[i * FRAME:(i + 1) * FRAME], -1, 1) * 32767).astype(np.int16)
            await self.ws.send(encode_audio(i + 1, (t0 + cap_t) * 1000, frame))
            sent += 1
        return {"sent": sent, "dropped": dropped}

    async def close(self) -> None:
        if self._reader_task:
            self._reader_task.cancel()
        if self.ws is not None:
            await self.ws.close()


async def wait_quiet(s: RawSession, seconds: float = 2.5) -> None:
    """Let the last utterance finish (endpoint + any reply) and the 1 s stats tick arrive."""
    await asyncio.sleep(seconds)


async def scenario_stream(url: str, name: str, **kw) -> dict:
    pcm, n_utts = build_audio()
    s = RawSession(url)
    await s.open()
    try:
        r = await s.stream(pcm, rng=np.random.default_rng(3), **kw)
        await wait_quiet(s)
        st = s.last_stats().get("audio", {})
        res = {"scenario": name, "utterances": n_utts, "speech_end_events": s.count("speech_end"),
               "transcripts": s.count("transcript_final"), "frames_sent": r["sent"], "frames_dropped": r["dropped"],
               "server_frames": st.get("frames"), "server_gaps": st.get("gaps"),
               "frame_accounting_ok": st.get("frames") == r["sent"] and st.get("gaps") == r["dropped"],
               "ping_rtt_ms": await s.ping()}
        res["ok"] = res["speech_end_events"] == n_utts and res["frame_accounting_ok"]
        return res
    finally:
        await s.close()


async def scenario_malformed(url: str) -> dict:
    s = RawSession(url)
    await s.open()
    try:
        bad = [b"", b"\x01", b"\x01\x00\x00", b"\x7f" + os.urandom(64), os.urandom(300),
               b"\x02" + b"\x00" * 5,                        # truncated video header
               b"\x01" + b"\x00" * 12 + b"\x00",            # audio with an odd number of PCM bytes
               ]
        for b in bad:
            await s.ws.send(b)
        invalid_text = ["not json", "[1,2,3]", "x" * 200_000]
        # valid JSON objects the server should silently ignore (not errors)
        ignorable = ["{\"type\": 5}", "{}", json.dumps({"type": "text_input", "text": ""}),
                     json.dumps({"type": "unknown_kind"})]
        for t in invalid_text + ignorable:
            await s.ws.send(t)
        await asyncio.sleep(1.5)
        rtt = await s.ping()
        # the session must still work: a real utterance after the garbage is still segmented
        pcm, _ = build_audio(1)
        await s.stream(pcm)
        await wait_quiet(s)
        st = s.last_stats()
        res = {"scenario": "malformed", "malformed_sent": len(bad) + len(invalid_text),
               "ignorable_sent": len(ignorable), "connection_alive": rtt is not None,
               "ping_rtt_ms": rtt, "protocol_errors_counted": st.get("protocol_errors"),
               "speech_end_after_garbage": s.count("speech_end")}
        res["ok"] = (res["connection_alive"] and res["speech_end_after_garbage"] == 1
                     and res["protocol_errors_counted"] == res["malformed_sent"])
        return res
    finally:
        await s.close()


def health(base: str) -> dict:
    with urllib.request.urlopen(base + "/api/health", timeout=5) as r:
        return json.loads(r.read())


async def scenario_reconnect(url: str, base: str) -> dict:
    pcm, _ = build_audio(2)
    s = RawSession(url)
    await s.open()
    await s.stream(pcm, stop_after_s=1.2)          # cut mid-utterance
    s._reader_task.cancel()
    s.ws.transport.abort() if hasattr(s.ws, "transport") else await s.ws.close()   # no closing handshake
    await asyncio.sleep(0.5)
    s2 = RawSession(url)
    t = now()
    await s2.open()
    t_ready = s2.t_ready - t
    try:
        await s2.stream(pcm)
        await wait_quiet(s2, 4.0)
        res = {"scenario": "reconnect", "reconnect_to_ready_ms": round(t_ready, 1),
               "speech_end_events": s2.count("speech_end"), "assistant_turns": s2.count("assistant_end"),
               "health_after": health(base).get("status")}
        res["ok"] = res["speech_end_events"] == 2 and res["health_after"] == "ready"
        return res
    finally:
        await s2.close()


async def scenario_concurrent(url: str) -> dict:
    pcm, n = build_audio(2)
    a, b = RawSession(url), RawSession(url)
    await a.open()
    await b.open()
    try:
        await asyncio.gather(a.stream(pcm), b.stream(pcm, rng=np.random.default_rng(9)))
        await wait_quiet(a, 4.0)
        res = {"scenario": "concurrent_2", "utterances_each": n,
               "speech_end_a": a.count("speech_end"), "speech_end_b": b.count("speech_end"),
               "max_vad_ms_a": a.last_stats().get("audio", {}).get("max_vad_ms"),
               "max_vad_ms_b": b.last_stats().get("audio", {}).get("max_vad_ms")}
        res["ok"] = res["speech_end_a"] == n and res["speech_end_b"] == n
        return res
    finally:
        await a.close()
        await b.close()


async def main_async(args) -> dict:
    base = args.url.replace("ws://", "http://").rsplit("/ws", 1)[0]
    out = []
    out.append(await scenario_stream(args.url, "baseline"))
    out.append(await scenario_stream(args.url, "jitter", jitter_ms=120, burst_every_s=2.0))
    out.append(await scenario_stream(args.url, "loss_2pct", drop_p=0.02))
    out.append(await scenario_malformed(args.url))
    out.append(await scenario_reconnect(args.url, base))
    out.append(await scenario_concurrent(args.url))
    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "scenarios": out,
            "passed": sum(r["ok"] for r in out), "total": len(out)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--label", default="local-cpu")
    args = ap.parse_args()
    res = asyncio.run(main_async(args))
    for r in res["scenarios"]:
        print(("PASS " if r["ok"] else "FAIL ") + json.dumps(r))
    print(f"\n{res['passed']}/{res['total']} scenarios passed")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"transport_{args.label}.json"
    path.write_text(json.dumps(res, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
