"""End-to-end: launch the server the documented way (uvicorn subprocess) and talk to it over a real
WebSocket - a typed turn, a spoken turn (VAD -> ASR -> LLM -> TTS), a barge-in and malformed input."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest
import soundfile as sf

from .conftest import DATA, ROOT, needs_models

pytestmark = [pytest.mark.e2e, pytest.mark.models, needs_models]
PORT = int(os.environ.get("E2E_PORT", "8765"))


@pytest.fixture(scope="module")
def server():
    env = {**os.environ, "PYTHONUNBUFFERED": "1",
           "METRICS_LOG_PATH": str(ROOT / "benchmarks" / "results" / "e2e_turns.jsonl")}
    log = open(ROOT / "benchmarks" / "results" / "e2e_server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1",
                             "--port", str(PORT)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    status = None
    while time.time() - t0 < 240:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=2) as r:
                status = json.loads(r.read()).get("status")
        except Exception:
            status = None
        if status in ("ready", "error") or proc.poll() is not None:
            break
        time.sleep(1)
    if status != "ready":
        proc.terminate()
        pytest.fail(f"server did not become ready (status={status})")
    yield f"ws://127.0.0.1:{PORT}/ws"
    proc.terminate()
    proc.wait(20)
    log.close()


async def _client(url):
    from benchmarks.client import BenchClient

    c = BenchClient(url)
    await c.connect()
    c.video_on = False
    await c.send_json({"type": "reset"})
    return c


def test_health_and_ui_served(server):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health") as r:
        h = json.loads(r.read())
    assert h["status"] == "ready" and h["models"]["llm"]
    if (ROOT / "frontend" / "dist" / "index.html").exists():
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/") as r:
            assert b"<div id=\"root\">" in r.read()


def test_typed_turn_streams_chunked_audio(server):
    async def run():
        from benchmarks.client import now
        c = await _client(server)
        try:
            t = now()
            await c.send_json({"type": "text_input", "text": "What is the capital of France?"})
            await c.silence_until(lambda: c.turn_after(t) is not None and c.turn_after(t).done.is_set(), 30)
            ob = c.turn_after(t)
            assert ob is not None and "paris" in ob.text.lower()
            assert ob.audio_ms > 300
            assert ob.end_msg["metrics"]["ttfab_from_speech_end_ms"] is not None
        finally:
            await c.close()
    asyncio.run(run())


def test_spoken_turn_and_barge_in(server):
    async def run():
        from benchmarks.client import now
        c = await _client(server)
        try:
            meta = json.loads((DATA / "utterances.json").read_text())
            item = next(m for m in meta if m["kind"] == "general")
            audio, _ = sf.read(DATA / "utterances" / item["file"], dtype="float32")
            lead = int(0.25 * 16000)
            pcm = np.concatenate([np.zeros(lead, np.float32), audio, np.zeros(1600, np.float32)])
            marks = await c.stream_audio(pcm, speech_start_sample=lead, speech_end_sample=lead + len(audio))
            t_end = marks["t_speech_end"]
            assert await c.silence_until(lambda: c.turn_after(t_end) is not None, 20)
            ob = c.turn_after(t_end)
            assert ob.user_text and ob.turn_id
            ttfab = ob.t_first_audio - t_end
            assert ttfab < 3000, ttfab                     # generous bound for CI machines; see benchmarks
            await c.silence_until(lambda: ob.done.is_set(), 30)
            await c.send_json({"type": "playback", "state": "idle"})
            await c.stream_silence(0.6)

            # barge-in: interrupt a long answer while it is being played
            t = now()
            await c.send_json({"type": "text_input", "text": "Tell me a long story about a dragon."})
            assert await c.silence_until(lambda: c.turn_after(t) is not None, 20)
            long_turn = c.turn_after(t)
            await c.stream_silence(0.8)
            n = len(c.interrupts)
            await c.stream_audio(pcm)
            await c.stream_silence(0.5)
            assert len(c.interrupts) > n
            t_int, msg = c.interrupts[n]
            assert msg["turn_id"] == long_turn.turn_id
            assert c.audio_after_interrupt.get(long_turn.turn_id, 0) == 0
            ev = next(m for _, m in reversed(c.events) if m.get("type") == "barge_in")
            assert ev["onset_to_cancel_ms"] < 300          # benchmarks report the distribution (< 150 ms)
        finally:
            await c.close()
    asyncio.run(run())


def test_malformed_input_does_not_kill_the_session(server):
    async def run():
        c = await _client(server)
        try:
            await c.ws.send(b"\x7f garbage")
            await c.ws.send("[1, 2, 3]")
            await c.ws.send("not json")
            await asyncio.wait_for(c.sync_clock(), 5)          # ping/pong still works
        finally:
            await c.close()
    asyncio.run(run())
