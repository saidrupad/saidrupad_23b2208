"""Multi-turn context benchmark (spoken, end to end).

Every user turn is synthesised with a Piper test voice (not the assistant's voice) and streamed as
real-time microphone audio, so each turn goes through VAD -> ASR -> LLM (with history) -> TTS. Each
scenario starts from a fresh conversation (``reset``). The final answer must use information that is
only available from an earlier turn:

  name         a name given in turn 1, asked for after an unrelated turn
  number       a number to remember, asked for after an unrelated turn
  pronoun      "there" in turn 2 refers to the city answered in turn 1
  visual       a colour seen in an earlier scene, asked for after the camera shows something else
  control      the name question in a fresh conversation (must NOT contain the name): shows that the
               "name" result comes from conversation history, not from chance

    python -m benchmarks.bench_multiturn
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import backend.app  # noqa: E402,F401  (DLL import order on Windows)
from benchmarks.client import BenchClient, now  # noqa: E402
from benchmarks.gen_test_media import load_tts, synth  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"

SCENARIOS = [
    {"name": "name", "turns": [("Hi, my name is Maria.", None),
                               ("What do bees make?", None),
                               ("Do you remember my name?", None)],
     "expect": r"\bmaria\b"},
    {"name": "number", "turns": [("Please remember the number seventy two.", None),
                                 ("Tell me one fact about the moon.", None),
                                 ("What number did I ask you to remember?", None)],
     "expect": r"\b72\b|seventy[- ]two"},
    {"name": "pronoun", "turns": [("What is the capital of France?", None),
                                  ("What language do people speak there?", None)],
     "expect": r"\bfrench\b"},
    {"name": "visual", "turns": [("What color is the square?", "blue_square_triangle"),
                                 ("What do you see now?", "smiley"),
                                 ("What color was the square you saw before?", "smiley")],
     "expect": r"\bblue\b"},
    {"name": "control", "turns": [("Do you remember my name?", None)],
     "expect_not": r"\bmaria\b"},
]


async def wait_caption(c: BenchClient, since: float, timeout: float = 8.0) -> bool:
    t_end = time.perf_counter() + timeout
    while time.perf_counter() < t_end:
        if any(t > since for t, _ in c.captions):
            return True
        await c.stream_silence(0.064)
    return False


async def speak_turn(c: BenchClient, pcm: np.ndarray) -> dict:
    lead = int(0.25 * 16000)
    x = np.concatenate([np.zeros(lead, np.float32), pcm, np.zeros(int(0.1 * 16000), np.float32)])
    marks = await c.stream_audio(x, speech_start_sample=lead, speech_end_sample=lead + len(pcm))
    t_end = marks["t_speech_end"]
    ok = await c.silence_until(lambda: c.turn_after(t_end) is not None, 15.0)
    ob = c.turn_after(t_end)
    if not ok or ob is None:
        return {"error": "no_response"}
    await c.silence_until(lambda: ob.done.is_set(), 25.0)
    left = max(0.0, (ob.t_first_audio + ob.audio_ms) - now()) / 1000
    await c.stream_silence(min(left, 15.0) + 0.3)
    await c.send_json({"type": "playback", "state": "idle"})
    return {"asr": ob.user_text, "reply": ob.text, "ttfab_ms": round(ob.t_first_audio - t_end, 1)}


async def run(args) -> dict:
    tts = load_tts("vits-piper-en_US-ryan-medium")
    c = BenchClient(args.url)
    await c.connect()
    await c.send_json({"type": "hello", "client": "bench_multiturn"})
    results = []
    try:
        for sc in [s_ for _ in range(args.repeats) for s_ in SCENARIOS]:
            await c.send_json({"type": "reset"})
            await c.stream_silence(0.5)
            turns = []
            for text, scene in sc["turns"]:
                if scene and scene != c.scene:
                    t = now()
                    c.scene = scene
                    await c.stream_silence(0.3)
                    await wait_caption(c, t)
                await c.stream_silence(0.5)
                r = await speak_turn(c, synth(tts, text))
                turns.append({"said": text, "scene": scene, **r})
                print(f"  [{sc['name']}] user: {text!r} -> asr: {r.get('asr')!r}\n      assistant: {r.get('reply')!r}")
            final = (turns[-1].get("reply") or "").lower()
            if "expect" in sc:
                ok = bool(re.search(sc["expect"], final))
            else:
                ok = not re.search(sc["expect_not"], final) and bool(final)
            results.append({"scenario": sc["name"], "ok": ok, "turns": turns})
            print(f"{'PASS' if ok else 'FAIL'} {sc['name']}\n")
    finally:
        await c.close()
    per = {}
    for r in results:
        p_ = per.setdefault(r["scenario"], [0, 0])
        p_[0] += r["ok"]; p_[1] += 1
    return {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "repeats": args.repeats,
            "per_scenario": {k: f"{a}/{b}" for k, (a, b) in per.items()}, "scenarios": results,
            "passed": sum(r["ok"] for r in results), "total": len(results)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--label", default="local-cpu")
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()
    res = asyncio.run(run(args))
    print(f"per scenario: {res['per_scenario']}")
    print(f"{res['passed']}/{res['total']} multi-turn scenario runs passed")
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"multiturn_{args.label}.json"
    path.write_text(json.dumps(res, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
