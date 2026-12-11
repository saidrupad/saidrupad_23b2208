"""Phase 4 benchmark - barge-in (interruption) latency and robustness.

    python benchmarks/bench_bargein.py --runs 20          # server must be running

Each run: ask for a long answer, let it play for 0.6-1.4 s (random), then start talking over it.

  onset -> interrupt received  : capture time of the first interrupting speech sample until the
                                 client receives the "interrupt" control message. The client flushes
                                 its playback buffer on receipt, so this is the user-perceived
                                 "assistant stops talking" latency (plus the browser's flush, ~1 ms).
  server detect / cancel       : server-side VAD decision delay and the time to cancel the LLM+TTS task.
  stale audio after interrupt  : TTS frames of the cancelled turn that still arrived (should be 0).

An echo phase then replays the assistant's own audio into the microphone at -20 dB (residual echo
after browser AEC) and counts false interruptions.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.metrics import summarize  # noqa: E402
from benchmarks.client import BenchClient, now  # noqa: E402

DATA = ROOT / "benchmarks" / "data"
RESULTS = ROOT / "benchmarks" / "results"
LONG_PROMPTS = ["Tell me a long story about a dragon and a brave knight.",
                "Explain in detail how airplanes are able to fly.",
                "Describe your perfect weekend in as much detail as you can."]


async def ask_text(c: BenchClient, text: str):
    t = now()
    await c.send_json({"type": "text_input", "text": text})
    ok = await c.silence_until(lambda: c.turn_after(t) is not None, 15.0)
    return c.turn_after(t) if ok else None


async def run(args) -> dict:
    meta = json.loads((DATA / "utterances.json").read_text())
    interrupters = [m for m in meta if m["kind"] == "general"]
    rng = np.random.default_rng(1)
    c = BenchClient(args.url)
    await c.connect()
    c.video_on = False
    await c.send_json({"type": "reset"})
    off = await c.sync_clock()
    print(f"clock offset {off:.1f} ms, rtt {c.rtt_ms:.2f} ms")
    rows = []
    if args.double_talk_db is not None:
        # double-talk: the assistant's own audio leaks into the mic while the user interrupts
        c.echo_gain = 10 ** (args.double_talk_db / 20)
    try:
        for i in range(args.runs):
            ob = await ask_text(c, LONG_PROMPTS[i % len(LONG_PROMPTS)])
            if ob is None:
                rows.append({"run": i, "error": "no_response"})
                continue
            await c.stream_silence(float(rng.uniform(0.6, 1.4)))   # assistant is talking
            item = interrupters[i % len(interrupters)]
            audio, _ = sf.read(DATA / "utterances" / item["file"], dtype="float32")
            n_int_before = len(c.interrupts)
            stale_before = c.audio_after_interrupt.get(ob.turn_id, 0)
            sender = asyncio.create_task(c.stream_audio(audio, speech_start_sample=0))
            t_wait = time.perf_counter()
            while len(c.interrupts) == n_int_before and time.perf_counter() - t_wait < 3.0:
                await asyncio.sleep(0.002)
            marks = await sender
            if len(c.interrupts) == n_int_before:
                rows.append({"run": i, "error": "no_interrupt", "turn": ob.turn_id})
                print(f"[{i:02d}] no interrupt detected")
                continue
            t_int, msg = c.interrupts[-1]
            onset = marks["t_speech_start"]
            # let the interrupting question be answered, then wait for playback to finish
            await c.silence_until(lambda: any(o.done.is_set() for o in c.turns.values()
                                              if o.t_first_audio and o.t_first_audio > t_int), 15.0)
            await c.stream_silence(0.5)
            stale = c.audio_after_interrupt.get(ob.turn_id, 0) - stale_before
            srv = next((m for t, m in reversed(c.events) if m.get("type") == "barge_in" and t >= t_int - 1), {})
            new_turn = c.turn_after(t_int)
            row = {"run": i, "interrupted_turn": msg.get("turn_id"), "expected_turn": ob.turn_id,
                   "onset_to_interrupt_ms": round(t_int - onset, 1),
                   "server_detect_ms": srv.get("detect_ms"), "server_task_cancelled_ms": srv.get("task_cancelled_ms"),
                   "server_onset_to_cancel_ms": srv.get("onset_to_cancel_ms"),
                   "server_handler_delay_ms": srv.get("handler_delay_ms"),
                   "uplink_ms": round(srv["t_server_onset_recv"] - off - onset - 32.0, 1) if srv.get("t_server_onset_recv") else None,
                   "downlink_ms": round(t_int - (srv["t_server_written"] - off), 1) if srv.get("t_server_written") else None,
                   "server_interrupt_written_ms": srv.get("interrupt_written_ms"),
                   "frames_purged": srv.get("frames_purged"), "llm_stop_ack_ms": srv.get("llm_stop_ack_ms"), "stale_audio_frames_after_interrupt": stale,
                   "followup_answered": bool(new_turn and new_turn.text), "followup_text": new_turn.text[:80] if new_turn else ""}
            rows.append(row)
            print(f"[{i:02d}] onset->interrupt {row['onset_to_interrupt_ms']:6.1f} ms | server detect "
                  f"{row['server_detect_ms']} ms, up {row['uplink_ms']} down {row['downlink_ms']}, handler +{row['server_handler_delay_ms']}, written +{row['server_interrupt_written_ms']}, "
                  f"cancel {row['server_task_cancelled_ms']} ms | stale={stale} | "
                  f"follow-up: {row['followup_text'][:50]!r}")
            await c.send_json({"type": "playback", "state": "idle"})

        # ---- echo robustness: assistant audio leaks back into the mic at -20 dB ----------------
        echo = {"turns": 0, "false_interrupts": 0}
        c.echo_gain = 10 ** (-20 / 20)
        for j in range(args.echo_runs):
            n_before = len(c.interrupts)
            ob = await ask_text(c, LONG_PROMPTS[j % len(LONG_PROMPTS)])
            if ob is None:
                continue
            await c.silence_until(lambda: ob.done.is_set(), 30.0)
            left = max(0.0, (ob.t_first_audio + ob.audio_ms) - now()) / 1000
            await c.stream_silence(min(left, 40.0) + 0.3)
            echo["turns"] += 1
            echo["false_interrupts"] += len(c.interrupts) - n_before
            await c.send_json({"type": "playback", "state": "idle"})
        c.echo_gain = 0.0
    finally:
        await c.close()
    good = [r for r in rows if "error" not in r]
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs": args.runs,
        "double_talk_echo_db": args.double_talk_db,
        "detected": f"{len(good)}/{len(rows)}",
        "onset_to_interrupt_ms": summarize(r["onset_to_interrupt_ms"] for r in good),
        "server_detect_ms": summarize(r["server_detect_ms"] for r in good if r["server_detect_ms"] is not None),
        "server_task_cancelled_ms": summarize(r["server_task_cancelled_ms"] for r in good
                                              if r["server_task_cancelled_ms"] is not None),
        "under_150ms": f"{sum(1 for r in good if r['onset_to_interrupt_ms'] < 150)}/{len(good)}",
        "stale_audio_frames_total": sum(r["stale_audio_frames_after_interrupt"] for r in good),
        "correct_turn_interrupted": f"{sum(1 for r in good if r['interrupted_turn'] == r['expected_turn'])}/{len(good)}",
        "followups_answered": f"{sum(1 for r in good if r['followup_answered'])}/{len(good)}",
        "echo_test": {**echo, "echo_level_db": -20},
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--echo-runs", type=int, default=3)
    ap.add_argument("--double-talk-db", type=float, default=None,
                    help="mix the assistant's audio into the mic at this level during the barge-in runs")
    ap.add_argument("--label", default="local-cpu")
    args = ap.parse_args()
    res = asyncio.run(run(args))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"bargein_{args.label}.json"
    path.write_text(json.dumps(res, indent=1))
    print("\n=== Barge-in summary ===")
    for k in ("detected", "onset_to_interrupt_ms", "server_detect_ms", "server_task_cancelled_ms", "under_150ms",
              "stale_audio_frames_total", "correct_turn_interrupted", "followups_answered", "echo_test"):
        print(f"{k:28s} {res[k]}")
    print("saved", path)


if __name__ == "__main__":
    main()
