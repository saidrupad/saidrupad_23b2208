"""Phase 3 benchmark - pipelined Time-To-First-Audio-Byte over many real-time runs, plus
visual-verbal accuracy on scripted scenes.

    python benchmarks/bench_ttfab.py --runs 30            # server must be running

For each run the client shows a scene on the "webcam", waits until the scene is captioned (the
user looks at the camera before asking), streams a spoken question in real time, keeps streaming
silence, and records the first TTS byte. Definitions (client clock):

  TTFAB (speech end)  = first audio byte received - capture time of the last speech sample
                        (includes the VAD endpoint wait; what a user perceives)
  TTFAB (endpoint)    = server stage: first audio byte sent - endpoint decision (server clock)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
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


async def wait_caption(c: BenchClient, since: float, timeout: float = 8.0) -> bool:
    t_end = time.perf_counter() + timeout
    while time.perf_counter() < t_end:
        if any(t > since for t, _ in c.captions):
            return True
        await asyncio.sleep(0.05)
    return False


async def run(args) -> dict:
    meta = json.loads((DATA / "utterances.json").read_text())
    c = BenchClient(args.url)
    await c.connect()
    await c.send_json({"type": "hello", "client": "bench_ttfab"})
    await c.send_json({"type": "reset"})
    rows = []
    order = [m for m in meta if m["kind"] == "visual"] + [m for m in meta if m["kind"] == "general"]
    try:
        for i in range(args.runs):
            item = order[i % len(order)]
            scene = item.get("scene") or ["red_circle", "smiley", "green_bars", "stop_sign"][i % 4]
            t_scene = now()
            c.scene = scene
            # user faces the camera for a moment before speaking (scene change -> keyframe -> caption)
            captioned = False
            if args.wait_caption:
                await c.stream_silence(0.3)
                captioned = await wait_caption(c, t_scene, 8.0)
            await c.stream_silence(0.6)
            audio, _ = sf.read(DATA / "utterances" / item["file"], dtype="float32")
            lead = int(0.25 * 16000)
            pcm = np.concatenate([np.zeros(lead, np.float32), audio, np.zeros(int(0.1 * 16000), np.float32)])
            marks = await c.stream_audio(pcm, speech_start_sample=lead, speech_end_sample=lead + len(audio))
            t_end = marks["t_speech_end"]
            ok = await c.silence_until(lambda: c.turn_after(t_end) is not None, 15.0)
            ob = c.turn_after(t_end)
            if not ok or ob is None:
                print(f"[{i:02d}] no response for: {item['text']!r}")
                rows.append({"run": i, "text": item["text"], "error": "no_response"})
                continue
            # keep "listening" (silence) while the answer plays, like a real user would
            await c.silence_until(lambda: ob.done.is_set(), 20.0)
            playback_left = max(0.0, (ob.t_first_audio + ob.audio_ms) - now()) / 1000
            await c.stream_silence(min(playback_left, 8.0) + 0.3)
            await c.send_json({"type": "playback", "state": "idle"})
            em = (ob.end_msg or {})
            sm = em.get("metrics", {})
            answer = ob.text.strip()
            row = {
                "run": i, "kind": item["kind"], "scene": scene, "captioned_before_question": captioned,
                "question": item["text"], "transcript": ob.user_text, "answer": answer,
                "ttfab_e2e_ms": round(ob.t_first_audio - t_end, 1),
                "server": sm, "speculative_hit": em.get("speculative_hit"),
                "prompt_tokens": em.get("prompt_tokens"), "reused_tokens": em.get("reused_tokens"),
                "visual_context": em.get("visual_context", ""), "audio_ms": round(ob.audio_ms, 1),
            }
            if item["kind"] == "visual":
                row["expect"] = item["expect"]
                row["visual_correct"] = any(k in answer.lower() for k in item["expect"])
                row["context_has_answer"] = any(k in row["visual_context"].lower() for k in item["expect"])
            rows.append(row)
            print(f"[{i:02d}] TTFAB e2e {row['ttfab_e2e_ms']:6.1f} ms | endpoint->audio "
                  f"{sm.get('ttfab_from_endpoint_ms')} ms | spec={row['speculative_hit']} | "
                  f"{item['text']!r} -> {answer[:70]!r}" + (f" | visual={'OK' if row.get('visual_correct') else 'X'}"
                                                           if item["kind"] == "visual" else ""))
    finally:
        await c.close()
    return summarize_rows(rows, args)


def summarize_rows(rows: list[dict], args) -> dict:
    good = [r for r in rows if "error" not in r]
    srv = lambda k: [r["server"].get(k) for r in good if r["server"].get(k) is not None]
    vis = [r for r in good if r["kind"] == "visual"]
    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()},
        "config": {"runs": args.runs, "url": args.url, "label": args.label},
        "ttfab_e2e_ms": summarize(r["ttfab_e2e_ms"] for r in good),
        "ttfab_from_endpoint_ms": summarize(srv("ttfab_from_endpoint_ms")),
        "ttfab_server_from_speech_end_ms": summarize(srv("ttfab_from_speech_end_ms")),
        "stages_ms": {k: summarize(srv(k)) for k in
                      ("endpoint_delay_ms", "asr_finalize_ms", "llm_ttft_ms", "first_clause_ms",
                       "tts_first_chunk_ms", "pipeline_ms")},
        "speculation": {"hit": sum(1 for r in good if r["speculative_hit"] is True),
                        "miss": sum(1 for r in good if r["speculative_hit"] is False),
                        "none": sum(1 for r in good if r["speculative_hit"] is None)},
        "under_500ms_e2e": f"{sum(1 for r in good if r['ttfab_e2e_ms'] < 500)}/{len(good)}",
        "under_500ms_endpoint": f"{sum(1 for v in srv('ttfab_from_endpoint_ms') if v < 500)}/{len(good)}",
        "visual_accuracy": {"correct": sum(1 for r in vis if r["visual_correct"]), "total": len(vis),
                            "context_contains_answer": sum(1 for r in vis if r["context_has_answer"])},
        "asr_exact_match": f"{sum(1 for r in good if _n(r['transcript']) == _n(r['question']))}/{len(good)}",
        "errors": len(rows) - len(good),
        "runs": rows,
    }
    return out


def _n(t: str) -> str:
    import re
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--label", default="local-cpu")
    ap.add_argument("--no-wait-caption", dest="wait_caption", action="store_false")
    args = ap.parse_args()
    res = asyncio.run(run(args))
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"ttfab_{args.label}.json"
    path.write_text(json.dumps(res, indent=1))
    print("\n=== TTFAB summary (ms) ===")
    for k in ("ttfab_e2e_ms", "ttfab_from_endpoint_ms"):
        print(f"{k:28s} {res[k]}")
    for k, v in res["stages_ms"].items():
        print(f"  {k:26s} {v}")
    print("speculation", res["speculation"], "| <500ms e2e", res["under_500ms_e2e"], "| <500ms endpoint",
          res["under_500ms_endpoint"])
    print("visual accuracy", res["visual_accuracy"], "| ASR exact", res["asr_exact_match"])
    print("saved", path)


if __name__ == "__main__":
    main()
