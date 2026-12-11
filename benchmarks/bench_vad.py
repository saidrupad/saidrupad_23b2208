"""Phase 1 benchmark: VAD precision on a labelled corpus (offline, same code path as the server).

Feeds every corpus sequence window by window (512 samples / 32 ms) through the VAD model and the
``VADStateMachine`` exactly as ``AudioPipeline`` does, and scores the result against the ground-truth
speech segments written by ``gen_test_media.py``:

* frame level   - precision / recall / F1 per 32 ms window of the model output (prob >= start threshold),
                  and of the state machine's in-speech flag (includes the endpoint hangover by design)
* utterance     - detected segments, missed segments, false alarms (VAD utterances with no speech),
                  premature endpoints (an END inside a ground-truth segment = the turn would be cut)
* latency       - onset delay (SPEECH_START - true onset) and endpoint delay (SPEECH_END - true end),
                  plus the speculative pause delay (SPEECH_PAUSE - true end) that starts the LLM early
* cost          - model inference time per 32 ms window

Silero VAD is compared with the energy baseline, and the endpoint silence is swept to justify the default.

    python -m benchmarks.bench_vad
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.audio.vad import (EnergyVAD, SileroVAD, VADEventType, VADParams,  # noqa: E402
                                   VADStateMachine)
from backend.app.config import get_settings  # noqa: E402
from backend.app.metrics import summarize  # noqa: E402

DATA = ROOT / "benchmarks" / "data"
RESULTS = ROOT / "benchmarks" / "results"
WIN = 512
WIN_MS = 32.0


def probs_for(vad, x: np.ndarray) -> tuple[np.ndarray, float]:
    vad.reset()
    n = len(x) // WIN
    out = np.empty(n, np.float32)
    t0 = time.perf_counter()
    for i in range(n):
        out[i] = vad(x[i * WIN:(i + 1) * WIN])
    return out, (time.perf_counter() - t0) * 1000 / max(n, 1)


def run_sm(probs: np.ndarray, params: VADParams):
    sm = VADStateMachine(params)
    flags = np.zeros(len(probs), bool)
    events = []
    for i, p in enumerate(probs):
        t_end = (i + 1) * WIN_MS
        for ev in sm.process(float(p), t_end, t_end):
            events.append(ev)
        flags[i] = sm.in_speech
    return flags, events


def score(seq: dict, flags: np.ndarray, events, probs: np.ndarray, thr: float) -> dict:
    segs = [(a * 1000, b * 1000) for a, b in seq["segments"]]
    n = len(flags)
    centers = (np.arange(n) + 0.5) * WIN_MS
    truth = np.zeros(n, bool)
    for a, b in segs:
        truth |= (centers >= a) & (centers < b)
    tp = int((flags & truth).sum()); fp = int((flags & ~truth).sum()); fn = int((~flags & truth).sum())
    raw = probs[:n] >= thr
    rtp = int((raw & truth).sum()); rfp = int((raw & ~truth).sum()); rfn = int((~raw & truth).sum())

    # utterances as emitted by the state machine: [t_speech_start, t_end_event]
    utts, cur, pauses = [], None, []
    for ev in events:
        if ev.type == VADEventType.SPEECH_START:
            cur = [ev.t_speech_ms, None]
        elif ev.type == VADEventType.SPEECH_PAUSE:
            pauses.append(ev.t_ms)
        elif ev.type == VADEventType.SPEECH_END and cur is not None:
            cur[1] = ev.t_ms
            utts.append(cur)
            cur = None
    if cur is not None:
        utts.append([cur[0], n * WIN_MS])

    tol = 200.0  # ms of slack when matching an emitted utterance to a true segment
    detected, onset, endpoint, spec = 0, [], [], []
    for a, b in segs:
        hits = [u for u in utts if u[0] < b + tol and u[1] > a - tol]
        if not hits:
            continue
        detected += 1
        onset.append(hits[0][0] - a)
        ends_after = [u[1] for u in hits if u[1] >= b - 50]
        if ends_after:
            endpoint.append(min(ends_after) - b)
        p_after = [p for p in pauses if b - 50 <= p <= b + 1500]
        if p_after:
            spec.append(min(p_after) - b)
    false_alarms = sum(1 for u in utts if not any(u[0] < b + tol and u[1] > a - tol for a, b in segs))
    # premature endpoints: an utterance ends while the true segment still continues (>150 ms left)
    premature = sum(1 for u in utts for a, b in segs if a < u[1] < b - 150)
    return {"tp": tp, "fp": fp, "fn": fn, "rtp": rtp, "rfp": rfp, "rfn": rfn, "segments": len(segs), "detected": detected,
            "false_alarms": false_alarms, "premature_endpoints": premature,
            "onset_ms": onset, "endpoint_ms": endpoint, "spec_pause_ms": spec}


def aggregate(rows: list[dict]) -> dict:
    def prf(t, f, n):
        tp, fp, fn = (sum(r[k] for r in rows) for k in (t, f, n))
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return round(p, 4), round(r, 4), round(2 * p * r / max(p + r, 1e-9), 4)
    cat = lambda k: [v for row in rows for v in row[k]]  # noqa: E731
    p, r, f1 = prf("rtp", "rfp", "rfn")
    sp, sr_, sf1 = prf("tp", "fp", "fn")
    return {"frame_precision": p, "frame_recall": r, "frame_f1": f1,
            "statemachine_frame_precision": sp, "statemachine_frame_recall": sr_, "statemachine_frame_f1": sf1,
            "segments": sum(x["segments"] for x in rows), "detected": sum(x["detected"] for x in rows),
            "false_alarms": sum(x["false_alarms"] for x in rows),
            "premature_endpoints": sum(x["premature_endpoints"] for x in rows),
            "onset_delay_ms": summarize(cat("onset_ms")), "endpoint_delay_ms": summarize(cat("endpoint_ms")),
            "speculative_pause_delay_ms": summarize(cat("spec_pause_ms"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="local-cpu")
    args = ap.parse_args()
    s = get_settings()
    corpus = json.loads((DATA / "vad_corpus.json").read_text())
    audio = {c["file"]: sf.read(DATA / "vad_corpus" / c["file"], dtype="float32")[0] for c in corpus}
    base = dict(start_threshold=s.vad_start_threshold, end_threshold=s.vad_end_threshold,
                min_speech_ms=s.vad_min_speech_ms, speculative_silence_ms=s.vad_speculative_silence_ms,
                endpoint_silence_ms=s.vad_endpoint_silence_ms, max_utterance_ms=s.vad_max_utterance_s * 1000)
    models = {"silero": SileroVAD(s.model_path("silero_vad.onnx")), "energy": EnergyVAD()}
    probs, cost = {}, {}
    for name, vad in models.items():
        cost[name] = []
        for c in corpus:
            p, ms = probs_for(vad, audio[c["file"]])
            probs[(name, c["file"])] = p
            cost[name].append(ms)

    out: dict = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "label": args.label, "params": base,
                 "corpus": {"sequences": len(corpus), "segments": sum(len(c["segments"]) for c in corpus),
                            "audio_s": round(sum(c["duration_s"] for c in corpus), 1),
                            "conditions": sorted({c["condition"] for c in corpus})},
                 "models": {}, "by_condition": {}, "endpoint_sweep": []}
    for name in models:
        rows = []
        for c in corpus:
            flags, events = run_sm(probs[(name, c["file"])], VADParams(**base))
            rows.append({**score(c, flags, events, probs[(name, c["file"])], base["start_threshold"]),
                         "condition": c["condition"]})
        out["models"][name] = {**aggregate(rows), "infer_ms_per_32ms_window": round(float(np.mean(cost[name])), 3)}
        if name == "silero":
            for cond in out["corpus"]["conditions"]:
                out["by_condition"][cond] = aggregate([r for r in rows if r["condition"] == cond])

    for ep in (200, 256, 320, 400, 480, 640):
        rows = []
        for c in corpus:
            flags, events = run_sm(probs[("silero", c["file"])], VADParams(**{**base, "endpoint_silence_ms": ep}))
            rows.append(score(c, flags, events, probs[("silero", c["file"])], base["start_threshold"]))
        a = aggregate(rows)
        out["endpoint_sweep"].append({"endpoint_silence_ms": ep, "premature_endpoints": a["premature_endpoints"],
                                      "false_alarms": a["false_alarms"], "detected": a["detected"],
                                      "endpoint_delay_median_ms": a["endpoint_delay_ms"].get("median")})

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"vad_{args.label}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"corpus: {out['corpus']}")
    for name, m in out["models"].items():
        print(f"\n== {name} ==  P {m['frame_precision']}  R {m['frame_recall']}  F1 {m['frame_f1']} | "
              f"detected {m['detected']}/{m['segments']}  false alarms {m['false_alarms']}  "
              f"premature endpoints {m['premature_endpoints']} | {m['infer_ms_per_32ms_window']} ms/window")
        print(f"   state machine (incl. {base['endpoint_silence_ms']} ms hangover) P {m['statemachine_frame_precision']}"
              f"  R {m['statemachine_frame_recall']}  F1 {m['statemachine_frame_f1']}")
        print(f"   onset delay    {m['onset_delay_ms']}")
        print(f"   endpoint delay {m['endpoint_delay_ms']}")
        print(f"   spec. pause    {m['speculative_pause_delay_ms']}")
    print("\nSilero by condition:")
    for cond, m in out["by_condition"].items():
        print(f"  {cond:12s} F1 {m['frame_f1']}  detected {m['detected']}/{m['segments']}  FA {m['false_alarms']}  "
              f"premature {m['premature_endpoints']}  endpoint median {m['endpoint_delay_ms'].get('median')}")
    print("\nendpoint-silence sweep (silero):")
    for r in out["endpoint_sweep"]:
        print("  ", r)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
