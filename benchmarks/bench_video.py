"""Phase 2 benchmark: dynamic visual buffering - compute saved versus information retained.

A scripted camera timeline with ground-truth scene changes is rendered (hand-held shake, sensor noise,
lighting drift, vignette, motion blur during every transition), including:

* hard negatives - a 30 s hold with heavy camera shake: no new information, should cost (almost) nothing
* a hard positive - ``red_circle`` -> ``red_circle_star`` (a small star appears, ~2 % of the frame)
* a short 3 s scene between two others

The exact server code path is replayed: client-side downsampling to 448 px JPEG at the fps chosen by
``RateController`` (4 fps on motion/speech, 1 fps when idle) -> JPEG decode -> ``analyze`` ->
``KeyframeSelector``. Baselines get the same frames: every frame at 4 fps, and fixed-interval sampling.

Metrics per method:
  vlm_calls          keyframes = VLM caption invocations (the expensive step)
  recall             ground-truth scene changes with a keyframe of the new scene within 1.5 s
  staleness          time from a scene change to the first keyframe showing it (median / p95 / max)
  coverage           fraction of time the newest keyframe shows the current scene
  redundant          keyframes that repeat the previous keyframe's scene
  context tokens     what the LLM would receive per turn

With ``--caption`` the real SmolVLM captioner runs on the selected keyframes and the captions are
checked against each scene's ground-truth keywords (information actually retained).

    python -m benchmarks.bench_video [--caption]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.config import get_settings  # noqa: E402
from backend.app.metrics import summarize  # noqa: E402
from backend.app.vision.keyframes import KeyframeSelector, RateController, analyze  # noqa: E402
from benchmarks.synthetic import encode_jpeg, render_scene  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
STEP = 0.25            # finest client capture grid (4 fps)
CAMERA_FPS = 30        # what the webcam itself produces

# (start_s, scene, shake_px)
TIMELINE = [(0, "red_circle", 3), (12, "blue_square_triangle", 3), (20, "hello_text", 3),
            (32, "hello_text", 12),           # same scene, heavy shake: hard negative
            (44, "hello_text", 3), (50, "stop_sign", 3), (58, "smiley", 3), (66, "red_circle", 3),
            (74, "red_circle_star", 3),       # hard positive: small star appears
            (84, "green_bars", 3), (96, "stop_sign", 3), (99, "smiley", 3)]
END_S = 108.0
SPEECH = [(10, 14), (60, 63), (90, 93)]        # user talking: client boosts to 4 fps
KEYWORDS = {"red_circle": [["red"], ["circle", "ball", "dot", "round", "sphere"]],
            "blue_square_triangle": [["blue", "yellow"], ["square", "triangle", "shape"]],
            "hello_text": [["hello"]],
            "stop_sign": [["stop", "octagon"]],
            "smiley": [["smil", "face", "emoji"]],
            "green_bars": [["bar", "chart", "graph"]],
            "red_circle_star": [["red"], ["circle", "ball", "round"], ["star"]]}
IMAGE_TOKENS_PER_FRAME = 64   # SmolVLM / Idefics3 at one 512 px tile


def scene_at(t: float) -> tuple[str, float]:
    cur = TIMELINE[0]
    for seg in TIMELINE:
        if t >= seg[0]:
            cur = seg
    return cur[1], cur[2]


def changes() -> list[tuple[float, str]]:
    out, prev = [], None
    for t, sc, _ in TIMELINE:
        if sc != prev and prev is not None:
            out.append((float(t), sc))
        prev = sc
    return out


def frame_at(t: float, rng) -> np.ndarray:
    sc, shake = scene_at(t)
    # motion blur while the camera is being moved to a new subject (+-0.3 s around a change)
    near = min((abs(t - c) for c, _ in changes()), default=9)
    blur = 15 if near <= 0.3 else 0
    img = render_scene(sc, t, rng, shake_px=shake, blur=blur)
    jpeg = encode_jpeg(img)                                # client: <=448 px JPEG
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), len(jpeg)


def speaking(t: float) -> bool:
    return any(a <= t < b for a, b in SPEECH)


def simulate(frames: dict[float, tuple], method: str) -> dict:
    """frames: t -> (features, scene, analyze_ms, jpeg_bytes) on the 4 fps grid."""
    kf: list[tuple[float, str, str]] = []   # (t, scene, reason)
    sent = 0
    bytes_up = 0
    analyze_ms = 0.0
    if method == "adaptive":
        sel, rate = KeyframeSelector(), RateController()
        next_t = 0.0
        for t in sorted(frames):
            if t + 1e-9 < next_t:
                continue
            feats, sc, ams, nbytes = frames[t]
            sent += 1; bytes_up += nbytes; analyze_ms += ams
            new = rate.update(feats, t * 1000, boost=speaking(t))
            keep, reason, _ = sel.consider(feats, t * 1000)
            if keep:
                kf.append((t, sc, reason))
            next_t = t + 1.0 / rate.fps
    else:
        period = {"every_frame_4fps": 0.25, "fixed_1fps": 1.0, "fixed_0.5fps": 2.0, "fixed_0.2fps": 5.0}[method]
        for t in sorted(frames):
            feats, sc, ams, nbytes = frames[t]
            sent += 1 if method == "every_frame_4fps" or abs(t / period - round(t / period)) < 1e-6 else 0
            if abs(t / period - round(t / period)) < 1e-6:
                if method != "every_frame_4fps":
                    bytes_up += nbytes
                kf.append((t, sc, "fixed"))
            if method == "every_frame_4fps":
                bytes_up += nbytes
    return score(kf, method, sent, bytes_up, analyze_ms)


def score(kf, method, sent, bytes_up, analyze_ms) -> dict:
    stale, hits = [], 0
    for tc, sc in changes():
        first = next((t for t, s, _ in kf if t >= tc and s == sc), None)
        nxt = next((c for c, _ in changes() if c > tc), END_S)
        if first is not None and first < nxt:
            stale.append(first - tc)
            hits += first - tc <= 1.5
        else:
            stale.append(nxt - tc)     # never seen before the next change: stale for the whole scene
    # coverage: sample every 50 ms
    ts = np.arange(0, END_S, 0.05)
    cov = 0
    for t in ts:
        last = next((s for tk, s, _ in reversed(kf) if tk <= t), None)
        cov += last == scene_at(t)[0]
    redundant = sum(1 for i in range(1, len(kf)) if kf[i][1] == kf[i - 1][1])
    refresh = sum(1 for k in kf if k[2] == "refresh")
    return {"method": method, "frames_sent": sent, "uplink_kb": round(bytes_up / 1024, 1),
            # refresh keyframes inherit the previous caption on the server: no VLM call
            "keyframes_total": len(kf), "vlm_calls": len(kf) - refresh, "redundant_keyframes": redundant,
            "refresh_keyframes": refresh,
            "recall_1_5s": f"{hits}/{len(changes())}", "recall": round(hits / len(changes()), 3),
            "staleness_s": summarize(stale), "coverage": round(cov / len(ts), 4),
            "server_analyze_ms_total": round(analyze_ms, 1), "keyframes": [(round(t, 2), s, r) for t, s, r in kf]}


def caption_check(kf: list, frames: dict, s) -> dict:
    from backend.app.vision.captioner import SmolVLMCaptioner
    from backend.app.vision.scene import visual_facts
    cap = SmolVLMCaptioner(s.model_path("hf/SmolVLM-256M-Instruct"), s.captioner_threads, s.captioner_max_tokens)
    rows, ms = [], []
    for t, sc, reason in kf:
        if reason == "refresh":
            continue   # the server re-uses the previous caption for refresh keyframes
        bgr = frames[t][4]
        t0 = time.perf_counter()
        text, _ = cap.caption(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ms.append((time.perf_counter() - t0) * 1000)
        f = visual_facts(bgr)
        # what the LLM receives: caption + deterministic colour facts (see SceneMemory.note)
        note = f"{text} Object colors: {', '.join(f['colors'])}; background {f['background']}."
        # keyword must start a word ("smil" matches "smiley"; "round" must not match "background")
        hit = lambda s_: all(any(re.search(r"\b" + k, s_.lower()) for k in g) for g in KEYWORDS[sc])  # noqa: E731
        rows.append({"t": t, "scene": sc, "caption": text, "note": note,
                     "keywords_ok": hit(text), "note_keywords_ok": hit(note)})
    return {"captions": rows, "correct": sum(r["keywords_ok"] for r in rows),
            "note_correct": sum(r["note_keywords_ok"] for r in rows), "total": len(rows),
            "caption_ms": summarize(ms)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caption", action="store_true", help="run the real captioner on the adaptive keyframes")
    ap.add_argument("--label", default="local-cpu")
    args = ap.parse_args()
    s = get_settings()
    rng = np.random.default_rng(11)
    frames = {}
    for i in range(int(END_S / STEP)):
        t = round(i * STEP, 3)
        bgr, nbytes = frame_at(t, rng)
        t0 = time.perf_counter()
        feats = analyze(bgr)
        frames[t] = (feats, scene_at(t)[0], (time.perf_counter() - t0) * 1000, nbytes, bgr)
    methods = ["adaptive", "every_frame_4fps", "fixed_1fps", "fixed_0.5fps", "fixed_0.2fps"]
    res = {m: simulate({t: v[:4] for t, v in frames.items()}, m) for m in methods}
    raw_frames = int(END_S * CAMERA_FPS)
    ad = res["adaptive"]
    # LLM context per turn: our compact note vs. raw images (the naive approach sends the recent frames)
    from backend.app.pipeline.hub import ModelHub  # noqa: F401  (import order: genai before sherpa)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(s.model_path("hf/Qwen2.5-0.5B-Instruct")))
    sample_note = ("[Camera] A large red circle on a white background. Faces: none. Object colors: red; "
                   "background white. Lighting: bright. Earlier: a blue square and a yellow triangle.")
    note_tokens = len(tok(sample_note)["input_ids"])
    out = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "label": args.label,
           "timeline_s": END_S, "scene_changes": len(changes()), "camera_frames_30fps": raw_frames,
           "methods": res,
           "analyze_ms_per_frame": summarize([v[2] for v in frames.values()]),
           "context_tokens_per_turn": {"adaptive_note_text": note_tokens,
                                       "naive_last_10s_at_1fps_images": 10 * IMAGE_TOKENS_PER_FRAME,
                                       "naive_last_10s_at_4fps_images": 40 * IMAGE_TOKENS_PER_FRAME},
           "reduction": {"camera_to_sent": round(1 - ad["frames_sent"] / raw_frames, 4),
                         "camera_to_vlm": round(1 - ad["vlm_calls"] / raw_frames, 4),
                         "vs_every_frame_4fps_vlm": round(1 - ad["vlm_calls"] / res["every_frame_4fps"]["vlm_calls"], 4)}}
    if args.caption:
        out["caption_check"] = caption_check(ad["keyframes"], frames, s)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"video_{args.label}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"timeline {END_S:.0f} s, {len(changes())} scene changes, camera frames @30fps: {raw_frames}")
    print(f"{'method':18s} {'sent':>5s} {'uplinkKB':>9s} {'VLM':>4s} {'redund':>6s} {'recall':>7s} "
          f"{'stale med':>9s} {'p95':>6s} {'max':>6s} {'coverage':>8s}")
    for m, r in res.items():
        st = r["staleness_s"]
        print(f"{m:18s} {r['frames_sent']:5d} {r['uplink_kb']:9.1f} {r['vlm_calls']:4d} {r['redundant_keyframes']:6d} "
              f"{r['recall_1_5s']:>7s} {st['median']:9.2f} {st['p95']:6.2f} {st['max']:6.2f} {r['coverage']:8.3f}")
    print("adaptive keyframes:", ad["keyframes"])
    print("reduction:", out["reduction"], "| analyze ms/frame:", out["analyze_ms_per_frame"]["mean"])
    print("context tokens/turn:", out["context_tokens_per_turn"])
    if args.caption:
        cc = out["caption_check"]
        print(f"captions correct {cc['correct']}/{cc['total']} | caption+facts note correct "
              f"{cc['note_correct']}/{cc['total']} | caption ms {cc['caption_ms']}")
        for r in cc["captions"]:
            print("  ", ("OK " if r["keywords_ok"] else "XX "), ("OK " if r["note_keywords_ok"] else "XX "),
                  r["t"], r["scene"], "->", r["note"])
    print(f"saved {path}")


if __name__ == "__main__":
    main()
