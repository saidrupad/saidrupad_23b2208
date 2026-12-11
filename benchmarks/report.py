"""Aggregate benchmark results into benchmarks/results/SUMMARY.md (+ environment.json).

    python -m benchmarks.report [--label local-cpu]

Only numbers present in the result files are reported; missing benchmarks are listed as "not run".
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
PKGS = ["onnxruntime", "onnxruntime-genai", "sherpa-onnx", "fastapi", "uvicorn", "numpy", "opencv-python-headless",
        "transformers", "websockets"]


def _cpu_name() -> str:
    try:
        if sys.platform == "win32":
            out = subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            return out or platform.processor()
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return platform.processor()


def _ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2**30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        return None


def environment() -> dict:
    vers = {}
    for p in PKGS:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {"os": f"{platform.system()} {platform.release()} ({platform.version()})", "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(), "ram_gb": _ram_gb(), "gpu": "none used (CPU-only inference)",
            "python": platform.python_version(), "packages": vers}


def load(name: str):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def s(d: dict | None, keys=("n", "mean", "median", "p95", "min", "max")) -> str:
    if not d or not d.get("n"):
        return "| " + " | ".join("–" for _ in keys) + " |"
    return "| " + " | ".join(str(d.get(k, "–")) for k in keys) + " |"


def build(label: str) -> str:
    env = environment()
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=1))
    L = [f"# Benchmark summary ({label})", "",
         "All numbers below are copied from the JSON result files in this folder, produced by the scripts in "
         "`benchmarks/`. Hardware and methodology are described in `docs/Technical_Report.pdf`.", "",
         "## Environment", "",
         f"- OS: {env['os']}", f"- CPU: {env['cpu']} ({env['logical_cpus']} logical CPUs), RAM {env['ram_gb']} GB",
         f"- GPU: {env['gpu']}", f"- Python {env['python']}; " + ", ".join(f"{k} {v}" for k, v in env["packages"].items()), ""]
    hdr = "| metric (ms) | n | mean | median | p95 | min | max |\n|---|---|---|---|---|---|---|"

    t = load(f"ttfab_{label}.json")
    L += ["## Phase 3 - time to first audio byte (TTFAB)", ""]
    if t:
        sm = {"ttfab_e2e_ms": t["ttfab_e2e_ms"], "ttfab_from_endpoint_ms": t["ttfab_from_endpoint_ms"],
              "ttfab_server_from_speech_end_ms": t["ttfab_server_from_speech_end_ms"], **t["stages_ms"]}
        L += [f"Runs: {t['config']['runs']} spoken questions (real-time audio over WebSocket, camera on).", "", hdr]
        for k, name in [("ttfab_e2e_ms", "TTFAB, end of speech -> first audio (client clock)"),
                        ("ttfab_server_from_speech_end_ms", "TTFAB, server clock (last voiced audio -> first frame sent)"),
                        ("ttfab_from_endpoint_ms", "endpoint decision -> first audio"),
                        ("endpoint_delay_ms", "end-of-speech detection (silence wait)"),
                        ("asr_finalize_ms", "ASR finalisation"), ("llm_ttft_ms", "LLM time to first token"),
                        ("first_clause_ms", "LLM first clause"), ("tts_first_chunk_ms", "TTS first chunk"),
                        ("pipeline_ms", "pipeline (speculative start -> audio ready)")]:
            if k in sm:
                L.append(f"| {name} " + s(sm[k]))
        L += ["", f"- Under 500 ms (end of speech -> first audio): **{t.get('under_500ms_e2e')}**",
              f"- Under 500 ms (endpoint -> first audio): {t.get('under_500ms_endpoint')}",
              f"- Speculative-start outcomes: {t.get('speculation')}",
              f"- Visual-verbal accuracy: {t.get('visual_accuracy')}", f"- ASR exact transcript match: {t.get('asr_exact_match')}", ""]
    else:
        L += ["not run", ""]

    for name, title in [(f"bargein_{label}.json", "## Phase 4 - barge-in"),
                        (f"bargein_{label}-doubletalk.json", "## Phase 4 - barge-in with -20 dB residual echo (double talk)")]:
        b = load(name)
        L += [title, ""]
        if not b:
            L += ["not run", ""]
            continue
        sm = b
        L += [hdr]
        for k, nm in [("onset_to_interrupt_ms", "user speech onset -> interrupt received by client"),
                      ("server_detect_ms", "server: onset -> barge-in decision"),
                      ("server_task_cancelled_ms", "server: decision -> generation + TTS cancelled")]:
            if k in sm:
                L.append(f"| {nm} " + s(sm[k]))
        L += ["", f"- Detected: {sm.get('detected')}; under 150 ms: **{sm.get('under_150ms')}**",
              f"- Stale audio frames after interrupt: {sm.get('stale_audio_frames_total')}; correct turn: "
              f"{sm.get('correct_turn_interrupted')}; follow-up answered: {sm.get('followups_answered')}",
              f"- Echo-only false interrupts: {sm.get('echo_test')}", ""]

    v = load(f"vad_{label}.json")
    L += ["## Phase 1 - VAD", ""]
    if v:
        L += [f"Corpus: {v['corpus']}", "", "| model | frame P | frame R | frame F1 | detected | false alarms | "
              "premature endpoints | onset median (ms) | endpoint median (ms) | ms / 32 ms window |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m, r in v["models"].items():
            L.append(f"| {m} | {r['frame_precision']} | {r['frame_recall']} | {r['frame_f1']} | {r['detected']}/{r['segments']} | "
                     f"{r['false_alarms']} | {r['premature_endpoints']} | {r['onset_delay_ms'].get('median')} | "
                     f"{r['endpoint_delay_ms'].get('median')} | {r['infer_ms_per_32ms_window']} |")
        L += ["", "Endpoint-silence sweep (Silero): " + "; ".join(
            f"{r['endpoint_silence_ms']} ms -> {r['premature_endpoints']} premature, median delay {r['endpoint_delay_median_ms']} ms"
            for r in v["endpoint_sweep"]), ""]
    else:
        L += ["not run", ""]

    tr = load(f"transport_{label}.json")
    L += ["## Phase 1 - transport robustness", ""]
    if tr:
        L += [f"{tr['passed']}/{tr['total']} scenarios passed.", "", "| scenario | result | details |", "|---|---|---|"]
        for r in tr["scenarios"]:
            det = {k: v_ for k, v_ in r.items() if k not in ("scenario", "ok")}
            L.append(f"| {r['scenario']} | {'pass' if r['ok'] else 'FAIL'} | {json.dumps(det)} |")
        L.append("")
    else:
        L += ["not run", ""]

    vd = load(f"video_{label}.json")
    L += ["## Phase 2 - frame filtering", ""]
    if vd:
        L += [f"Timeline {vd['timeline_s']} s, {vd['scene_changes']} scene changes, {vd['camera_frames_30fps']} camera frames at 30 fps.",
              "", "| method | frames sent | uplink KB | VLM calls | recall (<=1.5 s) | staleness median / p95 / max (s) | coverage |",
              "|---|---|---|---|---|---|---|"]
        for m, r in vd["methods"].items():
            st = r["staleness_s"]
            L.append(f"| {m} | {r['frames_sent']} | {r['uplink_kb']} | {r['vlm_calls']} | {r['recall_1_5s']} | "
                     f"{st['median']} / {st['p95']} / {st['max']} | {r['coverage']} |")
        L += ["", f"- Reduction: {vd['reduction']}", f"- Analysis cost: {vd['analyze_ms_per_frame']['mean']} ms per frame",
              f"- LLM context per turn: {vd['context_tokens_per_turn']}"]
        cc = vd.get("caption_check")
        if cc:
            L.append(f"- Captions with ground-truth keywords: {cc['correct']}/{cc['total']} (caption + colour facts: "
                     f"{cc['note_correct']}/{cc['total']}); caption time median {cc['caption_ms']['median']} ms")
        L.append("")
    else:
        L += ["not run", ""]

    mt = load(f"multiturn_{label}.json")
    L += ["## Multi-turn context (spoken)", ""]
    if mt:
        L += [f"{mt['passed']}/{mt['total']} scenario runs passed; per scenario: {mt.get('per_scenario')}", ""]
    else:
        L += ["not run", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="local-cpu")
    args = ap.parse_args()
    md = build(args.label)
    (RESULTS / "SUMMARY.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
