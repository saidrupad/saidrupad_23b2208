"""Generate benchmark audio: user utterances (two voices that differ from the assistant voice),
plus a labelled VAD corpus mixed with noise and non-speech distractors.

    python benchmarks/gen_test_media.py

Outputs (benchmarks/data/):
  utterances/*.wav + utterances.json   16 kHz mono, leading/trailing silence trimmed, exact speech span
  vad_corpus/*.wav + vad_corpus.json   ~25 s sequences with ground-truth speech segments
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.synthetic import GENERAL_PROMPTS, VISUAL_QA  # noqa: E402

DATA = ROOT / "benchmarks" / "data"
VOICES = ["vits-piper-en_US-ryan-medium", "vits-piper-en_GB-alba-medium"]
SR = 16000


def load_tts(voice: str):
    import sherpa_onnx

    d = ROOT / "models" / voice
    onnx = next(d.glob("*.onnx"))
    cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(onnx), tokens=str(d / "tokens.txt"),
                                                   data_dir=str(d / "espeak-ng-data")), num_threads=4))
    return sherpa_onnx.OfflineTts(cfg)


def trim(x: np.ndarray, thr_db: float = -40) -> np.ndarray:
    """Trim leading/trailing silence using a 10 ms frame energy gate relative to the peak."""
    frame = 160
    n = len(x) // frame
    e = np.array([np.sqrt(np.mean(x[i * frame:(i + 1) * frame] ** 2)) + 1e-9 for i in range(n)])
    db = 20 * np.log10(e / e.max())
    idx = np.where(db > thr_db)[0]
    return x[idx[0] * frame:(idx[-1] + 1) * frame]


def synth(tts, text: str) -> np.ndarray:
    a = tts.generate(text, sid=0, speed=1.0)
    x = np.asarray(a.samples, np.float32)
    g = np.gcd(a.sample_rate, SR)
    y = resample_poly(x, SR // g, a.sample_rate // g).astype(np.float32)
    y = trim(y)
    return 0.6 * y / (np.abs(y).max() + 1e-9)


def gen_utterances() -> list[dict]:
    out_dir = DATA / "utterances"
    out_dir.mkdir(parents=True, exist_ok=True)
    tts = [load_tts(v) for v in VOICES]
    items = [{"text": t, "kind": "general"} for t in GENERAL_PROMPTS]
    items += [{"text": q, "kind": "visual", "scene": s, "expect": kw} for s, q, kw in VISUAL_QA]
    meta = []
    for i, it in enumerate(items):
        v = i % len(tts)
        y = synth(tts[v], it["text"])
        name = f"utt_{i:02d}.wav"
        sf.write(out_dir / name, y, SR, subtype="PCM_16")
        meta.append({**it, "file": name, "voice": VOICES[v], "duration_s": round(len(y) / SR, 3)})
    (DATA / "utterances.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {len(meta)} utterances")
    return meta


def _pink(n: int, rng) -> np.ndarray:
    white = rng.normal(0, 1, n)
    f = np.fft.rfft(white)
    f /= np.sqrt(np.maximum(np.arange(len(f)), 1))
    p = np.fft.irfft(f, n)
    return p / (np.std(p) + 1e-9)


def gen_vad_corpus(meta: list[dict], n_seq: int = 8, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    out_dir = DATA / "vad_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)
    utts = [sf.read(DATA / "utterances" / m["file"], dtype="float32")[0] for m in meta]
    # real human speech too (LibriSpeech samples shipped with the ASR model)
    for w in sorted((ROOT / "models" / "sherpa-onnx-streaming-zipformer-en-2023-06-26" / "test_wavs").glob("*.wav")):
        x, sr = sf.read(w, dtype="float32")
        if sr == SR:
            # recorded audio has a room-noise lead-in at ~-35 dB: trim at -25 dB so labels start at the first word
            utts.append(trim(x, -25) * 0.6 / (np.abs(x).max() + 1e-9))
    conditions = ["clean", "white_20db", "pink_10db", "distractors"]
    seqs = []
    for k in range(n_seq):
        cond = conditions[k % len(conditions)]
        parts, segs, t = [], [], 0
        for _ in range(5):
            gap = int(rng.uniform(0.6, 2.2) * SR)
            parts.append(np.zeros(gap, np.float32))
            t += gap
            u = utts[rng.integers(len(utts))]
            u = u * rng.uniform(0.5, 1.0)
            parts.append(u)
            segs.append([t / SR, (t + len(u)) / SR])
            t += len(u)
        parts.append(np.zeros(int(1.2 * SR), np.float32))
        x = np.concatenate(parts)
        speech_rms = np.sqrt(np.mean(np.concatenate([x[int(a * SR):int(b * SR)] for a, b in segs]) ** 2))
        if cond == "white_20db":
            x = x + rng.normal(0, 1, len(x)).astype(np.float32) * speech_rms / 10 ** (20 / 20)
        elif cond == "pink_10db":
            x = x + _pink(len(x), rng).astype(np.float32) * speech_rms / 10 ** (10 / 20)
        elif cond == "distractors":
            # non-speech events inside the silent gaps: keyboard clicks, a 1 kHz beep, a door knock
            x = x + rng.normal(0, 1, len(x)).astype(np.float32) * speech_rms / 10 ** (30 / 20)
            gaps = [(0.0, segs[0][0])] + [(segs[i][1], segs[i + 1][0]) for i in range(len(segs) - 1)]
            for gi, (a, b) in enumerate(gaps):
                if b - a < 0.5:
                    continue
                c = int((a + 0.15) * SR)
                kind = gi % 3
                if kind == 0:   # keyboard clicks
                    for j in range(6):
                        p = c + j * int(0.07 * SR)
                        x[p:p + 80] += rng.normal(0, 0.25, 80).astype(np.float32) * np.exp(-np.arange(80) / 15)
                elif kind == 1:  # beep
                    n = int(0.3 * SR)
                    x[c:c + n] += 0.2 * np.sin(2 * np.pi * 1000 * np.arange(n) / SR).astype(np.float32)
                else:            # knock: two low thumps
                    for j in range(2):
                        p = c + j * int(0.18 * SR)
                        n = int(0.05 * SR)
                        x[p:p + n] += (0.5 * np.sin(2 * np.pi * 120 * np.arange(n) / SR)
                                       * np.exp(-np.arange(n) / 200)).astype(np.float32)
        x = np.clip(x, -1, 1)
        name = f"seq_{k:02d}_{cond}.wav"
        sf.write(out_dir / name, x, SR, subtype="PCM_16")
        seqs.append({"file": name, "condition": cond, "segments": segs, "duration_s": round(len(x) / SR, 2)})
    (DATA / "vad_corpus.json").write_text(json.dumps(seqs, indent=1))
    print(f"wrote {len(seqs)} VAD sequences")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vad-only", action="store_true", help="only rebuild the VAD corpus from existing utterances")
    if ap.parse_args().vad_only:
        m = json.loads((DATA / "utterances.json").read_text())
    else:
        m = gen_utterances()
    gen_vad_corpus(m)
