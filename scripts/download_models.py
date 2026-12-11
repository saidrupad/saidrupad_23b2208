"""Download / prepare every local model into ./models (CPU-only stack, ~1.6 GB on disk).

    python scripts/download_models.py            # download + build the int4 LLM
    python scripts/download_models.py --no-build # download only (skip the ONNX int4 conversion)

Steps
  1. Silero VAD v5 (ONNX)                                   ~2 MB
  2. Streaming zipformer ASR (sherpa-onnx, int8 used)       ~310 MB archive
  3. Piper TTS voices: lessac (assistant) + 2 test voices   ~200 MB
  4. SmolVLM-256M-Instruct ONNX int8 parts + processor      ~300 MB
  5. Qwen2.5-0.5B-Instruct (safetensors)                    ~1 GB
  6. Build Qwen2.5-0.5B int4 ONNX with onnxruntime-genai    -> models/ort/qwen2.5-0.5b-int4 (~320 MB)
     (needs requirements-build.txt: torch, onnx, onnx-ir)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
GH_SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

ARCHIVES = [
    ("silero_vad.onnx", "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx", False),
    ("sherpa-onnx-streaming-zipformer-en-2023-06-26",
     f"{GH_SHERPA}/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2", True),
    ("vits-piper-en_US-lessac-medium", f"{GH_SHERPA}/tts-models/vits-piper-en_US-lessac-medium.tar.bz2", True),
    # extra voices used only to synthesise *user* test utterances for the benchmarks
    ("vits-piper-en_US-ryan-medium", f"{GH_SHERPA}/tts-models/vits-piper-en_US-ryan-medium.tar.bz2", True),
    ("vits-piper-en_GB-alba-medium", f"{GH_SHERPA}/tts-models/vits-piper-en_GB-alba-medium.tar.bz2", True),
]

HF_REPOS = [
    ("HuggingFaceTB/SmolVLM-256M-Instruct", "hf/SmolVLM-256M-Instruct",
     ["*.json", "*.txt", "*.jinja", "onnx/vision_encoder_int8.onnx", "onnx/embed_tokens_int8.onnx",
      "onnx/decoder_model_merged_int8.onnx"]),
    ("Qwen/Qwen2.5-0.5B-Instruct", "hf/Qwen2.5-0.5B-Instruct", ["*.json", "*.safetensors", "*.txt"]),
]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "realtime-voice-agent/1.0"})
    t0, done = time.time(), 0
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
    tmp.replace(dest)
    print(f"    {done / 1e6:.1f} MB in {time.time() - t0:.1f}s", flush=True)


def fetch_archives() -> None:
    for rel, url, is_archive in ARCHIVES:
        target = MODELS / rel
        if target.exists():
            print(f"[skip] {rel}")
            continue
        print(f"[get ] {rel}", flush=True)
        if is_archive:
            arc = MODELS / f"{rel}.tar.bz2"
            _download(url, arc)
            with tarfile.open(arc, "r:bz2") as tf:
                tf.extractall(MODELS, filter="data")
            arc.unlink()
        else:
            _download(url, target)


def fetch_hf() -> None:
    from huggingface_hub import snapshot_download

    for repo, rel, patterns in HF_REPOS:
        print(f"[hf  ] {repo}", flush=True)
        snapshot_download(repo, local_dir=str(MODELS / rel), allow_patterns=patterns)


def build_llm() -> None:
    out = MODELS / "ort" / "qwen2.5-0.5b-int4"
    if (out / "genai_config.json").exists():
        print("[skip] ort/qwen2.5-0.5b-int4")
        return
    print("[build] Qwen2.5-0.5B-Instruct -> int4 ONNX (onnxruntime-genai builder)", flush=True)
    cmd = [sys.executable, "-m", "onnxruntime_genai.models.builder", "-m", "Qwen/Qwen2.5-0.5B-Instruct",
           "-i", str(MODELS / "hf" / "Qwen2.5-0.5B-Instruct"), "-o", str(out), "-p", "int4", "-e", "cpu",
           "-c", str(MODELS / "ort" / "cache")]
    subprocess.run(cmd, check=True)
    shutil.rmtree(MODELS / "ort" / "cache", ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true", help="skip the int4 ONNX conversion")
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    fetch_archives()
    fetch_hf()
    if not args.no_build:
        build_llm()
    print("All models ready in", MODELS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
