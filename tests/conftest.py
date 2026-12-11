from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import backend.app  # noqa: E402,F401  (Windows DLL import order: onnxruntime-genai before sherpa-onnx)
from backend.app.config import Settings  # noqa: E402

MODELS = ROOT / "models"
DATA = ROOT / "benchmarks" / "data"


def have(*rel: str) -> bool:
    return all((MODELS / r).exists() for r in rel)


needs_models = pytest.mark.skipif(
    not have("silero_vad.onnx", "sherpa-onnx-streaming-zipformer-en-2023-06-26", "vits-piper-en_US-lessac-medium",
             "ort/qwen2.5-0.5b-int4", "hf/SmolVLM-256M-Instruct"),
    reason="models not downloaded (python scripts/download_models.py)")


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)
