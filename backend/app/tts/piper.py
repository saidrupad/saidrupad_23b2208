"""Piper (VITS) text-to-speech via sherpa-onnx. ~0.08 real-time factor on a laptop CPU."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class PiperTTS:
    name = "piper-lessac-medium"

    def __init__(self, model_dir: Path, threads: int = 2, speed: float = 1.0):
        import sherpa_onnx

        t0 = time.perf_counter()
        onnx = next(p for p in model_dir.glob("*.onnx"))
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(onnx), tokens=str(model_dir / "tokens.txt"),
                    data_dir=str(model_dir / "espeak-ng-data")),
                num_threads=threads),
            max_num_sentences=1)
        self.tts = sherpa_onnx.OfflineTts(cfg)
        self.speed = speed
        self.sample_rate = self.tts.sample_rate
        self._lock = threading.Lock()
        self.synthesize("Warm up.")  # first call is ~2.7 s (graph init); pay it at startup
        log.info("Piper TTS loaded in %.1fs (sr=%d)", time.perf_counter() - t0, self.sample_rate)

    def synthesize(self, text: str, cancel: threading.Event | None = None) -> np.ndarray:
        """Blocking; returns int16 PCM. Returns early (empty) if cancelled mid-synthesis."""

        def cb(samples, progress):  # sherpa calls this per sentence; 0 = stop
            return 0 if cancel is not None and cancel.is_set() else 1

        with self._lock:
            audio = self.tts.generate(text, sid=0, speed=self.speed, callback=cb)
        if cancel is not None and cancel.is_set():
            return np.zeros(0, np.int16)
        x = np.asarray(audio.samples, dtype=np.float32)
        return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)
