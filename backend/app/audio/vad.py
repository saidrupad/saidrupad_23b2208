"""Voice activity detection.

* ``SileroVAD``  - Silero VAD v5 run directly with onnxruntime (512-sample windows @16 kHz, ~0.3 ms/window).
* ``EnergyVAD``  - adaptive-noise-floor energy detector, used as a baseline in the VAD benchmark.
* ``VADStateMachine`` - turns per-window speech probabilities into utterance events with hysteresis,
  minimum-speech debouncing, a two-stage endpoint (speculative pause -> confirmed end) and a
  separate, stricter barge-in mode used while the assistant is talking.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

WINDOW = 512           # samples per VAD window at 16 kHz
WINDOW_MS = 32.0
_CONTEXT = 64          # Silero v5 expects 64 samples of left context


_SESSIONS: dict[str, object] = {}


class SileroVAD:
    """Stateful per stream; the (stateless) ONNX session is shared between streams."""

    def __init__(self, model_path: Path | str, threads: int = 1):
        import onnxruntime as ort

        key = str(model_path)
        if key not in _SESSIONS:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            # no busy-wait spinning: many ORT pools share a laptop CPU; spinning steals cycles from the LLM/TTS
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            _SESSIONS[key] = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
        self._sess = _SESSIONS[key]
        self._sr = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        """window: float32 [-1,1] of exactly 512 samples -> speech probability."""
        x = np.concatenate([self._context, window.reshape(1, -1).astype(np.float32, copy=False)], axis=1)
        out, self._state = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -_CONTEXT:]
        return float(out[0][0])


class EnergyVAD:
    """Baseline: log-energy relative to a slowly adapting noise floor, squashed into [0, 1]."""

    def __init__(self, margin_db: float = 10.0, slope_db: float = 3.0):
        self.margin_db = margin_db
        self.slope_db = slope_db
        self.reset()

    def reset(self) -> None:
        self._floor_db = -60.0

    def __call__(self, window: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(window.astype(np.float64) ** 2)) + 1e-9)
        db = 20.0 * math.log10(rms)
        # floor tracks quickly downward, slowly upward
        alpha = 0.3 if db < self._floor_db else 0.005
        self._floor_db += alpha * (db - self._floor_db)
        z = (db - self._floor_db - self.margin_db) / self.slope_db
        return 1.0 / (1.0 + math.exp(-z))


class VADEventType(str, Enum):
    SPEECH_START = "speech_start"
    SPEECH_PAUSE = "speech_pause"     # silence reached speculative threshold
    SPEECH_RESUME = "speech_resume"   # speech returned after a pause event
    SPEECH_END = "speech_end"         # endpoint confirmed


@dataclass(slots=True)
class VADEvent:
    type: VADEventType
    t_ms: float                 # server time of the decision
    t_speech_ms: float          # server time of the relevant audio (onset / last voiced window end)
    client_ts_ms: float         # client capture time of that audio window (for client-side latency)
    barge_in: bool = False


@dataclass
class VADParams:
    start_threshold: float = 0.5
    end_threshold: float = 0.35
    min_speech_ms: float = 96
    speculative_silence_ms: float = 160
    endpoint_silence_ms: float = 320
    max_utterance_ms: float = 20000
    bargein_threshold: float = 0.6
    bargein_min_speech_ms: float = 64


class VADStateMachine:
    """Pure state machine (no I/O) so it can be unit-tested with synthetic probability traces."""

    def __init__(self, params: VADParams | None = None):
        self.p = params or VADParams()
        self.barge_in_mode = False
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self._run_speech = 0.0          # consecutive candidate-speech duration (pre-onset)
        self._onset_t = 0.0
        self._onset_cts = 0.0
        self._silence = 0.0             # consecutive silence duration inside speech
        self._paused = False
        self._last_voiced_t = 0.0
        self._last_voiced_cts = 0.0
        self._utt_start = 0.0

    def set_barge_in_mode(self, enabled: bool) -> None:
        self.barge_in_mode = enabled

    def process(self, prob: float, t_end_ms: float, client_ts_ms: float, win_ms: float = WINDOW_MS) -> list[VADEvent]:
        """Feed one window. ``t_end_ms``: server time the window was received; ``client_ts_ms``: its capture time."""
        ev: list[VADEvent] = []
        p = self.p
        if not self.in_speech:
            thr = p.bargein_threshold if self.barge_in_mode else p.start_threshold
            need = p.bargein_min_speech_ms if self.barge_in_mode else p.min_speech_ms
            if prob >= thr:
                if self._run_speech == 0.0:
                    self._onset_t = t_end_ms - win_ms
                    self._onset_cts = client_ts_ms - win_ms
                self._run_speech += win_ms
                if self._run_speech >= need - 1e-6:
                    self.in_speech = True
                    self._silence = 0.0
                    self._paused = False
                    self._utt_start = self._onset_t
                    self._last_voiced_t, self._last_voiced_cts = t_end_ms, client_ts_ms
                    ev.append(VADEvent(VADEventType.SPEECH_START, t_end_ms, self._onset_t, self._onset_cts,
                                       barge_in=self.barge_in_mode))
            else:
                self._run_speech = 0.0
            return ev

        # in speech: hysteresis - a window counts as voiced if prob >= end_threshold
        if prob >= p.end_threshold:
            self._silence = 0.0
            self._last_voiced_t, self._last_voiced_cts = t_end_ms, client_ts_ms
            if self._paused:
                self._paused = False
                ev.append(VADEvent(VADEventType.SPEECH_RESUME, t_end_ms, t_end_ms, client_ts_ms))
        else:
            self._silence += win_ms
            if not self._paused and self._silence >= p.speculative_silence_ms - 1e-6:
                self._paused = True
                ev.append(VADEvent(VADEventType.SPEECH_PAUSE, t_end_ms, self._last_voiced_t, self._last_voiced_cts))
            if self._silence >= p.endpoint_silence_ms - 1e-6:
                ev.append(self._end(t_end_ms))
                return ev
        if t_end_ms - self._utt_start >= p.max_utterance_ms:
            if not self._paused:
                ev.append(VADEvent(VADEventType.SPEECH_PAUSE, t_end_ms, self._last_voiced_t, self._last_voiced_cts))
            ev.append(self._end(t_end_ms))
        return ev

    def _end(self, t_ms: float) -> VADEvent:
        e = VADEvent(VADEventType.SPEECH_END, t_ms, self._last_voiced_t, self._last_voiced_cts)
        self.in_speech = False
        self._run_speech = 0.0
        self._silence = 0.0
        self._paused = False
        return e
