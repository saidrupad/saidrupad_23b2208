"""Latency instrumentation: monotonic clock, per-turn stage timelines and summary statistics."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


def now_ms() -> float:
    """Monotonic server clock in milliseconds (all server-side latencies use this)."""
    return time.perf_counter() * 1000.0


def summarize(values: Iterable[float]) -> dict[str, float]:
    xs = sorted(v for v in values if v is not None and not math.isnan(v))
    if not xs:
        return {"n": 0}
    n = len(xs)

    def pct(p: float) -> float:
        # linear interpolation percentile (same as numpy 'linear')
        k = (n - 1) * p
        f, c = math.floor(k), math.ceil(k)
        return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)

    mean = sum(xs) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 1),
        "median": round(pct(0.5), 1),
        "p90": round(pct(0.9), 1),
        "p95": round(pct(0.95), 1),
        "min": round(xs[0], 1),
        "max": round(xs[-1], 1),
        "std": round(std, 1),
    }


@dataclass
class TurnMetrics:
    """Timeline of one assistant turn. All t_* values are server monotonic ms."""

    turn_id: int
    t_speech_start: float | None = None
    t_speech_end: float | None = None          # server receipt of the last voiced audio window
    t_speculative: float | None = None         # speculative pipeline launched
    t_endpoint: float | None = None            # endpoint confirmed (silence >= endpoint_ms)
    t_asr_final: float | None = None
    t_llm_request: float | None = None
    t_llm_first_token: float | None = None
    t_first_chunk_text: float | None = None    # first clause handed to TTS
    t_tts_first_audio: float | None = None     # first PCM synthesized
    t_first_audio_sent: float | None = None    # first TTS frame written to the socket
    t_last_audio_sent: float | None = None
    t_done: float | None = None
    speculative_hit: bool | None = None
    interrupted: bool = False
    user_text: str = ""
    assistant_text: str = ""
    llm_provider: str = ""
    tokens: int = 0
    audio_ms: float = 0.0
    visual_context: str = ""
    extra: dict = field(default_factory=dict)

    def derived(self) -> dict[str, float | None]:
        def d(a: float | None, b: float | None) -> float | None:
            return round(b - a, 1) if a is not None and b is not None else None

        return {
            "ttfab_from_speech_end_ms": d(self.t_speech_end, self.t_first_audio_sent),
            "ttfab_from_endpoint_ms": d(self.t_endpoint, self.t_first_audio_sent),
            "endpoint_delay_ms": d(self.t_speech_end, self.t_endpoint),
            "asr_finalize_ms": d(self.t_speculative or self.t_endpoint, self.t_asr_final),
            "llm_ttft_ms": d(self.t_llm_request, self.t_llm_first_token),
            "first_clause_ms": d(self.t_llm_request, self.t_first_chunk_text),
            "tts_first_chunk_ms": d(self.t_first_chunk_text, self.t_tts_first_audio),
            "pipeline_ms": d(self.t_speculative or self.t_endpoint, self.t_tts_first_audio),
        }

    def to_dict(self) -> dict:
        out = asdict(self)
        out.update(self.derived())
        return out


class MetricsLog:
    """Append-only JSONL log of finished turns (source for the live statistics panel)."""

    def __init__(self, path: Path | None):
        self.path = path
        self.turns: list[dict] = []

    def record(self, turn: TurnMetrics) -> dict:
        row = turn.to_dict()
        row["wall_time"] = time.time()
        self.turns.append(row)
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            except OSError:
                pass
        return row

    def stats(self) -> dict:
        rows = [r for r in self.turns if not r.get("interrupted") or r.get("t_first_audio_sent")]
        keys = ["ttfab_from_speech_end_ms", "ttfab_from_endpoint_ms", "llm_ttft_ms", "tts_first_chunk_ms"]
        return {k: summarize(r[k] for r in rows if r.get(k) is not None) for k in keys}
