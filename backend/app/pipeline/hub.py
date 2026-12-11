"""Loads every model once (process-wide) and warms them up, so no turn pays a cold start."""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from ..config import Settings

log = logging.getLogger(__name__)


class ModelHub:
    def __init__(self, settings: Settings):
        self.s = settings
        self.asr = None
        self.tts = None
        self.llm = None
        self.captioner = None
        self.tts_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        self.ready = asyncio.Event()
        self.error: str | None = None
        self.load_times: dict[str, float] = {}

    def _timed(self, name: str, fn):
        t0 = time.perf_counter()
        out = fn()
        self.load_times[name] = round(time.perf_counter() - t0, 2)
        return out

    def _load_sync(self) -> None:
        s = self.s
        if s.asr_backend == "sherpa":
            from ..asr.base import SherpaStreamingASR
            self.asr = self._timed("asr", lambda: SherpaStreamingASR(s.model_path(s.asr_model_dir), s.asr_threads,
                                                                      s.asr_tail_padding_ms, s.asr_spec_tail_padding_ms))
        else:
            from ..asr.base import OpenAIWhisperASR
            if not s.openai_api_key:
                raise RuntimeError("ASR_BACKEND=openai requires OPENAI_API_KEY")
            self.asr = OpenAIWhisperASR(s.openai_base_url, s.openai_api_key, s.openai_asr_model)

        from ..tts.piper import PiperTTS
        self.tts = self._timed("tts", lambda: PiperTTS(s.model_path(s.tts_model_dir), s.tts_threads, s.tts_speed))

        if s.llm_provider == "local":
            from ..llm.local_ort import LocalOrtLLM
            self.llm = self._timed("llm", lambda: LocalOrtLLM(s.model_path(s.llm_local_model_dir), s.llm_threads,
                                                               s.llm_ctx, s.llm_max_tokens))
        elif s.llm_provider == "openai":
            from ..llm.openai_compat import OpenAICompatLLM
            if not s.openai_api_key and "localhost" not in s.openai_base_url:
                raise RuntimeError("LLM_PROVIDER=openai requires OPENAI_API_KEY (or a localhost base URL)")
            self.llm = OpenAICompatLLM(s.openai_base_url, s.openai_api_key, s.openai_model, s.llm_max_tokens,
                                       s.llm_temperature, s.llm_send_images)
        else:
            from ..llm.anthropic_llm import AnthropicLLM
            self.llm = AnthropicLLM(s.anthropic_model, s.llm_max_tokens, s.anthropic_effort, s.llm_send_images)

        if s.captioner_backend == "smolvlm":
            from ..vision.captioner import SmolVLMCaptioner
            self.captioner = self._timed("captioner", lambda: SmolVLMCaptioner(
                s.model_path(s.captioner_model_dir), s.captioner_threads, s.captioner_max_tokens))

    async def load(self) -> None:
        try:
            await asyncio.get_running_loop().run_in_executor(None, self._load_sync)
            t0 = time.perf_counter()
            await self.llm.warmup(self.s.system_prompt)
            self.load_times["llm_warmup"] = round(time.perf_counter() - t0, 2)
            log.info("models ready: %s", self.load_times)
        except Exception as e:  # keep the server up so /api/health can report the problem
            log.exception("model loading failed")
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.ready.set()

    def describe(self) -> dict:
        s = self.s
        return {
            "asr": getattr(self.asr, "name", None), "tts": getattr(self.tts, "name", None),
            "llm": getattr(self.llm, "name", None), "vision_llm": bool(getattr(self.llm, "supports_vision", False)),
            "captioner": "smolvlm-256m-onnx-int8" if self.captioner else None, "vad": s.vad_backend,
            "load_times_s": self.load_times,
        }

    async def close(self) -> None:
        if self.llm is not None:
            await self.llm.aclose()
        self.tts_pool.shutdown(wait=False, cancel_futures=True)
