"""Central configuration (environment variables / .env), validated with pydantic-settings."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    # ---- server (host/port are given to uvicorn on the command line) ----------------------
    models_dir: Path = ROOT_DIR / "models"
    frontend_dist: Path = ROOT_DIR / "frontend" / "dist"
    log_level: str = "INFO"
    metrics_log_path: Path = ROOT_DIR / "benchmarks" / "results" / "live_turns.jsonl"

    # ---- audio / VAD (Phase 1) ----------------------------------------------------------
    sample_rate: int = 16000
    vad_backend: Literal["silero", "energy"] = "silero"
    vad_start_threshold: float = 0.5        # speech prob to enter speech
    vad_end_threshold: float = 0.35         # speech prob below which counts as silence (hysteresis)
    vad_min_speech_ms: int = 96             # speech must persist this long to open a turn
    vad_speculative_silence_ms: int = 128   # silence that triggers *speculative* response generation
    vad_endpoint_silence_ms: int = 320      # silence that confirms end-of-utterance (releases audio)
    vad_preroll_ms: int = 320               # audio kept before speech onset (fed to ASR)
    vad_max_utterance_s: float = 20.0

    # ---- barge-in (Phase 4) ------------------------------------------------------------------
    bargein_enabled: bool = True
    bargein_threshold: float = 0.6          # stricter than normal start (echo robustness)
    bargein_min_speech_ms: int = 64         # 2 Silero windows
    bargein_echo_gate: bool = True          # adaptive double-talk detector against residual echo
    bargein_echo_margin: float = 2.0        # mic must exceed the estimated echo level by ~6 dB
    bargein_min_coupling: float = 0.05      # floor on the residual-echo coupling estimate (-26 dB)

    # ---- ASR -------------------------------------------------------------------------------
    asr_backend: Literal["sherpa", "openai"] = "sherpa"
    asr_model_dir: str = "sherpa-onnx-streaming-zipformer-en-2023-06-26"
    asr_threads: int = 1
    asr_tail_padding_ms: int = 400
    asr_spec_tail_padding_ms: int = 600

    # ---- vision (Phase 2) --------------------------------------------------------------------
    video_max_side: int = 448               # client-side downsample target (long side, px)
    video_fps_active: float = 4.0           # client fps when the scene is changing
    video_fps_idle: float = 1.0             # client fps when the scene is static
    keyframe_change_threshold: float = 0.22  # combined scene-change score to emit a keyframe
    keyframe_max_interval_s: float = 8.0    # refresh keyframe at least this often (drift guard)
    keyframe_min_interval_s: float = 0.4    # debounce
    keyframe_blur_threshold: float = 40.0   # variance of Laplacian below => blurry, deferred
    keyframe_buffer_size: int = 6
    captioner_backend: Literal["smolvlm", "none"] = "smolvlm"
    captioner_model_dir: str = "hf/SmolVLM-256M-Instruct"   # ONNX int8 parts + processor files
    captioner_threads: int = 2
    captioner_max_tokens: int = 48

    # ---- LLM (Phase 3) -----------------------------------------------------------------------
    llm_provider: Literal["local", "openai", "anthropic"] = "local"
    llm_local_model_dir: str = "ort/qwen2.5-0.5b-int4"     # onnxruntime-genai model (built by download_models.py)
    llm_threads: int = 4
    llm_ctx: int = 4096
    llm_max_tokens: int = 120
    llm_temperature: float = 0.5            # cloud providers only (the local model decodes greedily)
    llm_send_images: bool = True            # send the latest keyframe to vision-capable cloud LLMs
    history_max_turns: int = 8
    prefill_min_interval_ms: int = 400   # throttle for speculative KV prefill during speech

    # OpenAI-compatible endpoint (OpenAI, Groq, Gemini-OpenAI, OpenRouter, Ollama, vLLM, LM Studio)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.groq.com/openai/v1"
    openai_model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    openai_asr_model: str = "whisper-large-v3-turbo"

    # Anthropic
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high"] = "low"

    # ---- TTS ----------------------------------------------------------------------------
    tts_model_dir: str = "vits-piper-en_US-lessac-medium"
    tts_threads: int = 3                    # with the 3-word first chunk: first-chunk TTS 152 -> 111 ms median (10 runs)
    tts_speed: float = 1.05
    tts_first_chunk_min_words: int = 1
    tts_first_chunk_max_words: int = 3      # first audible chunk: 1-3 words (fewer tokens before the first sound)
    tts_chunk_max_words: int = 28

    system_prompt: str = Field(
        default=(
            "You are Iris, a friendly real-time voice assistant that can see the user through their camera. "
            "Replies are spoken aloud, so answer in one to three short conversational sentences, "
            "with no lists, markdown, or emojis. Each user message may start with a [Camera] note that "
            "describes what the camera currently shows; use it to answer questions about what you see, "
            "and never claim to see something the note does not mention."
        )
    )

    def model_path(self, rel: str) -> Path:
        return self.models_dir / rel


@lru_cache
def get_settings() -> Settings:
    return Settings()
