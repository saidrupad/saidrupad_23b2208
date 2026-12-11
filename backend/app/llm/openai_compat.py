"""Streaming client for any OpenAI-compatible /chat/completions endpoint.

Works with Groq, OpenAI, Gemini's OpenAI endpoint, OpenRouter, Ollama, vLLM, LM Studio and
llama.cpp's llama-server. When the model is vision-capable the latest keyframe is attached as a
base64 JPEG data URI, so the VLM sees the actual pixels and not only the caption.
"""
from __future__ import annotations

import base64
import json
import logging
import threading
import time
from typing import AsyncIterator

import httpx

from .base import GenStats, LLMProvider, Prompt

log = logging.getLogger(__name__)


class OpenAICompatLLM(LLMProvider):
    def __init__(self, base_url: str, api_key: str, model: str, max_tokens: int, temperature: float,
                 send_images: bool = True):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.supports_vision = send_images
        self.name = f"openai-compat:{model}"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        # keep-alive connection pool: avoids a TLS handshake (~100-200 ms) on every turn
        self.client = httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(30.0, connect=5.0),
                                        limits=httpx.Limits(max_keepalive_connections=4), http2=False)

    def _messages(self, prompt: Prompt) -> list[dict]:
        msgs: list[dict] = [{"role": "system", "content": prompt.system}, *prompt.history]
        if self.supports_vision and prompt.image_jpeg:
            b64 = base64.b64encode(prompt.image_jpeg).decode()
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": prompt.user_content()},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]})
        else:
            msgs.append({"role": "user", "content": prompt.user_content()})
        return msgs

    async def warmup(self, system: str) -> None:
        try:  # open the TCP/TLS connection ahead of the first turn
            await self.client.get(f"{self.base_url}/models", timeout=5.0)
        except httpx.HTTPError as e:
            log.warning("LLM warmup request failed: %s", e)

    async def stream(self, prompt: Prompt, cancel: threading.Event, stats: GenStats) -> AsyncIterator[str]:
        body = {"model": self.model, "messages": self._messages(prompt), "stream": True,
                "max_tokens": self.max_tokens, "temperature": self.temperature}
        t0 = time.perf_counter()
        async with self.client.stream("POST", f"{self.base_url}/chat/completions", json=body) as r:
            if r.status_code >= 400:
                detail = (await r.aread()).decode(errors="ignore")[:300]
                raise RuntimeError(f"LLM HTTP {r.status_code}: {detail}")
            async for line in r.aiter_lines():
                if cancel.is_set():
                    break
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    stats.prompt_tokens = chunk["usage"].get("prompt_tokens", 0)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content")
                if delta:
                    if stats.completion_tokens == 0:
                        stats.prefill_ms = round((time.perf_counter() - t0) * 1000, 1)
                    stats.completion_tokens += 1
                    yield delta

    async def aclose(self) -> None:
        await self.client.aclose()
