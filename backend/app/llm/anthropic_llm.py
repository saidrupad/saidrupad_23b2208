"""Claude provider (official ``anthropic`` SDK, async streaming, vision via base64 JPEG).

Credentials are resolved by the SDK: ANTHROPIC_API_KEY, or an ``ant auth login`` profile.
The model defaults to ``claude-opus-5-5``; set ANTHROPIC_MODEL to change it.
Effort is set low by default because this is a latency-critical, short-answer route.
"""
from __future__ import annotations

import base64
import logging
import threading
import time
from typing import AsyncIterator

from .base import GenStats, LLMProvider, Prompt

log = logging.getLogger(__name__)


class AnthropicLLM(LLMProvider):
    supports_vision = True

    def __init__(self, model: str, max_tokens: int, effort: str = "low", send_images: bool = True):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.AsyncAnthropic()
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.supports_vision = send_images
        self.name = f"anthropic:{model}"

    def _messages(self, prompt: Prompt) -> list[dict]:
        msgs = [dict(m) for m in prompt.history]
        content: list[dict] = []
        if self.supports_vision and prompt.image_jpeg:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": base64.standard_b64encode(prompt.image_jpeg).decode()}})
        content.append({"type": "text", "text": prompt.user_content()})
        msgs.append({"role": "user", "content": content})
        return msgs

    async def stream(self, prompt: Prompt, cancel: threading.Event, stats: GenStats) -> AsyncIterator[str]:
        t0 = time.perf_counter()
        # The system prompt is static, so it is marked cacheable (prefix caching on the API side).
        async with self.client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": prompt.system, "cache_control": {"type": "ephemeral"}}],
            messages=self._messages(prompt),
            output_config={"effort": self.effort},
        ) as stream:
            async for text in stream.text_stream:
                if cancel.is_set():
                    break
                if stats.completion_tokens == 0:
                    stats.prefill_ms = round((time.perf_counter() - t0) * 1000, 1)
                stats.completion_tokens += 1
                yield text

    async def aclose(self) -> None:
        await self.client.close()
