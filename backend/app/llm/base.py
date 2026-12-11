"""LLM provider interface + prompt assembly shared by every backend."""
from __future__ import annotations

import abc
import asyncio
import threading
from dataclasses import dataclass, field
from typing import AsyncIterator


@dataclass
class Prompt:
    system: str
    history: list[dict]                 # [{"role": "user"|"assistant", "content": str}, ...]
    user_text: str
    camera_note: str = ""
    image_jpeg: bytes | None = None     # latest keyframe, only sent to vision-capable providers

    def user_content(self) -> str:
        return f"[Camera] {self.camera_note}\n{self.user_text}" if self.camera_note else self.user_text

    def user_prefix(self) -> str:
        """The part of the user message known *before* the user finishes speaking."""
        return f"[Camera] {self.camera_note}\n" if self.camera_note else ""

    def text_messages(self) -> list[dict]:
        return [{"role": "system", "content": self.system}, *self.history,
                {"role": "user", "content": self.user_content()}]


@dataclass
class GenStats:
    prompt_tokens: int = 0
    reused_tokens: int = 0
    prefill_ms: float = 0.0
    completion_tokens: int = 0
    extra: dict = field(default_factory=dict)


class LLMProvider(abc.ABC):
    name: str = "base"
    supports_vision: bool = False

    @abc.abstractmethod
    def stream(self, prompt: Prompt, cancel: threading.Event, stats: GenStats) -> AsyncIterator[str]:
        """Yield text deltas as they are generated. Must stop promptly when ``cancel`` is set."""

    async def speculative_prefill(self, prompt: Prompt, partial_text: str) -> None:
        """Optionally pre-compute KV state for a prompt whose user text is still growing."""
        return None

    async def warmup(self, system: str) -> None:
        return None

    async def aclose(self) -> None:
        return None


async def iterate_in_thread(gen_factory, cancel: threading.Event) -> AsyncIterator[str]:
    """Run a blocking generator in a worker thread and yield its items asynchronously.

    ``gen_factory(stop)`` receives a private stop event. It is set when the consumer stops early
    (task cancelled = barge-in) *or* when ``cancel`` is set; the caller's ``cancel`` event itself is
    never modified here (other stages such as TTS share it).
    """
    loop = asyncio.get_running_loop()
    stop = threading.Event()
    q: asyncio.Queue = asyncio.Queue()
    sentinel = object()

    def worker():
        try:
            for item in gen_factory(stop):
                loop.call_soon_threadsafe(q.put_nowait, item)
                if cancel.is_set() or stop.is_set():
                    break
        except BaseException as e:  # surface errors to the consumer
            loop.call_soon_threadsafe(q.put_nowait, e)
        finally:
            loop.call_soon_threadsafe(q.put_nowait, sentinel)

    fut = loop.run_in_executor(None, worker)
    try:
        while True:
            item = await q.get()
            if item is sentinel:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        # do not await the worker: it exits at its next stop check (one decode step)
        fut.add_done_callback(lambda f: f.exception())
