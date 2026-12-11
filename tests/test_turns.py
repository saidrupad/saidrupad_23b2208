"""Turn-taking logic with fake LLM / TTS providers (no models): streaming order, conversation context,
speculative start (hit and miss), barge-in cancellation and the echo gate."""
from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from backend.app.llm.base import GenStats, LLMProvider, Prompt
from backend.app.metrics import MetricsLog, now_ms
from backend.app.pipeline.events import EventBus, SpeechEnded, SpeechPaused, SpeechStarted
from backend.app.pipeline.outbox import Outbox
from backend.app.pipeline.turn_manager import TurnManager
from backend.app.protocol import TTS_AUDIO


class FakeLLM(LLMProvider):
    name = "fake"
    supports_vision = False

    def __init__(self, reply="The square is blue. It is next to a yellow triangle.", token_ms=5.0):
        self.reply, self.token_ms = reply, token_ms
        self.prompts: list[Prompt] = []
        self.cancelled = 0

    async def stream(self, prompt: Prompt, cancel: threading.Event, stats: GenStats):
        self.prompts.append(prompt)
        words = self.reply.split(" ")
        try:
            for i, w in enumerate(words):
                await asyncio.sleep(self.token_ms / 1000)
                if cancel.is_set():
                    return
                yield (" " if i else "") + w
        except (asyncio.CancelledError, GeneratorExit):
            self.cancelled += 1
            raise

    async def speculative_prefill(self, prompt, partial_text):
        return None

    async def warmup(self, system):
        return None

    async def aclose(self):
        return None


class FakeTTS:
    sample_rate = 22050

    def synthesize(self, text: str, cancel: threading.Event | None = None) -> np.ndarray:
        n = int(0.08 * self.sample_rate * max(1, len(text.split())))   # 80 ms per word
        return (2000 * np.sin(np.arange(n) / 8)).astype(np.int16)


class Harness:
    def __init__(self, settings, llm=None):
        self.sent: list[tuple[float, object]] = []
        self.llm = llm or FakeLLM()
        self.out = Outbox(self._text, self._bytes)
        self.tm = TurnManager(settings, self.llm, FakeTTS(), ThreadPoolExecutor(1), self.out, MetricsLog(None),
                              scene_note=lambda: "A blue square and a yellow triangle.",
                              latest_jpeg=lambda: None, on_speech_start=lambda: None)
        self.task = asyncio.create_task(self.out.run())

    async def _text(self, s: str):
        self.sent.append((now_ms(), json.loads(s)))

    async def _bytes(self, b: bytes):
        self.sent.append((now_ms(), b))

    def events(self, kind=None):
        return [m for _, m in self.sent if isinstance(m, dict) and (kind is None or m.get("type") == kind)]

    def audio(self, turn=None):
        out = [b for _, b in self.sent if isinstance(b, bytes) and b[0] == TTS_AUDIO]
        return [b for b in out if turn is None or int.from_bytes(b[1:5], "little") == turn]

    async def wait(self, cond, timeout=5.0):
        t = asyncio.get_running_loop().time()
        while not cond():
            if asyncio.get_running_loop().time() - t > timeout:
                raise TimeoutError
            await asyncio.sleep(0.005)

    async def close(self):
        await self.tm.close()
        self.task.cancel()


@pytest.fixture
def settings_fast(settings):
    return settings.model_copy(update={"metrics_log_path": None})


async def test_text_turn_streams_audio_and_records_context(settings_fast):
    h = Harness(settings_fast)
    h.tm.submit_text("What color is the square?")
    await h.wait(lambda: h.events("assistant_end"))
    end = h.events("assistant_end")[0]
    assert end["text"].startswith("The square is blue") and not end["interrupted"]
    frames = h.audio()
    assert len(frames) > 5                                   # chunked: many 100 ms frames, not one blob
    kinds = [m["type"] if isinstance(m, dict) else "audio" for _, m in h.sent]
    assert kinds.index("assistant_start") < kinds.index("audio") < kinds.index("assistant_end")
    # the camera note travels with the user message; the reply becomes conversation history
    assert h.llm.prompts[0].camera_note.startswith("A blue square")
    assert h.tm.history[0]["role"] == "user" and "What color is the square?" in h.tm.history[0]["content"]
    assert h.tm.history[1] == {"role": "assistant", "content": end["text"].strip()}
    m = end["metrics"]
    assert m["ttfab_from_speech_end_ms"] is not None and m["llm_ttft_ms"] is not None
    await h.close()


async def test_multi_turn_history_is_sent_to_the_llm(settings_fast):
    h = Harness(settings_fast, FakeLLM("Nice to meet you, Maria."))
    h.tm.submit_text("My name is Maria.")
    await h.wait(lambda: len(h.events("assistant_end")) == 1)
    h.llm.reply = "Your name is Maria."
    h.tm.submit_text("What is my name?")
    await h.wait(lambda: len(h.events("assistant_end")) == 2)
    msgs = h.llm.prompts[1].text_messages()
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "My name is Maria." in msgs[1]["content"] and msgs[2]["content"] == "Nice to meet you, Maria."
    h.tm.reset()
    h.tm.submit_text("What is my name?")
    await h.wait(lambda: len(h.events("assistant_end")) == 3)
    assert [m["role"] for m in h.llm.prompts[2].text_messages()] == ["system", "user"]   # reset clears it
    await h.close()


async def test_history_is_bounded(settings_fast):
    s = settings_fast.model_copy(update={"history_max_turns": 2})
    h = Harness(s, FakeLLM("ok."))
    for i in range(7):
        h.tm.submit_text(f"message {i}")
        await h.wait(lambda i=i: len(h.events("assistant_end")) == i + 1)
    assert len(h.tm.history) <= 2 * 2
    assert "message 6" in h.tm.history[-2]["content"]
    await h.close()


async def test_barge_in_cancels_generation_and_playback(settings_fast):
    h = Harness(settings_fast, FakeLLM(" ".join(["word"] * 400) + ".", token_ms=20))
    h.tm.submit_text("Tell me a long story.")
    await h.wait(lambda: len(h.audio()) >= 3)
    assert h.tm.assistant_active()
    t0 = now_ms()
    await h.tm.on_event(SpeechStarted(t0, t0 - 64, t0 - 64, barge_in=True))
    await h.wait(lambda: h.events("assistant_end"))
    intr = h.events("interrupt")[0]
    assert intr["turn_id"] == 1
    t_intr = next(t for t, m in h.sent if isinstance(m, dict) and m.get("type") == "interrupt")
    assert t_intr - t0 < 150                           # control message written well within the budget
    n_after = sum(1 for t, m in h.sent if isinstance(m, bytes) and t > t_intr)
    assert n_after == 0                                # nothing of the interrupted turn is sent afterwards
    assert h.events("assistant_end")[0]["interrupted"]
    assert h.tm.history[-1]["content"].endswith("...")  # history records what was actually spoken
    await h.wait(lambda: h.events("barge_in"))
    b = h.events("barge_in")[0]
    assert b["onset_to_cancel_ms"] < 150
    await h.close()


async def test_speculative_hit_releases_prepared_audio(settings_fast):
    h = Harness(settings_fast)
    t = now_ms()
    await h.tm.on_event(SpeechStarted(t, t, t, barge_in=False))
    await h.tm.on_event(SpeechPaused(t + 500, t + 372, t + 372, "What color is the square?", t + 520))
    await asyncio.sleep(0.3)                             # LLM + TTS run while we wait for the endpoint
    assert h.audio() == [] and h.events("assistant_start") == []   # gated: nothing leaks before the endpoint
    await h.tm.on_event(SpeechEnded(t + 692, t + 372, t + 372, "What color is the square?", t + 700, 400))
    await h.wait(lambda: h.audio())
    assert h.tm.spec["hit"] == 1 and h.tm.spec["miss"] == 0
    await h.wait(lambda: h.events("assistant_end"))
    end = h.events("assistant_end")[0]
    assert end["speculative_hit"] is True
    assert end["metrics"]["ttfab_from_endpoint_ms"] < 50    # audio was ready at the endpoint
    await h.close()


async def test_speculative_miss_restarts_with_final_text(settings_fast):
    h = Harness(settings_fast)
    t = now_ms()
    await h.tm.on_event(SpeechStarted(t, t, t, barge_in=False))
    await h.tm.on_event(SpeechPaused(t + 500, t + 372, t + 372, "What color is", t + 520))
    await asyncio.sleep(0.05)
    await h.tm.on_event(SpeechEnded(t + 900, t + 600, t + 600, "What color is the square?", t + 910, 600))
    await h.wait(lambda: h.events("assistant_end"))
    assert h.tm.spec["miss"] == 1
    assert h.events("assistant_start")[0]["user_text"] == "What color is the square?"
    assert h.llm.prompts[-1].user_text == "What color is the square?"
    await h.close()


async def test_echo_gate_suppresses_echo_but_passes_user_speech(settings):
    from backend.app.pipeline.audio_pipeline import AudioPipeline

    far = 0.2
    ap = AudioPipeline.__new__(AudioPipeline)          # only the gate under test, no models
    ap.s = settings
    ap.far_end_level = lambda t: far
    ap.stats = {"echo_gated": 0}
    from collections import deque
    ap._ratios = deque(maxlen=60)
    rng = np.random.default_rng(0)
    for _ in range(40):                                # assistant talking, mic hears -20 dB echo only
        echo = (0.1 * far * rng.standard_normal(512)).astype(np.float32)
        assert ap._echo_gate(echo, 0.9, 0.0) == 0.0
    assert ap.stats["echo_gated"] == 40
    user = (0.15 * rng.standard_normal(512)).astype(np.float32)     # user talks at a normal level
    assert ap._echo_gate(user, 0.9, 0.0) == 0.9
    far = 0.0                                          # nothing playing: the gate is transparent
    assert ap._echo_gate(echo, 0.7, 0.0) == 0.7
