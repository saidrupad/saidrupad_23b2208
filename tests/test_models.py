"""Tests against the real local models (skipped when the models are not downloaded)."""
from __future__ import annotations

import asyncio
import difflib
import json
import threading
import time

import cv2
import numpy as np
import pytest
import soundfile as sf

from .conftest import DATA, needs_models

pytestmark = [pytest.mark.models, needs_models]


def utterances(n=3):
    meta = json.loads((DATA / "utterances.json").read_text())[:n]
    return [(m, sf.read(DATA / "utterances" / m["file"], dtype="float32")[0]) for m in meta]


def test_silero_detects_real_speech(settings):
    from backend.app.audio.vad import SileroVAD

    vad = SileroVAD(settings.model_path("silero_vad.onnx"))
    _, x = utterances(1)[0]
    probs = [vad(x[i:i + 512]) for i in range(0, len(x) - 512, 512)]
    assert max(probs) > 0.9
    vad.reset()
    noise = np.random.default_rng(0).normal(0, 0.003, 16000).astype(np.float32)
    assert max(vad(noise[i:i + 512]) for i in range(0, 15872, 512)) < 0.3


def test_asr_shadow_stream_gives_final_quality_transcript_early(settings):
    """The speculative transcript (taken at the 128 ms pause) must equal the endpoint transcript."""
    from backend.app.asr.base import SherpaStreamingASR, UtteranceASR

    asr = SherpaStreamingASR(settings.model_path(settings.asr_model_dir), 1, settings.asr_tail_padding_ms,
                             settings.asr_spec_tail_padding_ms)
    for meta, x in utterances(4):
        # same timing as the live pipeline: speculative pause after 128 ms of silence, endpoint at 320 ms
        u = UtteranceASR(asr)
        x = np.concatenate([x, np.zeros(int(0.128 * 16000), np.float32)])
        for i in range(0, len(x), 512):
            u.accept(x[i:i + 512])
        spec = u.speculative_final()
        u.accept(np.zeros(int(0.192 * 16000), np.float32))
        final = u.final()
        assert spec == final
        # letters-only similarity: tolerant to "to day" vs "today", strict enough to catch garbage
        norm = lambda s_: "".join(ch for ch in s_.lower() if ch.isalpha())  # noqa: E731
        assert difflib.SequenceMatcher(None, norm(meta["text"]), norm(final)).ratio() > 0.75, (meta["text"], final)


def test_piper_tts_and_cancellation(settings):
    from backend.app.tts.piper import PiperTTS

    tts = PiperTTS(settings.model_path(settings.tts_model_dir), 2)
    pcm = tts.synthesize("Hello there, how are you today?")
    assert pcm.dtype == np.int16 and len(pcm) > 0.8 * tts.sample_rate
    ev = threading.Event()
    ev.set()
    assert len(tts.synthesize("This sentence should never be spoken at all.", ev)) < len(pcm)


def test_smolvlm_caption_mentions_the_object(settings):
    from backend.app.vision.captioner import SmolVLMCaptioner
    from benchmarks.synthetic import render_scene

    cap = SmolVLMCaptioner(settings.model_path("hf/SmolVLM-256M-Instruct"), 2, 48)
    img = render_scene("smiley", 1.0, np.random.default_rng(0))
    text, timing = cap.caption(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    assert "smil" in text.lower() or "face" in text.lower(), text


async def test_llm_worker_survives_cancel_rewind_sequences_and_restarts(settings):
    """Regression: a cancelled generation followed by a diverging prefill used to crash the worker
    ("Cannot rewind to a length greater than the current sequence length")."""
    from backend.app.llm.base import GenStats, Prompt
    from backend.app.llm.local_ort import LocalOrtLLM

    llm = LocalOrtLLM(settings.model_path("ort/qwen2.5-0.5b-int4"), 4, 2048, 40)
    try:
        sysmsg = "You are a helpful assistant. Answer briefly."

        async def ask(text, stop_after=None):
            cancel = threading.Event()
            out = ""
            async for d in llm.stream(Prompt(sysmsg, [], text), cancel, GenStats()):
                out += d
                if stop_after and len(out) > stop_after:
                    break                       # consumer stops early (barge-in)
            return out

        assert "paris" in (await ask("What is the capital of France?")).lower()
        for i in range(4):
            await llm.speculative_prefill(Prompt(sysmsg, [], ""), f"Tell me about number {i}")
            await ask("Tell me a long story about dragons.", stop_after=10)
            await llm.speculative_prefill(Prompt(sysmsg, [{"role": "user", "content": "hi"},
                                                         {"role": "assistant", "content": "hello"}], ""), "What")
        assert llm.proc.is_alive()
        ans = (await ask("What is two plus two?")).lower()
        assert "4" in ans or "four" in ans
        # a dead worker is restarted transparently on the next request
        llm.proc.kill()
        llm.proc.join(5)
        await asyncio.sleep(0.2)
        assert "paris" in (await ask("What is the capital of France?")).lower()
        assert llm.restarts == 1
    finally:
        await llm.aclose()
