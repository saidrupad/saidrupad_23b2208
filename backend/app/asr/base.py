"""Speech recognition backends.

``SherpaStreamingASR`` is a true streaming transducer (zipformer, int8): audio is decoded while the
user speaks, so a partial transcript is always available and finalising at end-of-utterance only
costs the right-context flush (~25 ms measured).

``OpenAIWhisperASR`` posts the buffered utterance to an OpenAI-compatible /audio/transcriptions
endpoint (e.g. Groq whisper-large-v3-turbo) at end-of-utterance. No partials.
"""
from __future__ import annotations

import abc
import io
import logging
import time
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class ASRSession(abc.ABC):
    """One utterance. ``accept`` is called from a single worker thread, in order."""

    @abc.abstractmethod
    def accept(self, pcm_f32: np.ndarray) -> str | None:
        """Feed audio; return the new partial transcript if it changed."""

    @abc.abstractmethod
    def partial(self) -> str: ...

    @abc.abstractmethod
    def finalize(self, tail_pad: int | None = None) -> str: ...


class ASRBackend(abc.ABC):
    name = "base"
    streaming = True

    @abc.abstractmethod
    def new_session(self) -> ASRSession: ...


def _norm(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    # the zipformer emits UPPER CASE; make it readable for the LLM and the transcript UI
    return text[0].upper() + text[1:].lower() if text.isupper() else text


class _SherpaSession(ASRSession):
    def __init__(self, rec, tail_pad: int):
        self.rec = rec
        self.stream = rec.create_stream()
        self.tail_pad = tail_pad
        self._last = ""
        self._final: str | None = None

    def _text(self) -> str:
        r = self.rec.get_result(self.stream)
        return r if isinstance(r, str) else getattr(r, "text", "")

    def accept(self, pcm_f32: np.ndarray) -> str | None:
        if self._final is not None:
            return None
        self.stream.accept_waveform(16000, pcm_f32)
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        t = _norm(self._text())
        if t != self._last:
            self._last = t
            return t
        return None

    def partial(self) -> str:
        return self._last

    def finalize(self, tail_pad: int | None = None) -> str:
        if self._final is None:
            pad = self.tail_pad if tail_pad is None else tail_pad
            self.stream.accept_waveform(16000, np.zeros(pad, np.float32))
            self.stream.input_finished()
            while self.rec.is_ready(self.stream):
                self.rec.decode_stream(self.stream)
            self._final = _norm(self._text())
        return self._final


class SherpaStreamingASR(ASRBackend):
    name = "sherpa-zipformer-streaming"

    def __init__(self, model_dir: Path, threads: int = 1, tail_padding_ms: int = 400,
                 spec_tail_padding_ms: int = 600):
        import sherpa_onnx

        t0 = time.perf_counter()
        pick = lambda stem: str(next(model_dir.glob(f"{stem}-*.int8.onnx"), None) or next(model_dir.glob(f"{stem}-*.onnx")))
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(model_dir / "tokens.txt"), encoder=pick("encoder"), decoder=pick("decoder"),
            joiner=pick("joiner"), num_threads=threads, sample_rate=16000, feature_dim=80,
            decoding_method="greedy_search", enable_endpoint_detection=False)
        # the chunk-16 zipformer needs ~0.66 s of right context after the last word (sherpa examples)
        self.tail_pad = int(16000 * tail_padding_ms / 1000)
        self.spec_tail_pad = int(16000 * spec_tail_padding_ms / 1000)
        # warm-up: first decode allocates buffers
        s = self.new_session()
        s.accept(np.zeros(16000, np.float32))
        s.finalize()
        log.info("streaming ASR loaded in %.1fs", time.perf_counter() - t0)

    def new_session(self) -> ASRSession:
        return _SherpaSession(self.rec, self.tail_pad)


class _BufferedSession(ASRSession):
    def __init__(self, backend: "OpenAIWhisperASR"):
        self.backend = backend
        self.chunks: list[np.ndarray] = []

    def accept(self, pcm_f32: np.ndarray) -> str | None:
        self.chunks.append(pcm_f32.copy())
        return None

    def partial(self) -> str:
        return ""

    def finalize(self, tail_pad: int | None = None) -> str:
        audio = np.concatenate(self.chunks) if self.chunks else np.zeros(1600, np.float32)
        return self.backend.transcribe(audio)


class OpenAIWhisperASR(ASRBackend):
    name = "openai-whisper"
    streaming = False

    def __init__(self, base_url: str, api_key: str, model: str):
        import httpx

        self.url = base_url.rstrip("/") + "/audio/transcriptions"
        self.model = model
        self.client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=20.0)

    def new_session(self) -> ASRSession:
        return _BufferedSession(self)

    def transcribe(self, audio: np.ndarray) -> str:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        r = self.client.post(self.url, data={"model": self.model, "response_format": "json"},
                             files={"file": ("utt.wav", buf.getvalue(), "audio/wav")})
        r.raise_for_status()
        return _norm(r.json().get("text", ""))


class UtteranceASR:
    """Primary + shadow recognition streams for one utterance (all methods run on the ASR thread).

    The primary stream produces live partials and the authoritative final transcript at the
    endpoint. The shadow stream receives identical audio; at a *speculative* pause it is finalised
    immediately (right-context flush only, ~20 ms) so the response pipeline can start on a
    final-quality transcript ~160 ms before the endpoint is confirmed. If the user resumes talking,
    a new shadow stream is rebuilt from the buffered utterance audio.
    """

    def __init__(self, backend: ASRBackend):
        self.backend = backend
        self.primary = backend.new_session()
        self.shadow: ASRSession | None = backend.new_session() if backend.streaming else None
        self.audio: list[np.ndarray] = []

    def accept(self, pcm: np.ndarray) -> str | None:
        self.audio.append(pcm)
        if self.shadow is not None:
            self.shadow.accept(pcm)
        return self.primary.accept(pcm)

    def partial(self) -> str:
        return self.primary.partial()

    def speculative_final(self) -> str:
        if self.shadow is None:
            if not self.backend.streaming:   # cloud ASR: transcribe what we have so far
                s = self.backend.new_session()
                s.accept(np.concatenate(self.audio) if self.audio else np.zeros(1, np.float32))
                return s.finalize()
            return self.primary.partial()
        text = self.shadow.finalize(getattr(self.backend, "spec_tail_pad", None))
        self.shadow = None
        return text

    def resume(self) -> None:
        """User kept talking after a pause: rebuild the shadow stream from the buffered audio."""
        if self.backend.streaming and self.shadow is None:
            self.shadow = self.backend.new_session()
            if self.audio:
                self.shadow.accept(np.concatenate(self.audio))

    def final(self) -> str:
        return self.primary.finalize()
