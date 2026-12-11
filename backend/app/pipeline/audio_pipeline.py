"""Phase 1 - audio ingestion: windowing -> VAD -> utterance state machine -> streaming ASR.

Runs entirely on the event loop except ASR decoding, which goes to a dedicated single-thread
executor (keeps decode order, never blocks VAD). Silero inference is ~0.3 ms per 32 ms window, so it
runs inline: the time from a window arriving to its VAD decision is sub-millisecond, which matters
for barge-in.
"""
from __future__ import annotations

import asyncio
import collections
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

from ..asr.base import ASRBackend, UtteranceASR as ASRSession
from ..audio.vad import WINDOW, WINDOW_MS, EnergyVAD, SileroVAD, VADEventType, VADParams, VADStateMachine
from ..config import Settings
from ..metrics import now_ms
from ..protocol import AudioFrame
from .events import EventBus, PartialTranscript, SpeechEnded, SpeechPaused, SpeechResumed, SpeechStarted

log = logging.getLogger(__name__)


class AudioPipeline:
    def __init__(self, settings: Settings, bus: EventBus, asr: ASRBackend, emit: Callable[[dict], None],
                 assistant_active: Callable[[], bool], far_end_level: Callable[[float], float] | None = None):
        self.s = settings
        self.bus = bus
        self.asr = asr
        self.emit = emit
        self.assistant_active = assistant_active
        self.far_end_level = far_end_level
        self._ratios: collections.deque[float] = collections.deque(maxlen=60)   # ~2 s of mic/far ratios
        if settings.vad_backend == "silero":
            self.vad = SileroVAD(settings.model_path("silero_vad.onnx"))
        else:
            self.vad = EnergyVAD()
        self.sm = VADStateMachine(VADParams(
            start_threshold=settings.vad_start_threshold, end_threshold=settings.vad_end_threshold,
            min_speech_ms=settings.vad_min_speech_ms, speculative_silence_ms=settings.vad_speculative_silence_ms,
            endpoint_silence_ms=settings.vad_endpoint_silence_ms,
            max_utterance_ms=settings.vad_max_utterance_s * 1000,
            bargein_threshold=settings.bargein_threshold, bargein_min_speech_ms=settings.bargein_min_speech_ms))
        self._pending = np.zeros(0, np.float32)
        self._preroll: collections.deque[np.ndarray] = collections.deque(
            maxlen=max(1, int(settings.vad_preroll_ms / WINDOW_MS)))
        self._asr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
        self._asr: ASRSession | None = None
        self._utt_start_ms = 0.0
        self._win_count = 0
        self._last_seq: int | None = None
        self.stats = {"frames": 0, "gaps": 0, "windows": 0, "vad_ms_total": 0.0, "max_vad_ms": 0.0,
                      "echo_gated": 0}
        self.q: asyncio.Queue[tuple[AudioFrame, float]] = asyncio.Queue()

    # ---- ingestion -------------------------------------------------------------------------------
    def push(self, frame: AudioFrame, t_recv: float) -> None:
        self.q.put_nowait((frame, t_recv))

    async def run(self) -> None:
        while True:
            frame, t_recv = await self.q.get()
            self._on_frame(frame, t_recv)

    def _on_frame(self, frame: AudioFrame, t_recv: float) -> None:
        st = self.stats
        st["frames"] += 1
        if self._last_seq is not None and frame.seq != self._last_seq + 1:
            st["gaps"] += max(0, frame.seq - self._last_seq - 1)
        self._last_seq = frame.seq
        pcm = frame.pcm.astype(np.float32) / 32768.0
        self._pending = np.concatenate([self._pending, pcm]) if self._pending.size else pcm
        n_windows = len(self._pending) // WINDOW
        for i in range(n_windows):
            win = self._pending[i * WINDOW:(i + 1) * WINDOW]
            # client capture time of this window's last sample (frame ts is the frame's last sample)
            behind_ms = (len(self._pending) - (i + 1) * WINDOW) / 16.0
            cts = frame.client_ts_ms - behind_ms
            self._on_window(win, t_recv, cts)
        self._pending = self._pending[n_windows * WINDOW:].copy()

    def _on_window(self, win: np.ndarray, t_recv: float, cts: float) -> None:
        t0 = now_ms()
        prob = self.vad(win)
        dt = now_ms() - t0
        st = self.stats
        st["windows"] += 1
        st["vad_ms_total"] += dt
        st["max_vad_ms"] = max(st["max_vad_ms"], dt)
        barge = self.s.bargein_enabled and self.assistant_active()
        self.sm.set_barge_in_mode(barge)
        if barge and not self.sm.in_speech and self.s.bargein_echo_gate and self.far_end_level is not None:
            prob = self._echo_gate(win, prob, t_recv)
        elif not barge:
            self._ratios.clear()
        was_speech = self.sm.in_speech
        events = self.sm.process(prob, t_recv, cts)
        if self._asr is not None and was_speech:
            self._feed_asr(win)
        for ev in events:
            if ev.type == VADEventType.SPEECH_START:
                if ev.barge_in:
                    log.debug("barge-in start: gate(ratio, coupling, far, mic)=%s", getattr(self, "_last_gate", None))
                self._start_utterance(ev, win)
            elif ev.type == VADEventType.SPEECH_PAUSE:
                asyncio.ensure_future(self._paused(ev, self._asr))
            elif ev.type == VADEventType.SPEECH_RESUME:
                sess = self._asr
                if sess is not None:
                    asyncio.get_running_loop().run_in_executor(self._asr_pool, sess.resume)
                self.bus.publish(SpeechResumed(ev.t_ms))
            elif ev.type == VADEventType.SPEECH_END:
                sess, self._asr = self._asr, None   # detach synchronously: next utterance gets a new session
                asyncio.ensure_future(self._ended(ev, sess, self._utt_start_ms))
        if not self.sm.in_speech:
            self._preroll.append(win)
        self._win_count += 1
        if self._win_count % 3 == 0:
            self.emit({"type": "vad", "p": round(prob, 3), "speech": self.sm.in_speech,
                       "barge_mode": self.sm.barge_in_mode})

    def _echo_gate(self, win: np.ndarray, prob: float, t: float) -> float:
        """Adaptive double-talk detector (Geigel-style, with an online echo-coupling estimate).

        While the assistant talks, a high percentile of mic/far-end level ratios estimates the residual echo
        coupling after the browser's AEC. A window only counts as user speech if the mic level is
        ``bargein_echo_margin`` times above the echo expected from the far-end signal.
        """
        far = self.far_end_level(t)
        if far < 1e-3:
            self._last_gate = ("no-far-end",)
            return prob
        mic = float(np.sqrt(np.mean(win * win)))
        ratio = mic / far
        # 95th percentile: the far-end reference is a windowed max (delay uncertainty) while the mic
        # level is instantaneous, so echo-only ratios cluster below the true peak coupling
        coupling = float(np.percentile(self._ratios, 95)) if len(self._ratios) >= 8 else 0.15
        # floor: windows where the echo has not arrived yet (or playback paused) give ratio ~0 and would
        # otherwise pull the estimate to zero, disabling the gate
        coupling = max(coupling, self.s.bargein_min_coupling)
        self._ratios.append(ratio)
        self._last_gate = (round(ratio, 3), round(coupling, 3), round(far, 4), round(mic, 4))
        if ratio < coupling * self.s.bargein_echo_margin:
            if prob >= self.s.bargein_threshold:
                self.stats["echo_gated"] += 1
            return 0.0
        return prob

    # ---- utterance lifecycle ------------------------------------------------------------------------
    def _start_utterance(self, ev, win: np.ndarray) -> None:
        self._asr = ASRSession(self.asr)
        self._utt_start_ms = ev.t_speech_ms
        pre = list(self._preroll) + [win]
        self._preroll.clear()
        self._feed_asr(np.concatenate(pre))
        self.bus.publish(SpeechStarted(ev.t_ms, ev.t_speech_ms, ev.client_ts_ms, ev.barge_in))

    def _feed_asr(self, pcm: np.ndarray) -> None:
        sess = self._asr
        loop = asyncio.get_running_loop()

        def job():
            return sess.accept(pcm)

        fut = loop.run_in_executor(self._asr_pool, job)
        fut.add_done_callback(lambda f: self._on_partial(sess, f))

    def _on_partial(self, sess: ASRSession, fut) -> None:
        if fut.cancelled() or fut.exception() is not None or sess is not self._asr:
            return
        text = fut.result()
        if text:
            self.bus.publish(PartialTranscript(text, now_ms()))

    async def _flush_asr(self, sess: ASRSession | None, fn) -> str:
        """Run ``fn(sess)`` after every queued decode job (single-thread executor keeps order)."""
        if sess is None:
            return ""
        return await asyncio.get_running_loop().run_in_executor(self._asr_pool, lambda: fn(sess))

    async def _paused(self, ev, sess: ASRSession | None) -> None:
        partial = await self._flush_asr(sess, lambda s: s.speculative_final())
        self.bus.publish(SpeechPaused(ev.t_ms, ev.t_speech_ms, ev.client_ts_ms, partial, now_ms()))

    async def _ended(self, ev, sess: ASRSession | None, utt_start_ms: float) -> None:
        text = await self._flush_asr(sess, lambda s: s.final())
        self.bus.publish(SpeechEnded(ev.t_ms, ev.t_speech_ms, ev.client_ts_ms, text, now_ms(),
                                     ev.t_speech_ms - utt_start_ms))

    def close(self) -> None:
        self._asr_pool.shutdown(wait=False, cancel_futures=True)
