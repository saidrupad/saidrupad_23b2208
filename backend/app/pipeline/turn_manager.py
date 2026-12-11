"""Phases 3 + 4 - pipelined response generation and barge-in.

Turn lifecycle
  SpeechStarted   -> refresh caption, speculative KV prefill of [system+history+camera note]
  Partial         -> speculative KV prefill of the growing transcript (local LLM)
  SpeechPaused    -> launch a *speculative* ResponseTask on the partial transcript: LLM + TTS run,
                     but audio/text are held behind a gate
  SpeechResumed   -> user kept talking: cancel the speculative task silently
  SpeechEnded     -> final transcript == speculative transcript ? open the gate : restart
  SpeechStarted(barge_in) while the assistant is speaking -> interrupt()

Inside a ResponseTask the LLM token stream feeds a clause chunker; each clause is synthesised
while the LLM keeps generating (producer/consumer), and PCM is streamed in 100 ms frames.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from ..config import Settings
from ..llm.base import GenStats, LLMProvider, Prompt
from ..metrics import MetricsLog, TurnMetrics, now_ms, summarize
from ..protocol import encode_tts
from ..tts.chunker import SpeechChunker
from .events import PartialTranscript, SpeechEnded, SpeechPaused, SpeechResumed, SpeechStarted
from .outbox import Outbox

log = logging.getLogger(__name__)
FRAME_MS = 100


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


class ResponseTask:
    def __init__(self, mgr: "TurnManager", turn_id: int, user_text: str, speculative: bool, m: TurnMetrics):
        self.mgr = mgr
        self.turn_id = turn_id
        self.user_text = user_text
        self.speculative = speculative
        self.m = m
        self.gate = asyncio.Event()
        self.cancel_evt = threading.Event()
        self.generating = True
        self.text = ""
        self.spoken: list[str] = []
        self.audio_ms = 0.0
        self.prompt: Prompt | None = None
        self.stats = GenStats()
        self._ui_buffer: list[dict] = []
        if not speculative:
            self.gate.set()
        self.task = asyncio.create_task(self._run(), name=f"turn-{turn_id}")

    @property
    def released(self) -> bool:
        return self.gate.is_set()

    def release(self) -> None:
        self.gate.set()
        for msg in self._ui_buffer:
            self.mgr.out.event(msg)
        self._ui_buffer.clear()

    def cancel(self) -> None:
        self.cancel_evt.set()
        self.task.cancel()

    def _ui(self, msg: dict) -> None:
        if self.gate.is_set():
            self.mgr.out.event(msg)
        else:
            self._ui_buffer.append(msg)

    def _on_sent(self, t: float) -> None:
        if self.m.t_first_audio_sent is None:
            self.m.t_first_audio_sent = t
            self.mgr.last_audio_turn = self.turn_id
        self.m.t_last_audio_sent = t

    async def _run(self) -> None:
        mgr, m = self.mgr, self.m
        loop = asyncio.get_running_loop()
        self.prompt = prompt = mgr.build_prompt(self.user_text)
        m.visual_context = prompt.camera_note
        m.llm_provider = mgr.llm.name
        chunks: asyncio.Queue[str | None] = asyncio.Queue()
        s = mgr.s

        async def produce() -> None:
            chunker = SpeechChunker(s.tts_first_chunk_min_words, s.tts_first_chunk_max_words, s.tts_chunk_max_words)
            m.t_llm_request = now_ms()
            try:
                async for delta in mgr.llm.stream(prompt, self.cancel_evt, self.stats):
                    if m.t_llm_first_token is None:
                        m.t_llm_first_token = now_ms()
                    self.text += delta
                    self._ui({"type": "assistant_delta", "turn_id": self.turn_id, "delta": delta})
                    for ch in chunker.push(delta):
                        if m.t_first_chunk_text is None:
                            m.t_first_chunk_text = now_ms()
                        chunks.put_nowait(ch)
                tail = chunker.flush()
                if tail:
                    if m.t_first_chunk_text is None:
                        m.t_first_chunk_text = now_ms()
                    chunks.put_nowait(tail)
            finally:
                self.generating = False
                chunks.put_nowait(None)

        async def render() -> None:
            seq = 0
            sr = mgr.tts.sample_rate
            frame = int(sr * FRAME_MS / 1000)
            while True:
                ch = await chunks.get()
                if ch is None:
                    break
                pcm = await loop.run_in_executor(mgr.tts_pool, mgr.tts.synthesize, ch, self.cancel_evt)
                if pcm.size == 0:
                    continue
                if m.t_tts_first_audio is None:
                    m.t_tts_first_audio = now_ms()
                await self.gate.wait()          # speculative turns hold audio until the endpoint
                for i in range(0, len(pcm), frame):
                    piece = pcm[i:i + frame]
                    mgr.out.audio(encode_tts(self.turn_id, seq, sr, now_ms(), piece), self.turn_id, self._on_sent)
                    mgr.note_far_end(piece, sr)
                    seq += 1
                dur = len(pcm) / sr * 1000
                self.audio_ms += dur
                mgr.extend_playback(dur)
                self.spoken.append(ch)

        await asyncio.gather(produce(), render())


class TurnManager:
    def __init__(self, settings: Settings, llm: LLMProvider, tts, tts_pool: ThreadPoolExecutor, out: Outbox,
                 metrics_log: MetricsLog, scene_note: Callable[[], str], latest_jpeg: Callable[[], bytes | None],
                 on_speech_start: Callable[[], None]):
        self.s = settings
        self.llm = llm
        self.tts = tts
        self.tts_pool = tts_pool
        self.out = out
        self.mlog = metrics_log
        self.scene_note = scene_note
        self.latest_jpeg = latest_jpeg
        self.on_speech_start = on_speech_start
        self.history: list[dict] = []
        self.active: ResponseTask | None = None
        self.turn_seq = 0
        self.user_speaking = False
        self.playback_until = 0.0
        self.client_playing = False
        self.bargeins: list[dict] = []
        self.last_audio_turn: int | None = None
        # far-end reference: (estimated playback start, end, rms) of every TTS frame sent
        self._far: collections.deque = collections.deque(maxlen=600)
        self._play_cursor = 0.0
        self.spec = {"launched": 0, "hit": 0, "miss": 0, "cancelled_resume": 0}
        self._prefill_text: str | None = None
        self._prefill_task: asyncio.Task | None = None
        self._last_prefill = 0.0

    # ---- state queried by the ingestion pipelines -------------------------------------------------
    def assistant_active(self) -> bool:
        a = self.active
        if a is not None and a.released and not a.task.done():
            return True
        # +500 ms tail: client playback lags the server estimate and the room/echo tail decays
        return self.client_playing or now_ms() < self.playback_until + 500

    def llm_busy(self) -> bool:
        a = self.active
        return a is not None and a.generating and not a.task.done()

    def note_far_end(self, pcm, sr: int) -> None:
        """Record the level of audio about to be played (reference for the double-talk detector)."""
        x = pcm.astype("float32") / 32768.0
        rms = float((x * x).mean() ** 0.5) if x.size else 0.0
        start = max(self._play_cursor, now_ms())
        end = start + len(pcm) / sr * 1000
        self._far.append((start, end, rms))
        self._play_cursor = end

    def far_end_level(self, t: float, before_ms: float = 900, after_ms: float = 150) -> float:
        """Max far-end RMS that could be audible at time t (wide window: playback delay is uncertain)."""
        lo, hi = t - before_ms, t + after_ms
        return max((r for s, e, r in self._far if e >= lo and s <= hi), default=0.0)

    def extend_playback(self, dur_ms: float) -> None:
        self.playback_until = max(self.playback_until, now_ms()) + dur_ms

    # ---- prompt -------------------------------------------------------------------------------------
    def build_prompt(self, user_text: str) -> Prompt:
        jpeg = self.latest_jpeg() if self.llm.supports_vision else None
        return Prompt(self.s.system_prompt, list(self.history), user_text, self.scene_note(), jpeg)

    def _schedule_prefill(self, partial: str) -> None:
        """Coalescing background prefill (local LLM only; cloud providers ignore it)."""
        self._prefill_text = partial
        if self._prefill_task is None or self._prefill_task.done():
            self._prefill_task = asyncio.create_task(self._prefill_loop())

    async def _prefill_loop(self) -> None:
        while self._prefill_text is not None:
            # throttle: prefill competes with ASR for the CPU while the user is talking
            wait = self.s.prefill_min_interval_ms - (now_ms() - self._last_prefill)
            if wait > 0:
                await asyncio.sleep(wait / 1000)
            text, self._prefill_text = self._prefill_text, None
            if text is None or self.llm_busy():
                return
            self._last_prefill = now_ms()
            try:
                await self.llm.speculative_prefill(self.build_prompt(""), text)
            except Exception:
                log.exception("speculative prefill failed")
                return

    # ---- event handlers ------------------------------------------------------------------------------
    async def on_event(self, ev) -> None:
        if isinstance(ev, SpeechStarted):
            await self._speech_started(ev)
        elif isinstance(ev, PartialTranscript):
            self.out.event({"type": "transcript_partial", "text": ev.text})
            if self.user_speaking:
                self._schedule_prefill(ev.text)
        elif isinstance(ev, SpeechPaused):
            self._speech_paused(ev)
        elif isinstance(ev, SpeechResumed):
            a = self.active
            if a is not None and not a.released:
                a.cancel()
                self.active = None
                self.spec["cancelled_resume"] += 1
        elif isinstance(ev, SpeechEnded):
            self._speech_ended(ev)

    async def _speech_started(self, ev: SpeechStarted) -> None:
        self.user_speaking = True
        a = self.active
        if ev.barge_in:
            await self.interrupt(ev)
        elif a is not None and not a.released:
            a.cancel()
            self.active = None
        self.out.event({"type": "speech_start", "barge_in": ev.barge_in, "onset_client_ms": ev.onset_client_ms})
        self.on_speech_start()
        self._schedule_prefill("")

    def _speech_paused(self, ev: SpeechPaused) -> None:
        if not ev.partial.strip() or (self.active is not None and not self.active.task.done()):
            return
        self.turn_seq += 1
        m = TurnMetrics(self.turn_seq, t_speech_end=ev.last_voiced_ms, t_speculative=ev.t_ms,
                        t_asr_final=ev.t_ready_ms)
        self.active = ResponseTask(self, self.turn_seq, ev.partial, True, m)
        self.spec["launched"] += 1

    def _speech_ended(self, ev: SpeechEnded) -> None:
        self.user_speaking = False
        text = ev.text.strip()
        self.out.event({"type": "speech_end", "text": text, "last_voiced_client_ms": ev.last_voiced_client_ms,
                        "asr_finalize_ms": round(ev.asr_final_ms - ev.t_ms, 1)})
        a = self.active
        spec = a if a is not None and not a.released and not a.task.done() else None
        if not text:
            if spec:
                spec.cancel()
                self.active = None
            return
        self.out.event({"type": "transcript_final", "text": text})
        if spec is not None and _norm(spec.user_text) == _norm(text):
            spec.m.t_speech_end = ev.last_voiced_ms
            spec.m.t_endpoint = ev.t_ms
            spec.m.extra["endpoint_asr_final_ms"] = round(ev.asr_final_ms - ev.t_ms, 1)
            spec.m.speculative_hit = True
            self.spec["hit"] += 1
            self._begin_turn_ui(spec)
            spec.release()
            spec.task.add_done_callback(lambda _t, r=spec: self._finish(r))
            return
        if spec is not None:
            log.info("speculation miss: speculative=%r final=%r", spec.user_text, text)
            spec.cancel()
            self.spec["miss"] += 1
        self.turn_seq += 1
        m = TurnMetrics(self.turn_seq, t_speech_end=ev.last_voiced_ms, t_endpoint=ev.t_ms,
                        t_asr_final=ev.asr_final_ms, speculative_hit=False if spec else None)
        r = ResponseTask(self, self.turn_seq, text, False, m)
        self.active = r
        self._begin_turn_ui(r)
        r.task.add_done_callback(lambda _t, rr=r: self._finish(rr))

    def submit_text(self, text: str) -> None:
        """Typed input path (bypasses VAD/ASR) - useful for debugging and accessibility."""
        if self.active is not None and not self.active.task.done():
            self.active.cancel()
        self.turn_seq += 1
        t = now_ms()
        m = TurnMetrics(self.turn_seq, t_speech_end=t, t_endpoint=t, t_asr_final=t)
        r = ResponseTask(self, self.turn_seq, text, False, m)
        self.active = r
        self.out.event({"type": "transcript_final", "text": text})
        self._begin_turn_ui(r)
        r.task.add_done_callback(lambda _t, rr=r: self._finish(rr))

    def _begin_turn_ui(self, r: ResponseTask) -> None:
        self.out.event({"type": "assistant_start", "turn_id": r.turn_id, "user_text": r.user_text,
                        "speculative": r.speculative})

    def _finish(self, r: ResponseTask) -> None:
        m = r.m
        m.t_done = now_ms()
        m.user_text = r.user_text
        m.assistant_text = r.text
        m.tokens = r.stats.completion_tokens
        m.audio_ms = round(r.audio_ms, 1)
        m.extra.update(prompt_tokens=r.stats.prompt_tokens, reused_tokens=r.stats.reused_tokens,
                       prefill_ms=r.stats.prefill_ms)
        cancelled = r.task.cancelled()
        if cancelled:
            m.interrupted = True
        if r.task.done() and not cancelled and r.task.exception() is not None:
            log.error("turn %d failed: %r", r.turn_id, r.task.exception())
            self.out.event({"type": "error", "message": f"response failed: {r.task.exception()}"})
        if r.prompt is not None and (r.spoken or r.text):
            said = " ".join(r.spoken) if cancelled else r.text.strip()
            if said:
                self.history += [{"role": "user", "content": r.prompt.user_content()},
                                 {"role": "assistant", "content": said + (" ..." if cancelled else "")}]
                if len(self.history) > 2 * self.s.history_max_turns:
                    # keep the newest half in one step: the cached KV prefix is invalidated only once
                    # per trim instead of on every turn (a sliding window would change the prefix each time)
                    keep = max(1, self.s.history_max_turns // 2)
                    self.history = self.history[-2 * keep:]
        row = self.mlog.record(m)
        self.out.event({"type": "assistant_end", "turn_id": r.turn_id, "text": r.text, "interrupted": m.interrupted,
                        "metrics": {k: row.get(k) for k in (
                            "ttfab_from_speech_end_ms", "ttfab_from_endpoint_ms", "endpoint_delay_ms",
                            "asr_finalize_ms", "llm_ttft_ms", "first_clause_ms", "tts_first_chunk_ms", "pipeline_ms")},
                        "speculative_hit": m.speculative_hit, "prompt_tokens": r.stats.prompt_tokens,
                        "reused_tokens": r.stats.reused_tokens, "visual_context": m.visual_context,
                        "stats": self.mlog.stats(), "spec": self.spec})
        if self.active is r:
            self.active = None
        if not cancelled and not self.user_speaking:
            self._schedule_prefill("")   # pre-load the new history while idle

    # ---- Phase 4: barge-in ---------------------------------------------------------------------
    async def interrupt(self, ev: SpeechStarted) -> None:
        r = self.active
        t_detect = ev.t_ms
        t_handler = now_ms()
        sent_at: list[float] = []
        if r is not None and not r.released:
            r = None  # a held speculative task is not audible - nothing to interrupt there
        info: dict = {"type": "interrupt", "turn_id": r.turn_id if r else self.last_audio_turn, "reason": "barge_in",
                      "onset_client_ms": ev.onset_client_ms}
        # 1) tell the client first (highest priority) - it flushes its playback buffer immediately
        self.out.control(info, on_sent=sent_at.append)
        purged = 0
        if r is not None:
            r.cancel()
            purged = self.out.purge_turn(r.turn_id)
        t_cancel_issued = now_ms()
        if r is not None:
            try:
                await asyncio.wait_for(asyncio.shield(r.task), timeout=0.3)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        t_cancelled = now_ms()
        self._far.clear()
        self._play_cursor = 0.0
        gen_stop_ms = None
        rid = r.stats.extra.get("req_id") if r is not None else None
        if rid is not None and hasattr(self.llm, "wait_stopped"):
            gen_stop_ms = await self.llm.wait_stopped(rid, 0.3)   # worker confirmed decoding stopped
        self.playback_until = 0.0
        self.client_playing = False
        rec = {"turn_id": info["turn_id"], "detect_ms": round(t_detect - ev.onset_ms, 1),
               "handler_delay_ms": round(t_handler - t_detect, 2),
               "t_server_onset_recv": round(ev.onset_ms + 32.0, 2), "t_server_written": sent_at[0] if sent_at else None,
               "interrupt_written_ms": round(sent_at[0] - t_detect, 2) if sent_at else None,
               "cancel_issue_ms": round(t_cancel_issued - t_detect, 2),
               "task_cancelled_ms": round(t_cancelled - t_detect, 2), "frames_purged": purged,
               "llm_stop_ack_ms": gen_stop_ms,
               "onset_to_cancel_ms": round(t_cancelled - ev.onset_ms, 1)}
        self.bargeins.append(rec)
        self.out.event({"type": "barge_in", **rec,
                        "stats": {"onset_to_cancel_ms": summarize(b["onset_to_cancel_ms"] for b in self.bargeins)}})

    def on_playback(self, state: str) -> None:
        if state == "playing":
            self.client_playing = True
        elif state == "idle":
            self.client_playing = False
            t = now_ms()
            self.playback_until = min(self.playback_until, t)
            # the player is empty: nothing scheduled after now will be audible (re-anchors the echo reference)
            self._play_cursor = min(self._play_cursor, t)
            while self._far and self._far[-1][0] > t:
                self._far.pop()

    def reset(self) -> None:
        if self.active is not None:
            self.active.cancel()
        self.active = None
        self.history.clear()

    async def close(self) -> None:
        if self.active is not None:
            self.active.cancel()
        if self._prefill_task is not None:
            self._prefill_task.cancel()

