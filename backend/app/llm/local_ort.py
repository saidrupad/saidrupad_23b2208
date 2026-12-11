"""Local LLM on CPU: Qwen2.5-0.5B-Instruct, int4 ONNX, run with onnxruntime-genai
in a dedicated worker *process*.

Why a separate process: onnxruntime-genai holds the Python GIL inside ``append_tokens`` (measured:
a 160-token prefill froze the main thread for ~790 ms). In-process, that stalls the asyncio loop,
i.e. audio ingestion, VAD and barge-in. In a worker process the LLM can never block the realtime path.

Latency features
  * KV-prefix reuse: one long-lived generator holds the conversation in its KV cache. A new prompt
    is compared token-by-token with the cached sequence; the generator rewinds to the common
    prefix and only pre-fills the difference.
  * Speculative incremental prefill: while the user is still talking, the camera note and the
    stable part of the transcript are appended to the KV cache, in 32-token chunks that yield
    immediately when a real generation request arrives (preemption flag).
  * Token-level cancellation through a shared counter (checked every decode step, ~20-30 ms).
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import multiprocessing as mp
import threading
import time
from pathlib import Path
from typing import AsyncIterator

from .base import GenStats, LLMProvider, Prompt

log = logging.getLogger(__name__)
_SENTINEL = "⁣USERTEXT⁣"
PREFILL_CHUNK = 32


# =========================================================================================
# worker process side
# =========================================================================================
class OrtGenaiEngine:
    def __init__(self, model_dir: Path | str, threads: int = 4, ctx: int = 4096):
        import numpy as np
        import onnxruntime_genai as og
        from transformers import AutoTokenizer

        self.np = np
        self.og = og
        cfg = og.Config(str(model_dir))
        cfg.overlay(json.dumps({"model": {"decoder": {"session_options": {
            "intra_op_num_threads": threads, "inter_op_num_threads": 1}}}}))
        self.model = og.Model(cfg)
        self.hf_tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.ctx = ctx
        self.eos = {self.hf_tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
        self._new_generator()

    def _new_generator(self) -> None:
        params = self.og.GeneratorParams(self.model)
        # greedy decoding: deterministic answers make benchmark runs reproducible
        params.set_search_options(max_length=self.ctx, do_sample=False)
        self.gen = self.og.Generator(self.model, params)
        self.ids: list[int] = []

    def render(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        return self.hf_tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=False)

    def encode(self, text: str) -> list[int]:
        return list(self.hf_tok(text, add_special_tokens=False)["input_ids"])

    def sync(self, ids: list[int], preempted=None) -> int:
        """Make the KV cache hold ``ids`` (or a prefix of it if preempted). Returns tokens reused."""
        try:
            return self._sync(ids, preempted)
        except RuntimeError:
            # cache bookkeeping out of step with the generator: rebuild from scratch (costs one full prefill)
            self._new_generator()
            return self._sync(ids, preempted)

    def _sync(self, ids: list[int], preempted=None) -> int:
        # the generator's own length is authoritative (e.g. an EOS token may not be part of it)
        self.ids = self.ids[: self.gen.token_count()]
        common = 0
        for a, b in zip(self.ids, ids):
            if a != b:
                break
            common += 1
        common = min(common, len(ids) - 1)  # always run >= 1 token so fresh logits exist
        if len(ids) >= self.ctx - 8:
            raise ValueError("prompt exceeds context window")
        if common <= 0:
            self._new_generator()
            common = 0
        elif common < len(self.ids):
            self.gen.rewind_to(common)
        self.ids = ids[:common]
        pos = common
        while pos < len(ids):
            if preempted is not None and preempted():
                break
            step = ids[pos:pos + PREFILL_CHUNK] if preempted is not None else ids[pos:]
            self.gen.append_tokens(self.np.asarray(step, dtype=self.np.int32))
            pos += len(step)
            self.ids = ids[:pos]
        return common

    def prefix_text(self, system: str, history: list[dict], user_prefix: str, partial: str) -> str:
        msgs = [{"role": "system", "content": system}, *history, {"role": "user", "content": user_prefix + _SENTINEL}]
        rendered = self.render(msgs)
        return rendered[: rendered.index(_SENTINEL)] + partial

    def generate(self, messages: list[dict], max_tokens: int, cancelled, stats: dict):
        ids = self.encode(self.render(messages))
        t0 = time.perf_counter()
        stats["reused_tokens"] = self.sync(ids)
        stats["prompt_tokens"] = len(ids)
        stats["prefill_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out: list[int] = []
        emitted = ""
        for _ in range(max_tokens):
            if cancelled() or self.gen.is_done():
                break
            self.gen.generate_next_token()
            tok = int(self.gen.get_next_tokens()[0])
            self.ids.append(tok)
            if tok in self.eos:
                break
            out.append(tok)
            txt = self.hf_tok.decode(out, skip_special_tokens=True)
            if not txt.endswith("�") and len(txt) > len(emitted):
                delta, emitted = txt[len(emitted):], txt
                yield delta
        stats["completion_tokens"] = len(out)


def worker_main(conn, model_dir: str, threads: int, ctx: int, cancel_upto, preempt) -> None:
    """Entry point of the LLM process. Protocol: tuples over a duplex Pipe."""
    t0 = time.perf_counter()
    try:
        eng = OrtGenaiEngine(model_dir, threads, ctx)
    except Exception as e:  # report and exit
        conn.send(("error", None, f"{type(e).__name__}: {e}"))
        return
    conn.send(("ready", None, round(time.perf_counter() - t0, 2)))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        kind = msg[0]
        if kind == "stop":
            return
        try:
            _handle(conn, eng, msg, cancel_upto, preempt)
        except Exception as e:  # never let one bad request kill the worker
            eng._new_generator()
            conn.send(("error", msg[1] if len(msg) > 1 else None, f"{type(e).__name__}: {e}"))


def _handle(conn, eng: OrtGenaiEngine, msg: tuple, cancel_upto, preempt) -> None:
    kind = msg[0]
    if True:
        if kind == "prefill":
            _, rid, system, history, user_prefix, partial = msg
            t = time.perf_counter()
            ids = eng.encode(eng.prefix_text(system, history, user_prefix, partial))
            ids = ids[:-1] if len(ids) > 1 and partial else ids  # last token may be a growing word
            reused = eng.sync(ids, preempted=lambda: preempt.value > 0)
            conn.send(("prefilled", rid, {"tokens": len(ids), "reused": reused, "cached": len(eng.ids),
                                          "ms": round((time.perf_counter() - t) * 1000, 1)}))
        elif kind == "generate":
            _, rid, messages, max_tokens = msg
            preempt.value = 0
            stats: dict = {}
            for delta in eng.generate(messages, max_tokens, lambda: cancel_upto.value >= rid, stats):
                conn.send(("delta", rid, delta))
            stats["cancelled"] = cancel_upto.value >= rid
            conn.send(("done", rid, stats))


# =========================================================================================
# main process side
# =========================================================================================
class LocalOrtLLM(LLMProvider):
    name = "local-qwen2.5-0.5b-int4"
    supports_vision = False

    def __init__(self, model_dir: Path | str, threads: int, ctx: int, max_tokens: int):
        self._args = (str(model_dir), threads, ctx)
        self._send_lock = threading.Lock()
        self._start_worker()
        self.max_tokens = max_tokens
        self._ids = itertools.count(1)
        self._routes: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue | asyncio.Future]] = {}
        self.busy = 0                       # generations in flight
        self.cancel_times: dict[int, float] = {}
        self.stop_latency_ms: dict[int, float] = {}
        self.last_prefill: dict = {}
        self.restarts = 0

    def _start_worker(self) -> None:
        ctxmp = mp.get_context("spawn")
        self._conn, child = ctxmp.Pipe()
        self._cancel_upto = ctxmp.Value("q", 0, lock=False)
        self._preempt = ctxmp.Value("i", 0, lock=False)
        self.proc = ctxmp.Process(target=worker_main, name="llm-worker", daemon=True,
                                  args=(child, *self._args, self._cancel_upto, self._preempt))
        self.proc.start()
        kind, _, info = self._conn.recv()
        if kind != "ready":
            raise RuntimeError(f"LLM worker failed: {info}")
        log.info("LLM worker process %s ready in %ss", self.proc.pid, info)
        threading.Thread(target=self._reader, args=(self._conn,), name="llm-reader", daemon=True).start()

    def _send(self, msg: tuple) -> None:
        with self._send_lock:
            try:
                self._conn.send(msg)
            except (BrokenPipeError, EOFError, OSError):
                # the worker died: start a fresh one (KV cache is lost, next turn re-prefills)
                log.error("LLM worker died - restarting")
                self.restarts += 1
                self._start_worker()
                self._conn.send(msg)

    def _reader(self, conn) -> None:
        while True:
            try:
                kind, rid, payload = conn.recv()
            except (EOFError, OSError):
                # worker gone: fail every pending request instead of leaving it hanging
                for rid, (loop, target) in list(self._routes.items()):
                    if isinstance(target, asyncio.Future):
                        loop.call_soon_threadsafe(lambda t=target: t.done() or t.set_result({"error": "worker exited"}))
                    else:
                        loop.call_soon_threadsafe(target.put_nowait, ("error", "LLM worker exited"))
                return
            if kind == "error" and isinstance(payload, str):
                log.error("LLM worker error (req %s): %s", rid, payload)
            if kind == "done" and rid in self.cancel_times:
                self.stop_latency_ms[rid] = round(time.perf_counter() * 1000 - self.cancel_times.pop(rid), 1)
            route = self._routes.get(rid)
            if route is None:
                continue
            loop, target = route
            if isinstance(target, asyncio.Future):
                res = payload if isinstance(payload, dict) else {"error": payload}
                loop.call_soon_threadsafe(lambda t=target, p=res: t.done() or t.set_result(p))
                self._routes.pop(rid, None)
            else:
                loop.call_soon_threadsafe(target.put_nowait, (kind, payload))

    async def warmup(self, system: str) -> None:
        p = Prompt(system, [], "Say hi.")
        async for _ in self.stream(p, threading.Event(), GenStats()):
            pass
        await self.speculative_prefill(Prompt(system, [], ""), "")

    async def speculative_prefill(self, prompt: Prompt, partial_text: str) -> None:
        if self.busy:
            return
        rid = next(self._ids)
        fut = asyncio.get_running_loop().create_future()
        self._routes[rid] = (asyncio.get_running_loop(), fut)
        self._send(("prefill", rid, prompt.system, prompt.history, prompt.user_prefix(), partial_text))
        try:
            self.last_prefill = await asyncio.wait_for(fut, 5.0)
        except asyncio.TimeoutError:
            self._routes.pop(rid, None)

    async def stream(self, prompt: Prompt, cancel: threading.Event, stats: GenStats) -> AsyncIterator[str]:
        rid = next(self._ids)
        q: asyncio.Queue = asyncio.Queue()
        self._routes[rid] = (asyncio.get_running_loop(), q)
        self.busy += 1
        stats.extra["req_id"] = rid
        self._preempt.value = 1          # a speculative prefill in progress yields at its next chunk
        self._send(("generate", rid, prompt.text_messages(), self.max_tokens))
        finished = False
        try:
            while True:
                kind, payload = await q.get()
                if kind == "delta":
                    stats.completion_tokens += 1
                    yield payload
                elif kind == "done":
                    stats.prompt_tokens = payload.get("prompt_tokens", 0)
                    stats.reused_tokens = payload.get("reused_tokens", 0)
                    stats.prefill_ms = payload.get("prefill_ms", 0.0)
                    stats.completion_tokens = payload.get("completion_tokens", stats.completion_tokens)
                    finished = True
                    return
                elif kind == "error":
                    finished = True
                    raise RuntimeError(payload)
        finally:
            self.busy -= 1
            if not finished:  # consumer stopped early (barge-in / speculation miss): stop decoding
                self.cancel_times[rid] = time.perf_counter() * 1000
                self._cancel_upto.value = max(self._cancel_upto.value, rid)
            self._routes.pop(rid, None)

    async def wait_stopped(self, rid: int, timeout: float = 0.3) -> float | None:
        """Milliseconds from cancellation to the worker acknowledging that decoding stopped."""
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            if rid in self.stop_latency_ms:
                return self.stop_latency_ms[rid]
            await asyncio.sleep(0.002)
        return None

    async def aclose(self) -> None:
        try:
            self._send(("stop",))
        except (BrokenPipeError, OSError):
            pass
        self.proc.join(timeout=2)
        if self.proc.is_alive():
            self.proc.terminate()
