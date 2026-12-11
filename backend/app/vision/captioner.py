"""Local image captioner: SmolVLM-256M-Instruct exported to ONNX (int8), run with onnxruntime.

Pipeline: Idefics3 processor (resize/normalise, prompt with 64 image tokens) -> vision encoder ->
embed tokens -> splice image features into the image-token positions -> greedy decode with KV cache.
A single 512x512 tile (no image splitting) keeps the visual prompt at 64 tokens.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

PROMPT = "Describe this image in one short sentence. Mention the main objects, people, colors and any visible text."


class SmolVLMCaptioner:
    def __init__(self, model_dir: Path | str, threads: int = 4, max_tokens: int = 48, variant: str = "int8",
                 vision_variant: str = "int8"):
        import onnxruntime as ort
        from transformers import AutoProcessor

        model_dir = Path(model_dir)
        t0 = time.perf_counter()
        self.proc = AutoProcessor.from_pretrained(str(model_dir))
        self.proc.image_processor.do_image_splitting = False
        self.proc.image_processor.size = {"longest_edge": 512}
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")  # background job: never spin

        def sess(name: str, var: str):
            fname = f"{name}.onnx" if var == "fp32" else f"{name}_{var}.onnx"
            return ort.InferenceSession(str(model_dir / "onnx" / fname), opts, providers=["CPUExecutionProvider"])

        # int8 for all parts: measured 1.1 s vision encode vs 1.9-2.4 s for fp32 on an i5-1235U
        self.vision = sess("vision_encoder", vision_variant)
        self.embed = sess("embed_tokens", variant)
        self.decoder = sess("decoder_model_merged", variant)
        cfg = self.proc.tokenizer
        self.image_token_id = cfg.convert_tokens_to_ids("<image>")
        self.eos_ids = {cfg.convert_tokens_to_ids("<end_of_utterance>"), cfg.eos_token_id}
        self.kv_names = [i.name for i in self.decoder.get_inputs() if i.name.startswith("past_key_values")]
        kv0 = next(i for i in self.decoder.get_inputs() if i.name.startswith("past_key_values"))
        self.kv_heads, self.head_dim = kv0.shape[1], kv0.shape[3]
        self.max_tokens = max_tokens
        self._lock = threading.Lock()
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        log.info("SmolVLM captioner (decoder %s, vision %s) loaded in %.1fs", variant, vision_variant, time.perf_counter() - t0)

    def caption(self, rgb: np.ndarray) -> tuple[str, dict]:
        """rgb: HxWx3 uint8. Returns (caption, timing dict). Blocking - call from a worker thread."""
        from PIL import Image

        with self._lock:
            t0 = time.perf_counter()
            inp = self.proc(text=self.prompt, images=[Image.fromarray(rgb)], return_tensors="np")
            ids = inp["input_ids"].astype(np.int64)
            pix = inp["pixel_values"].astype(np.float32)
            pmask = inp["pixel_attention_mask"].astype(bool)
            t1 = time.perf_counter()
            feats = self.vision.run(None, {"pixel_values": pix, "pixel_attention_mask": pmask})[0]
            t2 = time.perf_counter()
            emb = self.embed.run(None, {"input_ids": ids})[0]
            pos = np.where(ids[0] == self.image_token_id)[0]
            emb[0, pos] = feats.reshape(-1, feats.shape[-1])[: len(pos)]

            past = {n: np.zeros((1, self.kv_heads, 0, self.head_dim), np.float32) for n in self.kv_names}
            seq_len = ids.shape[1]
            out_ids: list[int] = []
            cur_emb = emb
            pos_ids = np.arange(seq_len, dtype=np.int64)[None]
            total = seq_len
            first_tok = None
            for _ in range(self.max_tokens):
                feed = {"inputs_embeds": cur_emb, "attention_mask": np.ones((1, total), np.int64),
                        "position_ids": pos_ids, **past}
                outs = self.decoder.run(None, feed)
                logits = outs[0][0, -1]
                for i, n in enumerate(self.kv_names):
                    past[n] = outs[1 + i]
                nxt = int(np.argmax(logits))
                if first_tok is None:
                    first_tok = time.perf_counter()
                if nxt in self.eos_ids:
                    break
                out_ids.append(nxt)
                cur_emb = self.embed.run(None, {"input_ids": np.array([[nxt]], np.int64)})[0]
                pos_ids = np.array([[total]], np.int64)
                total += 1
            text = self.proc.tokenizer.decode(out_ids, skip_special_tokens=True).strip()
            t3 = time.perf_counter()
        text = _clean(text)
        return text, {
            "preprocess_ms": round((t1 - t0) * 1000, 1),
            "vision_ms": round((t2 - t1) * 1000, 1),
            "prefill_ms": round(((first_tok or t3) - t2) * 1000, 1),
            "total_ms": round((t3 - t0) * 1000, 1),
            "tokens": len(out_ids),
        }


def _clean(text: str) -> str:
    text = text.replace("**", "").replace("Image Description:", "").strip()
    # keep the first sentence or two, the captioner tends to ramble
    parts = [p.strip() for p in text.replace("\n", " ").split(". ") if p.strip()]
    out = ". ".join(parts[:2])
    return out if out.endswith(".") else out + "."
