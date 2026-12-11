"""Incremental text chunker: turns an LLM token stream into speakable TTS chunks.

The first chunk is cut as early as possible (a clause of >= 3 words, or a hard limit of ~9 words)
so speech starts while the LLM is still generating. Later chunks are longer (whole sentences) for
better prosody, since by then audio playback provides a time buffer.
"""
from __future__ import annotations

import re

_SENT_END = re.compile(r"([.!?;:])(\s|$)")
_CLAUSE_END = re.compile(r"([,—])(\s|$)")
_MARKDOWN = re.compile(r"[*_`#>\[\]]+")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def clean_for_speech(text: str) -> str:
    text = _MARKDOWN.sub("", text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text


class SpeechChunker:
    def __init__(self, first_min_words: int = 1, first_max_words: int = 9, max_words: int = 28):
        self.first_min_words = first_min_words
        self.first_max_words = first_max_words
        self.max_words = max_words
        self.buf = ""
        self.emitted = 0

    def _cut(self, idx: int) -> str:
        chunk, self.buf = self.buf[:idx].strip(), self.buf[idx:].lstrip()
        if chunk:
            self.emitted += 1
        return chunk

    def push(self, delta: str) -> list[str]:
        self.buf += clean_for_speech(delta)
        out: list[str] = []
        while True:
            chunk = self._next()
            if not chunk:
                break
            out.append(chunk)
        return out

    def _next(self) -> str | None:
        first = self.emitted == 0
        # 1) sentence boundary
        for m in _SENT_END.finditer(self.buf):
            if not first or len(self.buf[: m.end()].split()) >= self.first_min_words:
                return self._cut(m.end())
        # 2) clause boundary: early for the first chunk, only for long later chunks
        min_clause = self.first_min_words if first else self.max_words // 2
        for m in _CLAUSE_END.finditer(self.buf):
            if len(self.buf[: m.end()].split()) >= min_clause:
                return self._cut(m.end())
        # 3) hard word limit, counting only complete words (the last one may still be growing)
        last_space = self.buf.rfind(" ")
        if last_space > 0:
            complete = len(self.buf[:last_space].split())
            if complete >= (self.first_max_words if first else self.max_words):
                return self._cut(last_space)
        return None

    def flush(self) -> str | None:
        chunk = self.buf.strip()
        self.buf = ""
        if chunk and any(c.isalnum() for c in chunk):
            self.emitted += 1
            return chunk
        return None
