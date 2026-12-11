"""Binary WebSocket wire protocol.

Binary frames carry media; text frames carry JSON control/events. All integers little-endian.

Client -> server
  AUDIO  0x01 | u32 seq | f64 client_ts_ms | PCM16 mono @16 kHz
  VIDEO  0x02 | u32 seq | f64 client_ts_ms | u16 width | u16 height | JPEG bytes

Server -> client
  TTS    0x11 | u32 turn_id | u32 chunk_seq | u32 sample_rate | f64 server_ts_ms | PCM16 mono
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

AUDIO = 0x01
VIDEO = 0x02
TTS_AUDIO = 0x11

_AUDIO_HDR = struct.Struct("<BId")        # 13 bytes
_VIDEO_HDR = struct.Struct("<BIdHH")      # 17 bytes
_TTS_HDR = struct.Struct("<BIIId")        # 21 bytes


class ProtocolError(ValueError):
    pass


@dataclass(slots=True)
class AudioFrame:
    seq: int
    client_ts_ms: float
    pcm: np.ndarray  # int16


@dataclass(slots=True)
class VideoFrame:
    seq: int
    client_ts_ms: float
    width: int
    height: int
    jpeg: bytes


def encode_audio(seq: int, client_ts_ms: float, pcm16: np.ndarray) -> bytes:
    return _AUDIO_HDR.pack(AUDIO, seq, client_ts_ms) + pcm16.astype("<i2", copy=False).tobytes()


def encode_video(seq: int, client_ts_ms: float, width: int, height: int, jpeg: bytes) -> bytes:
    return _VIDEO_HDR.pack(VIDEO, seq, client_ts_ms, width, height) + jpeg


def encode_tts(turn_id: int, chunk_seq: int, sample_rate: int, server_ts_ms: float, pcm16: np.ndarray) -> bytes:
    return _TTS_HDR.pack(TTS_AUDIO, turn_id, chunk_seq, sample_rate, server_ts_ms) + pcm16.astype(
        "<i2", copy=False
    ).tobytes()


def decode_client_frame(buf: bytes) -> AudioFrame | VideoFrame:
    if not buf:
        raise ProtocolError("empty frame")
    kind = buf[0]
    if kind == AUDIO:
        if len(buf) < _AUDIO_HDR.size or (len(buf) - _AUDIO_HDR.size) % 2:
            raise ProtocolError("malformed audio frame")
        _, seq, ts = _AUDIO_HDR.unpack_from(buf)
        pcm = np.frombuffer(buf, dtype="<i2", offset=_AUDIO_HDR.size)
        return AudioFrame(seq, ts, pcm)
    if kind == VIDEO:
        if len(buf) < _VIDEO_HDR.size + 4:
            raise ProtocolError("malformed video frame")
        _, seq, ts, w, h = _VIDEO_HDR.unpack_from(buf)
        return VideoFrame(seq, ts, w, h, bytes(buf[_VIDEO_HDR.size:]))
    raise ProtocolError(f"unknown frame type 0x{kind:02x}")


def decode_tts(buf: bytes) -> tuple[int, int, int, float, np.ndarray]:
    if len(buf) < _TTS_HDR.size or buf[0] != TTS_AUDIO:
        raise ProtocolError("malformed tts frame")
    _, turn_id, seq, sr, ts = _TTS_HDR.unpack_from(buf)
    return turn_id, seq, sr, ts, np.frombuffer(buf, dtype="<i2", offset=_TTS_HDR.size)
