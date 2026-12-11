"""Fast unit tests (no models needed): protocol, VAD state machine, chunker, keyframes, scene facts,
metrics, priority outbox."""
from __future__ import annotations

import asyncio
import json
import math

import cv2
import numpy as np
import pytest

from backend.app.audio.vad import EnergyVAD, VADEventType, VADParams, VADStateMachine
from backend.app.metrics import TurnMetrics, summarize
from backend.app.pipeline.outbox import Outbox
from backend.app.protocol import (AudioFrame, ProtocolError, VideoFrame, decode_client_frame, encode_audio,
                                  encode_tts, encode_video)
from backend.app.tts.chunker import SpeechChunker, clean_for_speech
from backend.app.vision.keyframes import KeyframeSelector, RateController, analyze, change_score
from backend.app.vision.scene import visual_facts
from benchmarks.synthetic import encode_jpeg, render_scene

from .conftest import ROOT


# ---- protocol ------------------------------------------------------------------------------------
def test_audio_roundtrip():
    pcm = (np.arange(512) - 256).astype(np.int16)
    f = decode_client_frame(encode_audio(42, 1234.5, pcm))
    assert isinstance(f, AudioFrame) and f.seq == 42 and f.client_ts_ms == 1234.5
    assert np.array_equal(f.pcm, pcm)


def test_video_roundtrip():
    f = decode_client_frame(encode_video(7, 99.0, 448, 336, b"\xff\xd8jpeg"))
    assert isinstance(f, VideoFrame) and (f.width, f.height, f.jpeg) == (448, 336, b"\xff\xd8jpeg")


@pytest.mark.parametrize("bad", [b"", b"\x01", b"\x01\x00\x00\x00", b"\x7fxxxxxxxxxxxxxxxxxxxx", b"\x02" + b"\x00" * 5])
def test_malformed_frames_raise(bad):
    with pytest.raises(ProtocolError):
        decode_client_frame(bad)


def test_tts_header_layout():
    b = encode_tts(3, 9, 22050, 1.0, np.array([1, -1], np.int16))
    assert b[0] == 0x11 and len(b) == 21 + 4


def test_browser_encoded_frames_decode():
    """Frames produced by frontend/src/protocol.ts (fixtures written by `npm test`)."""
    fx = ROOT / "frontend" / "tests" / "fixtures"
    if not (fx / "audio_frame.bin").exists():
        pytest.skip("run `npm test` in frontend/ to produce the browser fixtures")
    a = decode_client_frame((fx / "audio_frame.bin").read_bytes())
    assert a.seq == 5 and a.client_ts_ms == 1234.5 and a.pcm.tolist() == [1, -2, 32767, -32768]
    v = decode_client_frame((fx / "video_frame.bin").read_bytes())
    assert (v.seq, v.width, v.height, v.jpeg) == (9, 448, 336, b"\xff\xd8\xff\xd9")


# ---- VAD state machine ---------------------------------------------------------------------------
def run_trace(probs, params=None, barge=False):
    sm = VADStateMachine(params or VADParams(speculative_silence_ms=128, endpoint_silence_ms=320))
    sm.set_barge_in_mode(barge)
    events = []
    for i, p in enumerate(probs):
        t = (i + 1) * 32.0
        events += [(e.type, t, e) for e in sm.process(p, t, t)]
    return events


def test_vad_start_pause_end():
    probs = [0.0] * 5 + [0.9] * 20 + [0.0] * 15
    ev = run_trace(probs)
    kinds = [e[0] for e in ev]
    assert kinds == [VADEventType.SPEECH_START, VADEventType.SPEECH_PAUSE, VADEventType.SPEECH_END]
    start, pause, end = (e[1] for e in ev)
    assert start == pytest.approx((5 + 3) * 32)            # 96 ms of speech needed
    assert pause - 25 * 32 == pytest.approx(128)           # speculative pause after 128 ms of silence
    assert end - 25 * 32 == pytest.approx(320)             # confirmed endpoint after 320 ms
    assert ev[0][2].t_speech_ms == pytest.approx(5 * 32)   # onset = first voiced window


def test_vad_resume_cancels_endpoint():
    probs = [0.9] * 10 + [0.0] * 5 + [0.9] * 10 + [0.0] * 12
    kinds = [e[0] for e in run_trace(probs)]
    assert kinds == [VADEventType.SPEECH_START, VADEventType.SPEECH_PAUSE, VADEventType.SPEECH_RESUME,
                     VADEventType.SPEECH_PAUSE, VADEventType.SPEECH_END]


def test_vad_hysteresis_keeps_weak_frames():
    # 0.4 is below the start threshold (0.5) but above the end threshold (0.35): no endpoint
    probs = [0.9] * 6 + [0.4] * 20 + [0.0] * 12
    kinds = [e[0] for e in run_trace(probs)]
    assert kinds.count(VADEventType.SPEECH_END) == 1 and VADEventType.SPEECH_PAUSE in kinds
    assert run_trace(probs)[-1][1] == pytest.approx((26 + 10) * 32)


def test_vad_rejects_short_blips():
    assert run_trace([0.9, 0.9, 0.0, 0.9, 0.0] * 4) == []   # < 96 ms of continuous speech


def test_vad_barge_in_mode_is_stricter_and_faster():
    p = VADParams(speculative_silence_ms=128, endpoint_silence_ms=320, bargein_threshold=0.6, bargein_min_speech_ms=64)
    assert run_trace([0.55] * 10, p, barge=True) == []      # 0.55 < 0.6: not enough while assistant talks
    ev = run_trace([0.0, 0.8, 0.8, 0.8], p, barge=True)
    assert ev[0][0] == VADEventType.SPEECH_START and ev[0][2].barge_in and ev[0][1] == pytest.approx(3 * 32)


def test_energy_vad_baseline_separates_tone_from_silence():
    v = EnergyVAD()
    silence = [v(np.random.default_rng(0).normal(0, 1e-4, 512).astype(np.float32)) for _ in range(30)]
    tone = v((0.3 * np.sin(np.arange(512) / 5)).astype(np.float32))
    assert max(silence) < 0.5 < tone


# ---- TTS chunker -----------------------------------------------------------------------------------
def test_chunker_first_chunk_is_short_then_sentences():
    ch = SpeechChunker(first_min_words=1, first_max_words=4, max_words=28)
    out = []
    for tok in "Sure, the square is blue. It sits next to a yellow triangle, near the corner. ".split(" "):
        out += ch.push(tok + " ")
    out += [c for c in [ch.flush()] if c]
    assert out[0] == "Sure,"
    assert len(out[0].split()) <= 4
    assert "the square is blue." in " ".join(out)
    assert all(len(c.split()) <= 28 for c in out)


def test_chunker_hard_limit_on_whole_words():
    # tokens arrive one at a time; the first chunk is cut once 4 complete words are buffered
    ch = SpeechChunker(first_min_words=1, first_max_words=4, max_words=28)
    out = []
    for tok in ["one", " two", " three", " four", " fi", "ve", " six"]:
        out += ch.push(tok)
    assert out == ["one two three four"]
    assert ch.flush() == "five six"


def test_clean_for_speech():
    assert clean_for_speech("**Hello** `world` 😀 # yes") == "Hello world yes"


# ---- keyframes ------------------------------------------------------------------------------------
def frame(scene, t, seed=0, **kw):
    img = render_scene(scene, t, np.random.default_rng(seed), **kw)
    return cv2.imdecode(np.frombuffer(encode_jpeg(img), np.uint8), cv2.IMREAD_COLOR)


def test_change_score_same_scene_low_new_scene_high():
    a, b = analyze(frame("red_circle", 1.0)), analyze(frame("red_circle", 1.5, seed=1))
    c = analyze(frame("smiley", 2.0))
    assert change_score(b, a)["score"] < 0.22 <= change_score(c, a)["score"]


def test_change_score_ignores_heavy_shake_but_sees_small_object():
    a = analyze(frame("hello_text", 10.0, shake_px=12))
    b = analyze(frame("hello_text", 12.0, seed=3, shake_px=12))
    assert change_score(b, a)["score"] < 0.22
    s = analyze(frame("red_circle", 20.0))
    star = analyze(frame("red_circle_star", 20.5, seed=4))
    sc = change_score(star, s)
    assert sc["local"] > 0.5 and sc["score"] >= 0.22


def test_selector_min_interval_refresh_and_stats():
    sel = KeyframeSelector(min_interval_ms=400, max_interval_ms=8000)
    f1, f2 = analyze(frame("red_circle", 0)), analyze(frame("smiley", 0))
    assert sel.consider(f1, 0)[1] == "first"
    assert sel.consider(f2, 100)[0] is False                      # too soon after the last keyframe
    assert sel.consider(f2, 500)[1] == "scene_change"
    assert sel.consider(analyze(frame("smiley", 1, seed=2)), 1000)[1] == "redundant"
    keep, reason, _ = sel.consider(analyze(frame("smiley", 9, seed=5)), 8600)
    assert keep and reason == "refresh"
    assert sel.stats.keyframes == 3 and sel.stats.frames_analyzed == 5


def test_selector_defers_blurry_frames():
    """Camera swung to a new subject: the motion-blurred frame is skipped, the next sharp one kept."""
    sel = KeyframeSelector(blur_patience_ms=700)
    for i in range(6):
        sel.consider(analyze(frame("red_circle", i * 0.25, seed=i)), i * 250)
    blurred = analyze(frame("red_circle_star", 2.0, blur=15))
    keep, reason, _ = sel.consider(blurred, 2000)
    assert (keep, reason) == (False, "blurry")
    keep, reason, _ = sel.consider(analyze(frame("red_circle_star", 2.25, seed=9)), 2250)
    assert keep and reason == "scene_change"


def test_selector_blur_patience_bounds_the_delay():
    sel = KeyframeSelector(blur_patience_ms=700)
    for i in range(6):
        sel.consider(analyze(frame("red_circle", i * 0.25, seed=i)), i * 250)
    b = analyze(frame("red_circle_star", 2.0, blur=15))
    assert sel.consider(b, 2000)[0] is False
    assert sel.consider(b, 2500)[0] is False
    assert sel.consider(b, 2750)[0] is True          # still blurry after 700 ms: accept anyway


def test_rate_controller_idles_and_boosts():
    rc = RateController(fps_active=4, fps_idle=1, idle_after_ms=2500)
    f = analyze(frame("red_circle", 0))
    assert rc.update(f, 0) is None and rc.fps == 4
    assert rc.update(f, 3000) == 1                     # static scene -> 1 fps
    assert rc.update(f, 3100, boost=True) == 4         # user starts talking -> 4 fps
    assert rc.update(analyze(frame("smiley", 0)), 6000) is None and rc.fps == 4


# ---- scene facts -----------------------------------------------------------------------------------
def test_visual_facts_colors():
    f = visual_facts(frame("red_circle", 0))
    assert "red" in f["colors"] and f["background"] in ("white", "grey")
    f = visual_facts(frame("smiley", 0))
    assert "yellow" in f["colors"]


# ---- metrics ---------------------------------------------------------------------------------------
def test_summarize_matches_numpy():
    xs = [5.0, 1.0, 9.0, 3.0, 7.0, 2.0]
    s = summarize(xs)
    assert s["n"] == 6 and s["min"] == 1 and s["max"] == 9
    assert s["mean"] == pytest.approx(np.mean(xs), abs=0.05)
    assert s["median"] == pytest.approx(np.median(xs), abs=0.05)
    assert s["p95"] == pytest.approx(np.percentile(xs, 95), abs=0.05)
    assert summarize([]) == {"n": 0}


def test_turn_metrics_derived():
    m = TurnMetrics(1, t_speech_end=1000, t_endpoint=1320, t_asr_final=1340)
    m.t_speculative = 1128
    m.t_llm_request, m.t_llm_first_token, m.t_first_chunk_text = 1140, 1200, 1260
    m.t_tts_first_audio, m.t_first_audio_sent = 1350, 1355
    d = m.derived()
    assert d["ttfab_from_speech_end_ms"] == 355 and d["ttfab_from_endpoint_ms"] == 35
    assert d["endpoint_delay_ms"] == 320 and d["llm_ttft_ms"] == 60 and d["pipeline_ms"] == 222


# ---- outbox ---------------------------------------------------------------------------------------
async def test_outbox_priority_and_purge():
    sent = []

    async def st(x):
        sent.append(("json", json.loads(x)["type"]))

    async def sb(x):
        sent.append(("bin", x))

    ob = Outbox(st, sb)
    ob.event({"type": "stats"})
    ob.audio(b"a1", 1)
    ob.audio(b"b1", 2)
    ob.audio(b"a2", 1)
    ob.control({"type": "interrupt"})
    assert ob.purge_turn(1) == 2
    task = asyncio.create_task(ob.run())
    await asyncio.sleep(0.05)
    task.cancel()
    assert sent == [("json", "interrupt"), ("bin", b"b1"), ("json", "stats")]
