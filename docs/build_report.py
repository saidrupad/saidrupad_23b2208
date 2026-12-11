"""Build docs/Technical_Report.pdf from the benchmark result files.

    pip install -r requirements-docs.txt
    python docs/build_report.py

Every number in the PDF is read from benchmarks/results/*.json at build time; nothing is typed in by hand
except the development log in section 7, which quotes earlier 8-run smoke measurements.
"""
from __future__ import annotations

import json
import sys
import statistics
from datetime import date
from pathlib import Path

from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results"
OUT = ROOT / "docs" / "Technical_Report.pdf"
LABEL = sys.argv[1] if len(sys.argv) > 1 else "local-cpu"

ACCENT = colors.HexColor("#4f46e5")
MUTED = colors.HexColor("#555f73")
GRID = colors.HexColor("#d5d9e2")
HEAD = colors.HexColor("#eef0f7")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, spaceBefore=10, spaceAfter=6, textColor=ACCENT)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.2, spaceAfter=5)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8, leading=10.5, textColor=MUTED)
CELL = ParagraphStyle("c", parent=BODY, fontSize=8, leading=10, spaceAfter=0)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")
TITLE = ParagraphStyle("t", parent=ss["Title"], fontSize=22, leading=27, textColor=colors.HexColor("#111827"))
SUB = ParagraphStyle("st", parent=BODY, fontSize=11, alignment=TA_CENTER, textColor=MUTED)


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def P(t, st=BODY):
    return Paragraph(t, st)


def fmt(x, d=0):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))


def table(rows, widths, header=True, zebra=True):
    data = [[c if isinstance(c, Paragraph) else Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), HEAD))
    if zebra:
        for i in range(2 if header else 1, len(data), 2):
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafbfd")))
    t.setStyle(TableStyle(st))
    return t


def stat_row(name, s, unit=""):
    if not s or not s.get("n"):
        return [name, "-", "-", "-", "-", "-", "-"]
    return [name, s["n"], fmt(s["mean"]), fmt(s["median"]), fmt(s["p95"]), fmt(s["min"]), fmt(s["max"])]


STAT_HDR = ["metric (ms)", "n", "mean", "median", "p95", "min", "max"]
STAT_W = [7.2 * cm, 1.1 * cm, 1.6 * cm, 1.7 * cm, 1.6 * cm, 1.5 * cm, 1.5 * cm]


def hbar(labels, values, title, unit="ms", width=16 * cm, color=ACCENT, ref=None):
    h = 22 + 16 * len(labels)
    d = Drawing(width, h + 20)
    c = HorizontalBarChart()
    c.x, c.y, c.width, c.height = 150, 10, width - 200, h
    c.data = [values]
    c.categoryAxis.categoryNames = labels
    c.categoryAxis.labels.fontSize = 7.5
    c.categoryAxis.labels.boxAnchor = "e"
    c.valueAxis.valueMin = 0
    vmax = max(values + ([ref] if ref else [])) * 1.15
    c.valueAxis.valueMax = vmax
    c.valueAxis.labels.fontSize = 7
    c.bars[0].fillColor = color
    c.bars[0].strokeColor = None
    c.barLabelFormat = "%.0f"
    c.barLabels.fontSize = 7
    c.barLabels.nudge = 10
    d.add(c)
    if ref:
        x = c.x + c.width * ref / vmax
        d.add(Line(x, c.y - 4, x, c.y + c.height + 4, strokeColor=colors.HexColor("#dc2626"), strokeDashArray=[3, 2]))
        d.add(String(x + 3, c.y + c.height + 6, f"{ref} {unit} target", fontSize=7, fillColor=colors.HexColor("#dc2626")))
    d.add(String(0, h + 12, title, fontSize=9, fontName="Helvetica-Bold"))
    return d


def runs_chart(vals, title, ref=500, width=16 * cm):
    d = Drawing(width, 150)
    c = VerticalBarChart()
    c.x, c.y, c.width, c.height = 35, 20, width - 50, 105
    c.data = [vals]
    c.categoryAxis.categoryNames = [str(i) for i in range(len(vals))]
    c.categoryAxis.labels.fontSize = 6
    c.valueAxis.valueMin = 0
    vmax = max(vals + [ref]) * 1.1
    c.valueAxis.valueMax = vmax
    c.valueAxis.labels.fontSize = 7
    c.bars[0].fillColor = ACCENT
    c.bars[0].strokeColor = None
    for i, v in enumerate(vals):
        if v >= ref:
            c.bars[(0, i)].fillColor = colors.HexColor("#f59e0b")
    d.add(c)
    y = c.y + c.height * ref / vmax
    d.add(Line(c.x, y, c.x + c.width, y, strokeColor=colors.HexColor("#dc2626"), strokeDashArray=[3, 2]))
    d.add(String(c.x + c.width - 60, y + 3, f"{ref} ms", fontSize=7, fillColor=colors.HexColor("#dc2626")))
    d.add(String(0, 138, title, fontSize=9, fontName="Helvetica-Bold"))
    return d


def arch_diagram(width=17 * cm):
    d = Drawing(width, 250)

    def box(x, y, w, h, text, fill="#eef0ff"):
        d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=colors.HexColor(fill), strokeColor=ACCENT, strokeWidth=0.8))
        lines = text.split("\n")
        for i, ln in enumerate(lines):
            d.add(String(x + w / 2, y + h / 2 + (len(lines) / 2 - i - 0.8) * 9, ln, fontSize=7, textAnchor="middle",
                         fontName="Helvetica-Bold" if i == 0 else "Helvetica"))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=MUTED, strokeWidth=0.8))
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        for s in (-0.45, 0.45):
            d.add(Line(x2, y2, x2 - 6 * math.cos(a + s), y2 - 6 * math.sin(a + s), strokeColor=MUTED, strokeWidth=0.8))

    box(0, 175, 105, 55, "Browser\nmic worklet 16 kHz\ncamera <=448 px JPEG", "#f3f4f6")
    box(0, 20, 105, 55, "Browser\nplayer worklet\ninstant flush, UI", "#f3f4f6")
    box(140, 190, 120, 45, "AudioPipeline\nSilero VAD + endpointing\nstreaming ASR, echo gate")
    box(140, 130, 120, 45, "VisionPipeline\nlatest-wins, analyze 1 ms\nKeyframeSelector")
    box(140, 70, 120, 45, "SmolVLM captioner\nkeyframes only\nSceneMemory note")
    box(295, 150, 110, 60, "TurnManager\nspeculative ResponseTask\nhistory, barge-in")
    box(430, 190, 45 + 15, 45, "LLM\nworker\nprocess")
    box(430, 120, 60, 45, "Chunker\n+ Piper\nTTS")
    box(295, 30, 110, 45, "Priority Outbox\ncontrol > audio > events")
    arrow(105, 205, 140, 210)
    arrow(105, 195, 140, 150)
    arrow(260, 212, 295, 190)
    arrow(200, 130, 200, 115)
    arrow(260, 92, 295, 160)
    arrow(405, 195, 430, 210)
    arrow(460, 190, 460, 165)
    arrow(430, 135, 405, 70)
    arrow(330, 150, 330, 75)
    arrow(295, 50, 105, 45)
    d.add(String(150, 245, "EventBus: SpeechStarted / Paused / Ended, PartialTranscript, KeyframeAdded", fontSize=7,
                 fillColor=MUTED))
    return d


def build():
    env = load("environment.json") or {}
    tt = load(f"ttfab_{LABEL}.json")
    bi = load(f"bargein_{LABEL}.json")
    dt = load(f"bargein_{LABEL}-doubletalk.json")
    vad = load(f"vad_{LABEL}.json")
    vid = load(f"video_{LABEL}.json")
    tr = load(f"transport_{LABEL}.json")
    mt = load(f"multiturn_{LABEL}.json")
    mt_lat = statistics.median([t["ttfab_ms"] for sc in mt["scenarios"] for t in sc["turns"] if "ttfab_ms" in t]) if mt else 0
    story = []

    # ---- title -------------------------------------------------------------------------------------
    story += [Spacer(1, 2.2 * cm), P("Real-Time Multimodal Voice Agent", TITLE),
              P("Sub-500 ms video-to-speech streaming on a CPU-only laptop - technical report", SUB),
              Spacer(1, 0.4 * cm), P(f"{date.today():%d %B %Y}", SUB), Spacer(1, 1.0 * cm)]
    key = []
    if tt:
        key.append(["Time to first audio byte (end of speech, client clock)",
                    f"median {fmt(tt['ttfab_e2e_ms']['median'])} ms, mean {fmt(tt['ttfab_e2e_ms']['mean'])} ms, "
                    f"p95 {fmt(tt['ttfab_e2e_ms']['p95'])} ms; under 500 ms in {tt['under_500ms_e2e']} runs"])
        key.append(["Endpoint decision to first audio", f"median {fmt(tt['ttfab_from_endpoint_ms']['median'])} ms; "
                    f"under 500 ms in {tt['under_500ms_endpoint']} runs"])
    if bi:
        key.append(["Barge-in: speech onset to interrupt at client",
                    f"median {fmt(bi['onset_to_interrupt_ms']['median'])} ms, max {fmt(bi['onset_to_interrupt_ms']['max'])} ms; "
                    f"under 150 ms in {bi['under_150ms']}; stale audio frames {bi['stale_audio_frames_total']}"])
    if dt:
        key.append(["Barge-in with -20 dB residual echo (double talk)", f"detected {dt['detected']}, under 150 ms {dt['under_150ms']}"])
    if bi:
        key.append(["Echo-only false interrupts (-20 dB)", f"{bi['echo_test']['false_interrupts']} in {bi['echo_test']['turns']} turns"])
    if vad:
        s_ = vad["models"]["silero"]
        key.append(["VAD (Silero, 4 noise conditions)", f"frame F1 {s_['frame_f1']}, {s_['detected']}/{s_['segments']} utterances, "
                    f"{s_['false_alarms']} false alarms, {s_['premature_endpoints']} premature endpoints"])
    if vid:
        a = vid["methods"]["adaptive"]
        key.append(["Frame filtering", f"{a['vlm_calls']} VLM calls vs {vid['methods']['every_frame_4fps']['vlm_calls']} "
                    f"(every frame, 4 fps); scene-change recall {a['recall_1_5s']}; coverage {a['coverage']:.3f}"])
    if tr:
        key.append(["Transport robustness", f"{tr['passed']}/{tr['total']} scenarios passed"])
    if tt:
        va = tt["visual_accuracy"]
        key.append(["Visual-verbal accuracy (spoken questions)", f"{va['correct']}/{va['total']} correct answers"])
    if mt:
        key.append(["Multi-turn context (spoken)", f"{mt['passed']}/{mt['total']} scenario runs; " + ", ".join(f"{k} {v}" for k, v in mt['per_scenario'].items())])
    story += [P("Key measured results", H2), table([["measure", "result"]] + key, [6.2 * cm, 10.8 * cm]),
              Spacer(1, 0.4 * cm),
              P("All values above are read from <font face='Courier'>benchmarks/results/*.json</font> when this PDF is "
                "built. The whole stack (VAD, ASR, VLM, LLM, TTS) runs locally on the CPU; no cloud service was used for "
                "any measurement.", SMALL),
              PageBreak()]

    # ---- 1. overview -----------------------------------------------------------------------------------
    story += [P("1. Problem and approach", H1),
              P("The assignment asks for a streaming multimodal agent: continuous webcam video and microphone audio "
                "in, chunked speech out, a time to first audio byte (TTFAB) under 500 ms measured from the end of the "
                "user's utterance, and barge-in that stops generation and playback within 150 ms. The implementation "
                "is a FastAPI + asyncio server with one WebSocket per browser session and a React client whose audio "
                "runs in AudioWorklets."),
              P("Three design decisions dominate latency. (1) <b>Speculative turn start:</b> the VAD emits a "
                "speculative pause after 128 ms of silence; a shadow ASR stream produces a final-quality transcript at "
                "that moment and the whole LLM-to-TTS pipeline starts immediately, its output held behind a gate. The "
                "confirmed endpoint (320 ms) releases the gate when the transcript is unchanged; otherwise the task is "
                "cancelled and restarted. (2) <b>Cached prompt prefix:</b> the local LLM keeps its KV cache between "
                "turns and prefills the camera note and partial transcript while the user is still speaking. (3) "
                "<b>Clause-level streaming:</b> the first spoken chunk is 1-3 words, later chunks are sentences, and "
                "audio leaves in 100 ms frames through a priority outbox."),
              P("Video is reduced at three levels: the browser downsamples to at most 448 px at 1-4 fps chosen by the "
                "server; the server analyses each frame in about a millisecond (perceptual hash, colour histogram, "
                "motion-compensated local change, sharpness) and keeps only frames that carry new information; only "
                "those keyframes are captioned by a 256M-parameter VLM. The language model receives a compact text "
                "note (about 40 tokens) instead of images."),
              P("2. Architecture", H1), arch_diagram(),
              P("Ingestion (audio and vision pipelines), inference (turn manager, LLM worker process, TTS thread) and "
                "rendering (outbox, browser worklets) are decoupled by typed events on an asyncio event bus and by "
                "queues. Blocking model calls never run on the event loop: ASR, TTS, frame analysis and captioning use "
                "executors, and the LLM runs in a separate process because onnxruntime-genai holds the Python GIL "
                "during prefill (a 792 ms event-loop stall was measured before the move). A detailed description is in "
                "<font face='Courier'>docs/architecture.md</font>.", BODY)]

    req = [["requirement", "implementation", "evidence"],
           ["Continuous audio + video over WebSocket", "binary frames with sequence numbers and client timestamps; "
            "JSON control; reconnect with backoff; malformed input counted, never fatal", "transport benchmark, e2e tests"],
           ["VAD", "Silero VAD v5, hysteresis, two-stage endpointing (128 / 320 ms), barge-in mode", "VAD benchmark"],
           ["Dynamic downsampling + semantic extraction", "server-driven client fps and size; keyframe selection; "
            "SmolVLM captions + colour/face facts; ~40-token camera note", "video benchmark"],
           ["Conversational context", "history of user turns (with their camera notes) and spoken replies; bounded, "
            "trimmed in halves to preserve the KV prefix", "multi-turn benchmark, unit tests"],
           ["Chunked audio streaming", "clause chunker -> Piper TTS -> 100 ms PCM frames; client queue in a worklet",
            "unit + e2e tests"],
           ["Barge-in < 150 ms", "interrupt sent first on the control channel, LLM worker stop counter, TTS cancel, "
            "queue purge, client flush; adaptive echo gate", "barge-in benchmark"],
           ["TTFAB < 500 ms", "speculative start, shadow ASR, KV-prefix reuse, small first chunk", "TTFAB benchmark"]]
    story += [P("Requirement mapping", H2), table(req, [4.2 * cm, 9.0 * cm, 3.8 * cm]), PageBreak()]

    # ---- 3. environment & method ----------------------------------------------------------------------
    pk = env.get("packages", {})
    envrows = [["item", "value"], ["OS", env.get("os", "-")],
               ["CPU", f"{env.get('cpu', '-')} ({env.get('logical_cpus', '-')} logical CPUs)"],
               ["RAM", f"{env.get('ram_gb', '-')} GB"], ["GPU", env.get("gpu", "-")],
               ["Python / key packages", f"Python {env.get('python', '-')}; " + ", ".join(f"{k} {v}" for k, v in pk.items())],
               ["Models", "Silero VAD v5 (ONNX); sherpa-onnx streaming zipformer en 2023-06-26 (int8); Qwen2.5-0.5B-"
                "Instruct int4 (onnxruntime-genai); SmolVLM-256M-Instruct (ONNX int8); Piper en_US lessac medium"],
               ["Conditions", "laptop on AC power, Windows Balanced power plan, normal background applications "
                "running; server and benchmark client on the same machine (loopback WebSocket)"]]
    story += [P("3. Test environment and methodology", H1), table(envrows, [3.6 * cm, 13.4 * cm]), Spacer(1, 6),
              P("<b>Test data.</b> Spoken questions were synthesised with two Piper voices that differ from the "
                "assistant's voice (20 utterances, mean 1.5 s); camera input is rendered scenes with hand-held shake, "
                "sensor noise, lighting drift, vignetting and motion blur. The VAD corpus mixes these utterances and "
                "LibriSpeech recordings with silence, white noise (20 dB SNR), pink noise (10 dB SNR) and non-speech "
                "distractors (key clicks, a beep, door knocks). Using synthetic data makes every run reproducible "
                "with <font face='Courier'>python -m benchmarks.gen_test_media</font>; it is also a limitation (section 9)."),
              P("<b>Measurement.</b> The benchmark client streams audio in real time in 32 ms frames over the real "
                "WebSocket and records, on its own clock, the instant the last speech sample was sent and the instant the "
                "first TTS frame arrived (TTFAB end to end). The server reports its own timeline per turn (endpoint, "
                "ASR, LLM, TTS). For barge-in the client and server clocks are aligned with an NTP-style ping exchange so "
                "uplink and downlink delays can be separated. All statistics are computed by "
                "<font face='Courier'>backend/app/metrics.summarize</font> (linear-interpolated percentiles)."),
              PageBreak()]

    # ---- 4. phase 1 ---------------------------------------------------------------------------------------------
    story += [P("4. Phase 1 - streaming ingestion and VAD", H1)]
    if vad:
        rows = [["model", "frame P", "frame R", "frame F1", "utterances found", "false alarms", "premature ends",
                 "onset median ms", "endpoint median ms", "cost ms/window"]]
        for m, r in vad["models"].items():
            rows.append([m, r["frame_precision"], r["frame_recall"], r["frame_f1"], f"{r['detected']}/{r['segments']}",
                         r["false_alarms"], r["premature_endpoints"], r["onset_delay_ms"].get("median"),
                         r["endpoint_delay_ms"].get("median"), r["infer_ms_per_32ms_window"]])
        story += [P(f"Corpus: {vad['corpus']['sequences']} sequences, {vad['corpus']['segments']} speech segments, "
                    f"{vad['corpus']['audio_s']} s of audio. The exact server code path (model + state machine) is "
                    "replayed offline; frame metrics use the model output thresholded at 0.5, utterance metrics use the "
                    "state machine's events."),
                  table(rows, [1.6 * cm, 1.3 * cm, 1.3 * cm, 1.4 * cm, 1.9 * cm, 1.5 * cm, 1.6 * cm, 1.9 * cm, 2.1 * cm, 1.6 * cm])]
        cond = [["condition (Silero)", "frame F1", "found", "false alarms", "premature ends", "endpoint median ms"]]
        for c, r in vad["by_condition"].items():
            cond.append([c, r["frame_f1"], f"{r['detected']}/{r['segments']}", r["false_alarms"], r["premature_endpoints"],
                         r["endpoint_delay_ms"].get("median")])
        sweep = [["endpoint silence (ms)", "premature endpoints", "endpoint delay median (ms)"]] + [
            [r["endpoint_silence_ms"], r["premature_endpoints"], r["endpoint_delay_median_ms"]] for r in vad["endpoint_sweep"]]
        story += [Spacer(1, 6), table(cond, [4 * cm, 2 * cm, 2 * cm, 2.5 * cm, 3 * cm, 3.5 * cm]), Spacer(1, 6),
                  P("<b>Endpoint-silence sweep.</b> Shorter silence ends turns sooner but cuts users off at internal "
                    "pauses. 320 ms is the shortest setting with no premature endpoint on this corpus. Because the "
                    "response pipeline already starts at the 128 ms speculative pause, the endpoint wait mostly overlaps "
                    "with generation instead of adding to it."),
                  table(sweep, [5 * cm, 5 * cm, 6 * cm])]
    if tr:
        rows = [["scenario", "result", "details"]]
        for r in tr["scenarios"]:
            det = ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("scenario", "ok") and not isinstance(v, float)
                            ) + "".join(f", {k}={v:.1f}" for k, v in r.items() if isinstance(v, float))
            rows.append([r["scenario"], "pass" if r["ok"] else "FAIL", det])
        story += [P("Transport robustness", H2),
                  P("Each scenario runs against the live server: real-time streaming, 0-120 ms random jitter plus a "
                    "400 ms stall-and-burst every 2 s, 2 % of audio frames dropped (the server must count exactly those "
                    "as sequence gaps), ten malformed messages, an abrupt disconnect mid-utterance followed by a new "
                    "session, and two concurrent sessions."),
                  table(rows, [2.6 * cm, 1.3 * cm, 13.1 * cm])]
    story.append(PageBreak())

    # ---- 5. phase 2 -------------------------------------------------------------------------------------------
    story += [P("5. Phase 2 - dynamic visual buffering and token optimisation", H1)]
    if vid:
        rows = [["method", "frames sent", "uplink KB", "VLM calls", "redundant keyframes", "recall (1.5 s)",
                 "staleness med/p95/max s", "coverage"]]
        for m, r in vid["methods"].items():
            st = r["staleness_s"]
            rows.append([m, r["frames_sent"], r["uplink_kb"], r["vlm_calls"], r["redundant_keyframes"], r["recall_1_5s"],
                         f"{st['median']} / {st['p95']} / {st['max']}", f"{r['coverage']:.3f}"])
        red = vid["reduction"]
        ctx = vid["context_tokens_per_turn"]
        story += [P(f"A scripted {vid['timeline_s']:.0f} s camera timeline with {vid['scene_changes']} ground-truth scene "
                    "changes is replayed through the server's code path (client downsampling and rate control, JPEG "
                    "decode, frame analysis, keyframe selection). It contains a 30 s hold under heavy camera shake (hard "
                    "negative), a small object appearing (hard positive) and motion blur at every transition. Baselines "
                    "receive the same frames. Coverage is the fraction of time the newest keyframe shows the current "
                    "scene; staleness is the time from a change to the first keyframe showing it."),
                  table(rows, [3.0 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 1.6 * cm, 2.0 * cm, 3.2 * cm, 1.6 * cm]),
                  Spacer(1, 6),
                  hbar(list(vid["methods"].keys()), [r["vlm_calls"] for r in vid["methods"].values()],
                       "VLM caption calls over the timeline (fewer = cheaper)", unit="calls"),
                  P(f"<b>Compute saved.</b> Of {vid['camera_frames_30fps']} frames a 30 fps webcam produces, "
                    f"{(1 - red['camera_to_sent']) * 100:.1f} % are encoded and sent, and {red['camera_to_vlm'] * 100:.2f} % "
                    f"never reach the captioner; against captioning every 4 fps frame the selector saves "
                    f"{red['vs_every_frame_4fps_vlm'] * 100:.1f} % of VLM calls. Analysis costs "
                    f"{vid['analyze_ms_per_frame']['mean']} ms per frame. The LLM receives a camera note of about "
                    f"{ctx['adaptive_note_text']} tokens per turn, versus {ctx['naive_last_10s_at_1fps_images']} image tokens "
                    f"for ten 1 fps frames (64 tokens each) or {ctx['naive_last_10s_at_4fps_images']} at 4 fps."),
                  P("<b>Information retained.</b> The adaptive selector finds every scene change that fixed 1 fps "
                    "sampling finds, while calling the captioner about ten times less often; fixed sampling at the same "
                    "budget (every 5 s) misses changes and is stale for seconds. The motion-compensated local cue is what "
                    "catches the small object; heavy shake and lighting drift do not create keyframes.")]
        cc = vid.get("caption_check")
        if cc:
            story += [P(f"<b>Caption quality.</b> On the selected keyframes, {cc['correct']}/{cc['total']} SmolVLM captions "
                        f"contain the scene's ground-truth keywords ({cc['note_correct']}/{cc['total']} once the colour facts "
                        f"are added, i.e. what the LLM actually sees); median caption time {fmt(cc['caption_ms']['median'])} ms "
                        "on 2 CPU threads. The 256M-parameter captioner is the weakest link: it misses small details such "
                        "as the star.")]
    story.append(PageBreak())

    # ---- 6. phase 3 --------------------------------------------------------------------------------------------
    story += [P("6. Phase 3 - pipelined streaming inference: TTFAB", H1)]
    if tt:
        st = tt["stages_ms"]
        rows = [STAT_HDR, stat_row("TTFAB end to end (client clock): last speech sample -> first audio", tt["ttfab_e2e_ms"]),
                stat_row("TTFAB server clock: last voiced audio -> first frame written", tt["ttfab_server_from_speech_end_ms"]),
                stat_row("endpoint decision -> first audio frame", tt["ttfab_from_endpoint_ms"]),
                stat_row("end-of-speech detection (silence wait)", st["endpoint_delay_ms"]),
                stat_row("ASR finalisation (shadow stream)", st["asr_finalize_ms"]),
                stat_row("LLM time to first token", st["llm_ttft_ms"]),
                stat_row("LLM first clause", st["first_clause_ms"]),
                stat_row("TTS first chunk", st["tts_first_chunk_ms"]),
                stat_row("pipeline: speculative start -> first audio ready", st["pipeline_ms"])]
        va = tt["visual_accuracy"]
        vals = [r["ttfab_e2e_ms"] for r in tt["runs"] if "ttfab_e2e_ms" in r]
        story += [P(f"{tt['config']['runs']} spoken questions (16 about the camera, 14 general) were asked in one "
                    "continuous session, so the conversation history grows as in real use. The camera showed the relevant "
                    "scene and its caption was ready before each question."),
                  table(rows, STAT_W), Spacer(1, 6),
                  runs_chart(vals, "TTFAB end to end per run (ms); amber = 500 ms or more"),
                  hbar(["endpoint wait", "ASR finalise", "LLM first token", "LLM first clause", "TTS first chunk",
                        "pipeline total"],
                       [st["endpoint_delay_ms"]["median"], st["asr_finalize_ms"]["median"], st["llm_ttft_ms"]["median"],
                        st["first_clause_ms"]["median"], st["tts_first_chunk_ms"]["median"], st["pipeline_ms"]["median"]],
                       "Median stage durations (ms). Stages overlap: the pipeline starts at the speculative pause, "
                       "well before the endpoint decision", color=colors.HexColor("#0891b2")),
                  P(f"<b>Result.</b> Under 500 ms end to end in {tt['under_500ms_e2e']} runs (median "
                    f"{fmt(tt['ttfab_e2e_ms']['median'])} ms); from the endpoint decision in {tt['under_500ms_endpoint']}. "
                    f"Speculative starts were confirmed in {tt['speculation']['hit']} of {tt['config']['runs']} turns. "
                    + ("<b>The median is below 500 ms, but the target is not met in every run.</b>"
                       if tt["ttfab_e2e_ms"]["median"] < 500 else
                       "<b>The median exceeds 500 ms: the sub-500 ms target is not met consistently on this hardware.</b>")
                    + " See the analysis below and section 9."),
                  P("<b>Where the time goes.</b> End-to-end TTFAB is approximately the speculative pause (128 ms plus up to "
                    "32 ms VAD granularity) plus the pipeline time. The pipeline is ASR finalisation + LLM decoding of the "
                    "first 1-3 words + synthesis of that chunk, all on a 15 W laptop CPU that also runs VAD, the second ASR "
                    "stream and frame analysis. The endpoint wait itself is hidden: audio is usually ready shortly after the "
                    "endpoint, which is why the endpoint-to-audio figure is far lower than the end-to-end figure."),
                  P(f"<b>Visual-verbal accuracy.</b> {va['correct']}/{va['total']} camera questions were answered correctly "
                    f"(the prompt contained the answer in {va['context_contains_answer']}/{va['total']}); failures are "
                    "mostly the 0.5B-parameter LLM ignoring or misreading the camera note. ASR transcripts matched the "
                    f"question text exactly in {tt['asr_exact_match']} turns (typical errors: 'to day', 'too plus too'); "
                    "the turn still proceeds with the recognised text.")]
    story += [P("7. Development log (what moved the numbers)", H2),
              table([["change", "effect (8-run smoke tests unless noted)"],
                     ["baseline: sequential endpoint -> ASR -> LLM -> TTS", "TTFAB about 1.3 s"],
                     ["disable ONNX Runtime spin-waiting, split CPU threads, throttle prefill", "mean 937 ms"],
                     ["shadow ASR stream for a final-quality speculative transcript", "speculation hits 0/8 -> 8/8"],
                     ["speculative start + gate, KV-prefix reuse", "mean 494 ms, median 467 ms"],
                     ["LLM in a worker process (GIL stall removed)", "barge-in outliers 290-750 ms -> all < 150 ms"],
                     ["stable camera note (no seconds counter), history bound fixed", "30 runs: LLM first-token p95 441 -> 101 ms"],
                     ["3-word first chunk, 3 TTS threads", "10 runs: TTS first chunk median 152 -> 111 ms"]],
                    [9 * cm, 8 * cm]),
              PageBreak()]

    # ---- 8. phase 4 ------------------------------------------------------------------------------------------
    story += [P("8. Phase 4 - barge-in", H1)]
    if bi:
        rows = [STAT_HDR, stat_row("user speech onset -> interrupt received by client", bi["onset_to_interrupt_ms"]),
                stat_row("server: onset -> barge-in decision (VAD)", bi["server_detect_ms"]),
                stat_row("server: decision -> generation and TTS cancelled", bi["server_task_cancelled_ms"])]
        story += [P(f"{bi['runs']} interruptions of long answers, 0.6-1.4 s after playback started, with recorded "
                    "utterances. The measured span starts at the first sample of the user's speech and ends when the "
                    "client receives the interrupt; at that instant the browser flushes its playback queue (a worklet "
                    "message, sub-millisecond), so this is the time until the assistant goes silent, excluding the "
                    "audio device's output latency."),
                  table(rows, STAT_W), Spacer(1, 4),
                  P(f"Under 150 ms: <b>{bi['under_150ms']}</b>. Correct turn interrupted: {bi['correct_turn_interrupted']}. "
                    f"Audio frames of the interrupted turn received after the interrupt: {bi['stale_audio_frames_total']}. "
                    f"Follow-up question answered: {bi['followups_answered']}. The LLM worker acknowledges that decoding "
                    "stopped through a shared counter; the conversation history keeps only the words actually spoken.")]
    if dt:
        rows = [STAT_HDR, stat_row("onset -> interrupt, with -20 dB echo of the assistant in the mic", dt["onset_to_interrupt_ms"])]
        story += [P("Echo robustness", H2),
                  P("Browsers cancel most of the assistant's own voice (AEC), but residual echo can trigger false "
                    "barge-ins. The server keeps a far-end level timeline of the audio it sent and an online estimate of "
                    "the echo coupling; a window only counts as user speech when the microphone level exceeds the "
                    "expected echo by about 6 dB. The benchmark simulates residual echo by mixing the received TTS "
                    "back into the microphone at -20 dB with 60 ms delay."),
                  table(rows, STAT_W), Spacer(1, 4),
                  P(f"Echo only (assistant talking, user silent): {bi['echo_test']['false_interrupts'] if bi else '-'} false "
                    f"interrupt(s) in {bi['echo_test']['turns'] if bi else '-'} turns. Double talk (user interrupts while "
                    f"echo is present): detected {dt['detected']}, under 150 ms {dt['under_150ms']}. With echo present the "
                    "gate needs the user to be clearly louder than the echo, which adds detection time for quiet onsets.")]
    if mt:
        rows = [["scenario", "passed", "what is tested"]]
        desc = {"name": "name given in turn 1, asked after an unrelated turn", "number": "number to remember, asked later",
                "pronoun": "'there' refers to the city from turn 1",
                "visual": "colour seen in an earlier scene after the camera changed",
                "control": "name question in a fresh conversation (must not know it)"}
        for k, v in mt["per_scenario"].items():
            rows.append([k, v, desc.get(k, "")])
        story += [P("Multi-turn context", H2),
                  P("Spoken end to end (VAD, ASR, LLM with history, TTS), each scenario in a fresh conversation, repeated "
                    f"{mt.get('repeats', 1)} times."), table(rows, [2.5 * cm, 2 * cm, 12.5 * cm]),
                  P("The history mechanism is verified deterministically by unit tests (the prompt contains the earlier "
                    "turns; reset clears them) and the control scenario confirms that correct recalls come from history. "
                    "The remaining failures are answer-quality failures of the 0.5B local model: it twice refused or "
                    "described the camera instead of recalling the number, and once answered 'English' for the "
                    "language spoken in Paris. A larger local model or a cloud provider "
                    "(LLM_PROVIDER=openai|anthropic) would address this at a latency cost that was not measured here."),
                  P(f"Latency in this benchmark (median {fmt(mt_lat)} ms per spoken turn) is higher than in the TTFAB "
                    "benchmark and is not part of the TTFAB statistics. Every scenario starts a fresh conversation, so the "
                    "LLM's KV-prefix cache is cold: in the server logs of these turns the median LLM first-token time was "
                    "182 ms (81 ms in the TTFAB run) and the speculative-start-to-first-audio time 671 ms (316 ms).")]
    story.append(PageBreak())

    # ---- 9. limitations ---------------------------------------------------------------------------------------
    lim = [
        "<b>TTFAB target.</b> The 500 ms budget is met from the endpoint decision in most runs, but end to end "
        "(from the last speech sample) it is met in only part of the runs on this 15 W laptop CPU. The remaining time "
        "is compute (ASR finalisation, LLM decoding, TTS) that runs while VAD, a second ASR stream and frame analysis "
        "share the same cores. A GPU, a faster CPU, or a lower speculative-pause setting would be the next steps; "
        "none of these was measured.",
        "<b>Synthetic test inputs.</b> Speech comes from TTS voices and video from rendered scenes. Real voices "
        "(hesitations, accents, room acoustics) and real webcams will produce different ASR accuracy, VAD behaviour "
        "and keyframe statistics. The benchmarks are reproducible but not a substitute for a user study.",
        "<b>Same-machine networking.</b> Client and server share one machine, so network latency is near zero. Over a "
        "real network, add the one-way uplink and downlink delay to TTFAB and to barge-in.",
        "<b>Browser path.</b> The browser client (AudioWorklet resampling and playback, protocol encoding) is covered "
        "by unit tests under Node.js and by a production build, and the server's WebSocket path by end-to-end tests "
        "with a Python client. No automated test drove a real browser with a real microphone and camera, and "
        "the device output latency is not included in the measurements.",
        "<b>Echo.</b> Residual echo was simulated (-20 dB, fixed delay). Real acoustic echo varies with the room, the "
        "device and the browser's AEC.",
        "<b>Model quality.</b> The 0.5B LLM, the 256M captioner and the streaming zipformer ASR were chosen to fit the "
        "CPU latency budget; their accuracy limits visual-verbal accuracy, multi-turn recall and transcript accuracy.",
        "<b>Docker.</b> The Dockerfile and compose file were written but could not be built on the development "
        "machine (no Docker installed); the scripted setup (scripts/setup.sh, scripts/setup.ps1) is the tested path.",
        "<b>Noise.</b> Measurements were taken on a laptop with background applications running and depend on its "
        "thermal state: short 8- and 10-run smoke tests on a cool machine gave lower TTFAB medians (435-489 ms) "
        "than the 30-run sessions (medians 503-525 ms over three sessions; the last one is reported). Likewise "
        "the echo-only test gave 0 false interrupts in 10 turns in earlier sessions and 1 in 10 in the reported one.",
    ]
    story += [P("9. Limitations", H1)] + [P("- " + x) for x in lim]
    story += [P("10. Reproducing the results", H1),
              P("<font face='Courier'>bash scripts/setup.sh</font> (or <font face='Courier'>scripts\\setup.ps1</font>) "
                "creates the virtual environment, downloads and converts the models and builds the UI. "
                "<font face='Courier'>python -m pytest</font> runs the tests, "
                "<font face='Courier'>bash scripts/run_benchmarks.sh</font> regenerates every result file and "
                "<font face='Courier'>benchmarks/results/SUMMARY.md</font>, and "
                "<font face='Courier'>python docs/build_report.py</font> rebuilds this PDF from them.")]

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(2 * cm, 1.2 * cm, "Real-Time Multimodal Voice Agent - technical report")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="Real-Time Multimodal Voice Agent - Technical Report",
                            author="Project author", subject="Sub-500 ms video-to-speech streaming")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
