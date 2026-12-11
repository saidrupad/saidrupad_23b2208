# Benchmark summary (local-cpu)

All numbers below are copied from the JSON result files in this folder, produced by the scripts in `benchmarks/`. Hardware and methodology are described in `docs/Technical_Report.pdf`.

## Environment

- OS: Windows 11 (10.0.26300)
- CPU: 12th Gen Intel(R) Core(TM) i5-1235U (12 logical CPUs), RAM 15.7 GB
- GPU: none used (CPU-only inference)
- Python 3.12.4; onnxruntime 1.32.0, onnxruntime-genai 0.20.0, sherpa-onnx 1.12.40, fastapi 0.167.0, uvicorn 0.56.0, numpy 2.5.5, opencv-python-headless 5.1.0.95, transformers 5.27.0, websockets 17.4

## Phase 3 - time to first audio byte (TTFAB)

Runs: 30 spoken questions (real-time audio over WebSocket, camera on).

| metric (ms) | n | mean | median | p95 | min | max |
|---|---|---|---|---|---|---|
| TTFAB, end of speech -> first audio (client clock) | 30 | 594.5 | 502.8 | 979.9 | 441.7 | 1137.1 |
| TTFAB, server clock (last voiced audio -> first frame sent) | 30 | 572.1 | 477.6 | 947.7 | 420.4 | 1169.1 |
| endpoint decision -> first audio | 30 | 205.6 | 119.7 | 564.3 | 48.7 | 796.5 |
| end-of-speech detection (silence wait) | 30 | 366.5 | 367.5 | 419.2 | 308.9 | 441.9 |
| ASR finalisation | 30 | 95.8 | 67.8 | 224.5 | 49.5 | 231.2 |
| LLM time to first token | 30 | 122.5 | 81.2 | 327.3 | 59.7 | 452.7 |
| LLM first clause | 30 | 200.7 | 140.3 | 408.9 | 112.9 | 621.8 |
| TTS first chunk | 30 | 124.4 | 111.2 | 194.8 | 86.8 | 211.7 |
| pipeline (speculative start -> audio ready) | 30 | 421.1 | 315.8 | 804.9 | 258.8 | 1025.8 |

- Under 500 ms (end of speech -> first audio): **14/30**
- Under 500 ms (endpoint -> first audio): 25/30
- Speculative-start outcomes: {'hit': 30, 'miss': 0, 'none': 0}
- Visual-verbal accuracy: {'correct': 12, 'total': 16, 'context_contains_answer': 13}
- ASR exact transcript match: 17/30

## Phase 4 - barge-in

| metric (ms) | n | mean | median | p95 | min | max |
|---|---|---|---|---|---|---|
| user speech onset -> interrupt received by client | 20 | 85.1 | 81.2 | 123.4 | 47.0 | 131.9 |
| server: onset -> barge-in decision | 20 | 60.2 | 63.7 | 73.9 | 35.3 | 87.4 |
| server: decision -> generation + TTS cancelled | 20 | 10.4 | 10.8 | 13.5 | 4.0 | 19.7 |

- Detected: 20/20; under 150 ms: **20/20**
- Stale audio frames after interrupt: 0; correct turn: 20/20; follow-up answered: 20/20
- Echo-only false interrupts: {'turns': 10, 'false_interrupts': 1, 'echo_level_db': -20}

## Phase 4 - barge-in with -20 dB residual echo (double talk)

| metric (ms) | n | mean | median | p95 | min | max |
|---|---|---|---|---|---|---|
| user speech onset -> interrupt received by client | 10 | 104.9 | 105.2 | 163.1 | 48.9 | 163.6 |
| server: onset -> barge-in decision | 10 | 61.8 | 64.2 | 72.8 | 40.2 | 73.2 |
| server: decision -> generation + TTS cancelled | 10 | 12.2 | 12.1 | 13.7 | 10.4 | 14.4 |

- Detected: 10/10; under 150 ms: **8/10**
- Stale audio frames after interrupt: 0; correct turn: 10/10; follow-up answered: 10/10
- Echo-only false interrupts: {'turns': 0, 'false_interrupts': 0, 'echo_level_db': -20}

## Phase 1 - VAD

Corpus: {'sequences': 8, 'segments': 40, 'audio_s': 142.2, 'conditions': ['clean', 'distractors', 'pink_10db', 'white_20db']}

| model | frame P | frame R | frame F1 | detected | false alarms | premature endpoints | onset median (ms) | endpoint median (ms) | ms / 32 ms window |
|---|---|---|---|---|---|---|---|---|---|
| silero | 0.9899 | 0.9555 | 0.9724 | 40/40 | 0 | 0 | 13.8 | 348.6 | 0.101 |
| energy | 0.8386 | 0.776 | 0.8061 | 39/40 | 0 | 4 | -12.3 | 325.9 | 0.004 |

Endpoint-silence sweep (Silero): 200 ms -> 3 premature, median delay 252.6 ms; 256 ms -> 2 premature, median delay 284.6 ms; 320 ms -> 0 premature, median delay 348.6 ms; 400 ms -> 0 premature, median delay 444.6 ms; 480 ms -> 0 premature, median delay 508.6 ms; 640 ms -> 0 premature, median delay 668.6 ms

## Phase 1 - transport robustness

6/6 scenarios passed.

| scenario | result | details |
|---|---|---|
| baseline | pass | {"utterances": 4, "speech_end_events": 4, "transcripts": 4, "frames_sent": 409, "frames_dropped": 0, "server_frames": 409, "server_gaps": 0, "frame_accounting_ok": true, "ping_rtt_ms": 2.086399793624878} |
| jitter | pass | {"utterances": 4, "speech_end_events": 4, "transcripts": 4, "frames_sent": 409, "frames_dropped": 0, "server_frames": 409, "server_gaps": 0, "frame_accounting_ok": true, "ping_rtt_ms": 2.248600125312805} |
| loss_2pct | pass | {"utterances": 4, "speech_end_events": 4, "transcripts": 4, "frames_sent": 400, "frames_dropped": 9, "server_frames": 400, "server_gaps": 9, "frame_accounting_ok": true, "ping_rtt_ms": 1.145300030708313} |
| malformed | pass | {"malformed_sent": 10, "ignorable_sent": 4, "connection_alive": true, "ping_rtt_ms": 0.8411998748779297, "protocol_errors_counted": 10, "speech_end_after_garbage": 1} |
| reconnect | pass | {"reconnect_to_ready_ms": 3.3, "speech_end_events": 2, "assistant_turns": 2, "health_after": "ready"} |
| concurrent_2 | pass | {"utterances_each": 2, "speech_end_a": 2, "speech_end_b": 2, "max_vad_ms_a": 1.536, "max_vad_ms_b": 1.576} |

## Phase 2 - frame filtering

Timeline 108.0 s, 9 scene changes, 3240 camera frames at 30 fps.

| method | frames sent | uplink KB | VLM calls | recall (<=1.5 s) | staleness median / p95 / max (s) | coverage |
|---|---|---|---|---|---|---|
| adaptive | 375 | 3550.6 | 11 | 9/9 | 0.5 / 0.6 / 0.8 | 0.9653 |
| every_frame_4fps | 432 | 4104.1 | 432 | 9/9 | 0.0 / 0.0 / 0.0 | 1.0 |
| fixed_1fps | 108 | 1023.5 | 108 | 9/9 | 0.0 / 0.0 / 0.0 | 1.0 |
| fixed_0.5fps | 54 | 509.6 | 54 | 9/9 | 0.0 / 0.6 / 1.0 | 0.9907 |
| fixed_0.2fps | 22 | 209.8 | 22 | 5/9 | 1.0 / 3.6 / 4.0 | 0.8611 |

- Reduction: {'camera_to_sent': 0.8843, 'camera_to_vlm': 0.9966, 'vs_every_frame_4fps_vlm': 0.9745}
- Analysis cost: 2.7 ms per frame
- LLM context per turn: {'adaptive_note_text': 38, 'naive_last_10s_at_1fps_images': 640, 'naive_last_10s_at_4fps_images': 2560}
- Captions with ground-truth keywords: 8/11 (caption + colour facts: 8/11); caption time median 1627.2 ms

## Multi-turn context (spoken)

12/15 scenario runs passed; per scenario: {'name': '3/3', 'number': '1/3', 'pronoun': '2/3', 'visual': '3/3', 'control': '3/3'}

