# Real-Time Multimodal Voice Agent

A streaming voice assistant that sees through the webcam and talks back. The browser streams microphone audio and camera frames to a FastAPI backend over one WebSocket. The backend runs voice activity detection, streaming speech recognition, keyframe selection with image captioning, an LLM with conversation history, and chunked text-to-speech. It streams audio back in 100 ms chunks and stops when the user talks over it (barge-in).

By default the whole stack runs **locally on the CPU** with no API keys. Cloud LLMs (OpenAI-compatible or Anthropic) can be switched on with environment variables.

| | |
|---|---|
| **GitHub repository** | https://github.com/saidrupad/saidrupad_23b2208 |
| **Demo video** | [demo/demo_video.mp4](demo/demo_video.mp4): a screen recording of the app running locally (camera, voice conversation, latency panel). It is in the submission archive; it is not stored in the GitHub repository. |
| **Technical report** | [docs/Technical_Report.pdf](docs/Technical_Report.pdf): architecture, method, measured results for each phase, limitations, reproduction |
| **Architecture** | [docs/architecture.md](docs/architecture.md) |
| **Benchmark results** | [benchmarks/results/](benchmarks/results/), summarised in [SUMMARY.md](benchmarks/results/SUMMARY.md) |

## Measured results (Intel i5-1235U laptop, CPU only, local models)

All numbers come from `benchmarks/results/*.json`. The report gives the method behind each one.

| measure | result |
|---|---|
| TTFAB, end of user speech → first audio byte (30 runs) | mean 594.5, **median 502.8**, p95 979.9, min 441.7, max 1137.1 ms; **under 500 ms in 14/30 runs** |
| TTFAB, endpoint decision → first audio | median 119.7 ms, p95 564.3 ms; under 500 ms in 25/30 |
| Barge-in, user speech onset → interrupt at client (20 runs) | mean 85.1, median 81.2, p95 123.4, max 131.9 ms; **under 150 ms in 20/20**; 0 stale audio frames |
| Barge-in with -20 dB simulated echo (10 runs) | detected 10/10, under 150 ms in 8/10 (max 163.6 ms); echo-only false interrupts: 1 in 10 turns |
| VAD (Silero, 142 s corpus, 4 noise conditions) | frame F1 0.972; 40/40 utterances; 0 false alarms; 0 premature endpoints |
| Video frame filtering (108 s scripted timeline) | 11 captioner calls vs 432 for every frame at 4 fps (97.5 % fewer); 9/9 scene changes caught |
| Context per turn | camera note of about 38 tokens, vs 640 image tokens for 10 s of frames at 1 fps |
| Transport robustness | 6/6 scenarios (jitter, 2 % loss, malformed input, reconnect, 2 concurrent sessions) |
| Visual-verbal accuracy | 12/16 camera questions answered correctly |
| Multi-turn context (spoken, 5 scenarios × 3) | 12/15 |

**The sub-500 ms TTFAB target is not met consistently on this hardware.** The median is 502.8 ms and fewer than half the runs are under 500 ms. See the report, section 6, for where the time goes, and section 9 for limitations.

## Features

- **Transport:** one WebSocket carries binary audio and video frames with sequence numbers and client timestamps, plus JSON control messages. It has clock sync, a priority outbox (control before audio before events) and auto-reconnect in the UI.
- **Phase 1, VAD:** Silero VAD v5 with hysteresis drives a speculative pause (128 ms) and an endpoint (320 ms). An energy VAD is included as a baseline.
- **Phase 2, vision:** the browser downsamples frames to at most 448 px at 4 fps while active and 1 fps while idle. The server scores each frame for scene change with four cues (perceptual hash, colour histogram, brightness-normalised pixels, and a motion-compensated local cue). It defers blurred frames. Only keyframes go to the SmolVLM-256M captioner, and the LLM gets a short text note of the scene rather than images.
- **Phase 3, pipelined inference:**
  - A streaming zipformer ASR runs with a shadow stream.
  - The response starts speculatively at the pause and is gated on the endpoint transcript.
  - Qwen2.5-0.5B int4 runs in a worker process and reuses its KV prefix.
  - A clause chunker sends a first chunk of 1–3 words, so Piper TTS starts speaking early.
- **Phase 4, barge-in:** user speech during playback sends an interrupt immediately. It cancels LLM decoding and TTS, purges queued audio, and flushes the browser player. An adaptive echo gate ignores the assistant's own voice.
- **UI:** React app with:
  - Webcam preview with keyframe overlay.
  - Microphone control and VAD meter.
  - Transcript and text input.
  - Assistant playback.
  - Connection status and round-trip time.
  - Per-turn latency breakdown with mean, median, p95, min and max.

## Requirements

- Python 3.12, Node.js 20 or newer
- About 2.2 GB of disk for the models, and 8 GB of RAM or more
- A browser with WebSocket and AudioWorklet support (Chrome, Edge or Firefox). Camera and microphone access require `localhost` or HTTPS.

## Quick start

```bash
bash scripts/setup.sh            # Linux / macOS / Git Bash
# or, in PowerShell:
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

The setup script:

1. Creates `.venv`.
2. Installs the dependencies.
3. Downloads the models into `models/`, then converts the LLM to int4 ONNX, which needs the CPU-only torch in `requirements-build.txt`.
4. Generates the benchmark test media.
5. Builds the web UI.

Then start the server:

```bash
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000     # Windows: .venv\Scripts\python
```

Open http://127.0.0.1:8000. Models load in the background in about 20–40 s, and `GET /api/health` reports `"status":"ready"` once they are loaded. Click **Start camera** and **Start mic**, allow access when the browser asks, and speak.

### Manual steps

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -r requirements-build.txt                     # only for the one-time LLM conversion
python scripts/download_models.py
cd frontend && npm ci && npm run build && cd ..
cp .env.example .env                                      # optional; every setting has a default
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

For frontend development with hot reload, run the backend as above and then `cd frontend && npm run dev`. Open http://localhost:5173; Vite proxies `/api` and `/ws` to the backend.

### Docker

```bash
docker compose up --build
```

The Dockerfile has three stages: it builds the UI, downloads and converts the models, and assembles a slim runtime. **It was not built or tested**, because Docker was not available on the development machine. The scripted setup above is the tested path.

## Configuration and credentials

All settings are environment variables, which can also be read from a `.env` file. [.env.example](.env.example) lists every option. No secrets are stored in the code or in the repository. `.env` is git-ignored and excluded from the release archive.

| provider | how to enable |
|---|---|
| local (default) | nothing to set; no network after the model download |
| Anthropic Claude | `LLM_PROVIDER=anthropic`. Run `ant auth login` once (a browser sign-in; no key file), or set `ANTHROPIC_API_KEY`. The model is `ANTHROPIC_MODEL` (default `claude-opus-5-5`). |
| OpenAI-compatible (OpenAI, Groq, OpenRouter, Ollama, vLLM, …) | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` |
| cloud ASR (Whisper-compatible) | `ASR_BACKEND=openai` with the OpenAI-compatible variables above |

The cloud providers are implemented, but **they were not used for any measurement**. All reported numbers use the local stack.

Useful tuning variables:

- `VAD_SPECULATIVE_SILENCE_MS`, `VAD_ENDPOINT_SILENCE_MS`
- `VIDEO_FPS_ACTIVE`, `VIDEO_FPS_IDLE`, `KEYFRAME_CHANGE_THRESHOLD`
- `BARGEIN_ENABLED`, `BARGEIN_ECHO_GATE`
- Thread counts per model: `LLM_THREADS`, `TTS_THREADS`, `CAPTIONER_THREADS`, `ASR_THREADS`

## Tests

```bash
python -m pytest -m "not models and not e2e"   # fast unit + turn-logic tests (no models needed)
python -m pytest                                # everything; model and end-to-end tests need ./models
cd frontend && npm test                         # AudioWorklet resampler/player + protocol encoders (Node)
```

Run `npm test` once before `pytest`. It writes the byte fixtures that the browser encoder produces, which `tests/test_units.py` checks against the Python decoder. Until then that one test is skipped.

| suite | count | what it covers |
|---|---|---|
| `tests/test_units.py` | 28 | <ul><li>protocol encoding, including byte fixtures produced by the browser encoder</li><li>VAD state machine, energy VAD</li><li>clause chunker</li><li>keyframe cues, selector and blur deferral</li><li>rate controller, colour facts</li><li>stats, outbox priority and purge</li></ul> |
| `tests/test_turns.py` | 7 | <ul><li>turn manager with fake models: streaming</li><li>multi-turn history and reset, history bound</li><li>barge-in</li><li>speculative hit and miss</li><li>echo gate</li></ul> |
| `tests/test_models.py` | 5 | the real models: Silero, ASR shadow stream, Piper and its cancellation, SmolVLM caption, LLM worker cancel/rewind and crash recovery |
| `tests/test_e2e.py` | 4 | <ul><li>a real uvicorn server: health and UI</li><li>typed turn</li><li>spoken turn with barge-in</li><li>malformed input</li></ul> |
| `frontend/tests` | 5 | mic resampler accuracy and anti-aliasing, player flush, protocol encoders |

## Benchmarks

```bash
bash scripts/run_benchmarks.sh     # VAD, video, transport, TTFAB, barge-in, multi-turn, then SUMMARY.md
python docs/build_report.py        # rebuild docs/Technical_Report.pdf (pip install -r requirements-docs.txt)
```

Each benchmark can also be run on its own, for example:

- `python -m benchmarks.bench_ttfab --runs 30`
- `python -m benchmarks.bench_bargein --runs 20 --echo-runs 10`
- `python -m benchmarks.bench_video --caption`
- `python -m benchmarks.bench_vad`

The server-backed benchmarks need a server on port 8000 (`bash scripts/restart_server.sh`). Test speech is synthesised with Piper test voices that differ from the assistant's voice. The VAD corpus also includes the LibriSpeech recordings shipped with the ASR model, mixed with white noise, pink noise or non-speech distractors (clicks, a beep, a knock). Test video uses rendered scenes. Both are generated by `benchmarks/gen_test_media.py`.

## Project layout

```
backend/app/
  main.py               FastAPI app: /ws, /api/health, static UI
  config.py             all settings (env vars / .env)
  protocol.py           binary frame format
  audio/vad.py          Silero + energy VAD, speculative/endpoint state machine
  asr/base.py           sherpa-onnx streaming ASR (shadow stream), Whisper-compatible cloud ASR
  llm/                  local onnxruntime-genai worker process, OpenAI-compatible and Anthropic adapters
  tts/                  Piper TTS (sherpa-onnx), clause chunker
  vision/               keyframe selection, SmolVLM captioner, scene memory and colour facts
  pipeline/             session, audio pipeline (VAD, barge-in, echo gate), turn manager, outbox, model hub
frontend/               React + Vite + TypeScript UI, AudioWorklets in public/worklets
benchmarks/             benchmark scripts, test media generator, results/
tests/                  pytest suites
docs/                   architecture, technical report (PDF) and its generator
scripts/                setup, model download, benchmark runner, server restart helper
```

## Limitations (short version; full list in the report)

- **TTFAB:** end-to-end TTFAB is about 500 ms at the median and above it at the tail on a 15 W laptop CPU. The 30-run median was 502.8 ms.
- **Test inputs:** speech and video in the tests are synthetic, and client and server shared one machine, so network delay is near zero.
- **Echo:** echo was simulated, not acoustic.
- **Browser:** no automated test drove a real browser with a real microphone and camera.
- **Model quality:** the small local models (0.5B LLM, 256M captioner) limit answer quality, which shows in visual-verbal accuracy and multi-turn recall.
- **Docker:** the Docker image is untested.
