# Architecture

Iris is an event-driven streaming pipeline: one FastAPI WebSocket per browser session carries
microphone audio and camera frames up, and control events plus TTS audio down. Ingestion, inference
and rendering are separate asyncio components that communicate through typed events and queues;
heavy model calls run off the event loop (thread pools, or a separate process for the LLM).

```mermaid
flowchart LR
  subgraph Browser["Browser (React + AudioWorklets)"]
    MIC[mic-processor worklet<br/>16 kHz PCM16, 32 ms frames] --> WS
    CAM[Camera canvas<br/>&le;448 px JPEG @ server-set fps] --> WS
    WS((WebSocket /ws)) --> PLAY[player-processor worklet<br/>queue, instant flush]
    WS --> UI[Transcript · latency · vision panels]
  end

  subgraph Server["FastAPI session (asyncio)"]
    R[Reader: binary/JSON demux] --> AP[AudioPipeline<br/>Silero VAD + state machine<br/>echo gate · streaming ASR]
    R --> VP[VisionPipeline<br/>latest-wins slot · analyze<br/>KeyframeSelector · RateController]
    AP -- SpeechStarted/Paused/Ended<br/>PartialTranscript --> BUS{{EventBus}}
    VP -- KeyframeAdded --> SM[SceneMemory<br/>caption + colour/face facts]
    VP -. captions .-> CAP[SmolVLM-256M captioner<br/>thread, yields to LLM]
    CAP --> SM
    BUS --> TM[TurnManager<br/>speculative ResponseTask<br/>history · barge-in]
    SM -- "[Camera] note" --> TM
    TM -- prompt --> LLM[LLM provider<br/>local worker process / cloud]
    LLM -- token stream --> CH[SpeechChunker] --> TTS[Piper TTS thread] --> OB
    TM -- control/events --> OB[Priority Outbox<br/>control > audio > events]
  end
  OB --> WS
```

## Components

| Layer | Module | Responsibility |
|---|---|---|
| Transport | `backend/app/protocol.py`, `pipeline/session.py`, `pipeline/outbox.py` | Binary frames with sequence numbers and client timestamps; JSON control messages; a priority outbox so an `interrupt` is never queued behind audio, and queued audio of a cancelled turn can be purged. Malformed input is counted and dropped, never fatal. |
| Audio ingestion (Phase 1) | `audio/vad.py`, `pipeline/audio_pipeline.py`, `asr/base.py` | 512-sample windows → Silero VAD v5 → hysteresis state machine with two-stage endpointing (speculative pause 128 ms, confirmed endpoint 320 ms). Streaming zipformer ASR runs during speech on a dedicated thread; a shadow stream produces a final-quality transcript at the pause. While the assistant talks, an adaptive double-talk detector gates echo. |
| Visual buffering (Phase 2) | `vision/keyframes.py`, `vision/scene.py`, `vision/captioner.py`, `pipeline/vision_pipeline.py` | Client downsamples (≤448 px, 1-4 fps chosen by the server). Server keeps only the latest frame, analyses it in ~1 ms (thumbnails, dHash, HSV histogram, sharpness), and emits a keyframe only on semantic change (global cues + motion-compensated local cue), deferring blurry frames. Only keyframes are captioned; the LLM receives a ~40-token text note, never raw frames (cloud vision models additionally get the newest keyframe JPEG). |
| Inference (Phase 3) | `pipeline/turn_manager.py`, `llm/*`, `tts/*` | At the speculative pause a `ResponseTask` starts LLM → clause chunker → TTS immediately, holding its output behind a gate. At the endpoint the gate opens if the final transcript matches, otherwise the task is cancelled and restarted. The local LLM runs in its own process (onnxruntime-genai holds the GIL) with KV-prefix reuse and preemptible incremental prefill of the camera note and partial transcript while the user is still talking. The first TTS chunk is 1-4 words; audio leaves in 100 ms frames. |
| Barge-in (Phase 4) | `TurnManager.interrupt`, `player-processor.js` | A VAD start while the assistant is audible → `interrupt` control message first (highest priority), then cancel the LLM stream (worker acknowledges via a shared counter), cancel TTS, purge queued frames. The browser flushes its playback queue on receipt and ignores late frames of that turn. The conversation history records only what was actually spoken, plus "...". |
| Rendering | `frontend/src/*` | Mic and playback in AudioWorklets (no main-thread jitter), camera capture with backpressure, transcript, latency breakdown, vision and pipeline panels. |

## Event flow for one spoken turn

1. `SpeechStarted` (96 ms of speech): prefill of the camera note starts in the LLM worker; the camera is boosted to 4 fps and a fresh caption is requested.
2. `PartialTranscript` (streaming ASR): throttled incremental prefill (≥400 ms apart, 32-token chunks that a generate request can preempt).
3. `SpeechPaused` (128 ms silence): shadow ASR finalises → speculative `ResponseTask` (LLM + TTS run, output gated).
4. `SpeechEnded` (320 ms silence): primary ASR final; same text → release (first audio typically leaves within ~50-150 ms); different → cancel and restart.
5. TTS frames stream out as clauses are synthesised; `assistant_end` carries the per-turn latency breakdown.

## Concurrency model

- One asyncio loop per process; per-session tasks: reader, outbox writer, event-bus consumers, vision analysis loop, caption loop, stats loop.
- Blocking work in executors: ASR (1 thread, ordered), TTS (1 thread), captioner (1 thread, 2 ORT threads), frame analysis (shared pool).
- The local LLM is a separate **process** reached over a pipe; prompts, deltas and cancel signals are messages/shared values, so the event loop is never stalled by the model. A crashed worker is restarted on the next request.
- CPU budget on a 10-core laptop: LLM 4 threads, TTS 2, captioner 2, ASR 1, VAD 1; ONNX Runtime spinning disabled so pools do not steal cycles from each other. The captioner pauses while the LLM is generating.

## Provider abstraction

`LLMProvider.stream(prompt, cancel, stats)` is implemented by the local ONNX worker, an OpenAI-compatible SSE client (OpenAI, Groq, Gemini, OpenRouter, Ollama, vLLM, LM Studio) and the Anthropic SDK. `ASR_BACKEND=openai` swaps in a Whisper-compatible endpoint (batch, so no speculative transcript). Everything is selected by environment variables; nothing requires a key in the default configuration.
