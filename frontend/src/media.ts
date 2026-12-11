// Media engines: microphone capture (AudioWorklet -> 16 kHz PCM16 frames), assistant playback
// (AudioWorklet queue with instant flush) and camera capture (canvas downsample -> JPEG).

export class MicCapture {
  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private stream: MediaStream | null = null;
  rate = 0;

  constructor(private onFrame: (pcm: ArrayBuffer, peak: number) => void) {}

  async start(deviceId?: string): Promise<void> {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: deviceId ? { exact: deviceId } : undefined,
        channelCount: 1,
        // browser AEC/NS/AGC: the assistant's own voice must not trigger barge-in
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    // prefer a 16 kHz context (browser-quality resampling); fall back to the native rate
    let ctx: AudioContext;
    let src: MediaStreamAudioSourceNode;
    try {
      ctx = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
      src = ctx.createMediaStreamSource(this.stream);
    } catch {
      ctx = new AudioContext({ latencyHint: "interactive" });
      src = ctx.createMediaStreamSource(this.stream);
    }
    this.ctx = ctx;
    this.rate = ctx.sampleRate;
    await ctx.audioWorklet.addModule("/worklets/mic-processor.js");
    const node = new AudioWorkletNode(ctx, "mic-processor", { numberOfInputs: 1, numberOfOutputs: 0 });
    node.port.onmessage = (e) => {
      if (e.data.type === "frame") this.onFrame(e.data.pcm as ArrayBuffer, e.data.peak as number);
    };
    src.connect(node);
    this.node = node;
  }

  setEnabled(on: boolean): void {
    this.node?.port.postMessage({ type: "enable", value: on });
  }

  async stop(): Promise<void> {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.node?.disconnect();
    await this.ctx?.close();
    this.ctx = null;
    this.node = null;
    this.stream = null;
  }
}

export interface PlayerEvents {
  onStarted: (turn: number, atMs: number) => void;
  onPlaying: (playing: boolean) => void;
  onFlushed: (droppedMs: number, flushMs: number) => void;
  onLevel: (rms: number) => void;
}

export class Player {
  private ctx: AudioContext | null = null;
  private node: AudioWorkletNode | null = null;
  private flushT0 = 0;
  private dropped = new Set<number>();

  constructor(private ev: PlayerEvents) {}

  async start(): Promise<void> {
    if (this.ctx) return;
    const ctx = new AudioContext({ latencyHint: "interactive" });
    await ctx.audioWorklet.addModule("/worklets/player-processor.js");
    const node = new AudioWorkletNode(ctx, "player-processor", { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [1] });
    node.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "started") {
        // convert the context frame to wall-clock time, adding the output latency of the device
        const ahead = (m.frame / ctx.sampleRate - ctx.currentTime) * 1000;
        const lat = ((ctx.outputLatency || 0) + (ctx.baseLatency || 0)) * 1000;
        this.ev.onStarted(m.turn, performance.now() + Math.max(0, ahead) + lat);
      } else if (m.type === "playing" || m.type === "idle") {
        this.ev.onPlaying(m.type === "playing");
      } else if (m.type === "flushed") {
        this.ev.onFlushed((m.dropped / ctx.sampleRate) * 1000, performance.now() - this.flushT0);
      } else if (m.type === "level") {
        this.ev.onLevel(m.rms);
      }
    };
    node.connect(ctx.destination);
    this.ctx = ctx;
    this.node = node;
  }

  get outputLatencyMs(): number {
    return this.ctx ? ((this.ctx.outputLatency || 0) + (this.ctx.baseLatency || 0)) * 1000 : 0;
  }

  /** Queue PCM16 for a turn; resampled (linear) to the context rate. Stale turns are ignored. */
  push(turn: number, pcm: Int16Array, rate: number): void {
    if (!this.ctx || !this.node || this.dropped.has(turn)) return;
    const out = this.ctx.sampleRate;
    const n = Math.floor((pcm.length * out) / rate);
    const f = new Float32Array(n);
    const step = rate / out;
    for (let i = 0; i < n; i++) {
      const x = i * step;
      const i0 = Math.floor(x);
      const i1 = Math.min(i0 + 1, pcm.length - 1);
      const t = x - i0;
      f[i] = ((pcm[i0] * (1 - t) + pcm[i1] * t) / 32768);
    }
    this.node.port.postMessage({ type: "push", turn, samples: f }, [f.buffer]);
  }

  /** Barge-in: drop everything queued now and ignore further audio of this turn. */
  flush(turn?: number): void {
    if (turn !== undefined) this.dropped.add(turn);
    this.flushT0 = performance.now();
    this.node?.port.postMessage({ type: "flush" });
  }

  async stop(): Promise<void> {
    await this.ctx?.close();
    this.ctx = null;
    this.node = null;
  }
}

export class CameraSender {
  private stream: MediaStream | null = null;
  private video: HTMLVideoElement | null = null;
  private canvas = document.createElement("canvas");
  private timer: number | null = null;
  private seq = 0;
  fps = 4;
  maxSide = 448;
  quality = 0.7;
  framesSent = 0;
  framesSkipped = 0;

  constructor(private send: (seq: number, ts: number, w: number, h: number, jpeg: ArrayBuffer) => void,
              private backpressured: () => boolean) {}

  async start(videoEl: HTMLVideoElement, deviceId?: string): Promise<void> {
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { deviceId: deviceId ? { exact: deviceId } : undefined, width: { ideal: 640 }, height: { ideal: 480 },
               frameRate: { ideal: 30 } },
    });
    videoEl.srcObject = this.stream;
    await videoEl.play().catch(() => undefined);
    this.video = videoEl;
    this.schedule();
  }

  setRate(fps: number, maxSide?: number): void {
    this.fps = fps;
    if (maxSide) this.maxSide = maxSide;
    this.schedule();
  }

  private schedule(): void {
    if (this.timer) window.clearInterval(this.timer);
    if (!this.stream) return;
    this.timer = window.setInterval(() => this.capture(), 1000 / Math.max(0.2, this.fps));
  }

  private capture(): void {
    const v = this.video;
    if (!v || v.readyState < 2 || !v.videoWidth) return;
    // latest-wins: if the socket is still busy with older data, skip this frame rather than queue it
    if (this.backpressured()) {
      this.framesSkipped++;
      return;
    }
    const scale = Math.min(1, this.maxSide / Math.max(v.videoWidth, v.videoHeight));
    const w = Math.round(v.videoWidth * scale);
    const h = Math.round(v.videoHeight * scale);
    this.canvas.width = w;
    this.canvas.height = h;
    const g = this.canvas.getContext("2d");
    if (!g) return;
    g.drawImage(v, 0, 0, w, h);
    const ts = performance.now();
    this.canvas.toBlob(async (blob) => {
      if (!blob) return;
      this.send(++this.seq, ts, w, h, await blob.arrayBuffer());
      this.framesSent++;
    }, "image/jpeg", this.quality);
  }

  stop(): void {
    if (this.timer) window.clearInterval(this.timer);
    this.timer = null;
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    if (this.video) this.video.srcObject = null;
  }
}
