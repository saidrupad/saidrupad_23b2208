// Microphone capture worklet: mono, resampled to 16 kHz, emitted as Int16 frames of 512 samples (32 ms).
//
// When the AudioContext already runs at 16 kHz (Chrome / Edge / Safari) the browser has resampled the
// microphone and this is a pass-through. Otherwise (Firefox refuses to connect a mic stream to a context
// with a different rate) we low-pass with a windowed-sinc FIR and decimate with linear interpolation.
const OUT_RATE = 16000;
const FRAME = 512;

function designLowpass(cutoff, rate, taps) {
  const h = new Float32Array(taps);
  const fc = cutoff / rate;
  const m = (taps - 1) / 2;
  let sum = 0;
  for (let i = 0; i < taps; i++) {
    const x = i - m;
    const sinc = x === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * x) / (Math.PI * x);
    const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * i) / (taps - 1)) + 0.08 * Math.cos((4 * Math.PI * i) / (taps - 1));
    h[i] = sinc * w;
    sum += h[i];
  }
  for (let i = 0; i < taps; i++) h[i] /= sum;
  return h;
}

class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / OUT_RATE;
    this.passthrough = Math.abs(this.ratio - 1) < 1e-6;
    this.fir = this.passthrough ? null : designLowpass(7000, sampleRate, 63);
    this.hist = new Float32Array(this.fir ? this.fir.length : 0);
    this.histPos = 0;
    this.filtered = [];      // low-passed samples at the input rate not yet consumed
    this.pos = 0;            // fractional read position into `filtered`
    this.out = new Int16Array(FRAME);
    this.outLen = 0;
    this.enabled = true;
    this.port.onmessage = (e) => {
      if (e.data && e.data.type === "enable") this.enabled = !!e.data.value;
    };
  }

  push16k(v) {
    const s = Math.max(-1, Math.min(1, v));
    this.out[this.outLen++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    if (this.outLen === FRAME) {
      const buf = this.out.slice(0).buffer;
      let peak = 0;
      for (let i = 0; i < FRAME; i++) peak = Math.max(peak, Math.abs(this.out[i]));
      this.port.postMessage({ type: "frame", pcm: buf, peak: peak / 32768 }, [buf]);
      this.outLen = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !this.enabled) return true;
    const ch = input[0];
    if (this.passthrough) {
      for (let i = 0; i < ch.length; i++) this.push16k(ch[i]);
      return true;
    }
    const h = this.fir;
    const n = h.length;
    for (let i = 0; i < ch.length; i++) {
      this.hist[this.histPos] = ch[i];
      this.histPos = (this.histPos + 1) % n;
      let acc = 0;
      for (let k = 0; k < n; k++) acc += h[k] * this.hist[(this.histPos + k) % n];
      this.filtered.push(acc);
    }
    while (this.pos + 1 < this.filtered.length) {
      const i0 = Math.floor(this.pos);
      const f = this.pos - i0;
      this.push16k(this.filtered[i0] * (1 - f) + this.filtered[i0 + 1] * f);
      this.pos += this.ratio;
    }
    // never drop more than we hold: pos may point past the buffer end (it waits for future samples)
    const drop = Math.min(Math.floor(this.pos), this.filtered.length);
    if (drop > 0) {
      this.filtered.splice(0, drop);
      this.pos -= drop;
    }
    return true;
  }
}

registerProcessor("mic-processor", MicProcessor);
