// Assistant playback worklet: a queue of float chunks (already at the context rate), tagged by turn id.
//
// Messages in:  {type:"push", turn, samples:Float32Array}  {type:"flush"}  {type:"drop_turn", turn}
// Messages out: {type:"started", turn, frame}  first sample of a turn reached the output
//               {type:"playing"} / {type:"idle"}  queue went non-empty / empty (for echo gating)
//               {type:"flushed", dropped}         after a flush (barge-in), with discarded sample count
//               {type:"level", rms}               output level, ~every 50 ms, for the UI meter
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];      // [{turn, data, off}]
    this.playing = false;
    this.startedTurns = new Set();
    this.levelAcc = 0;
    this.levelN = 0;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "push") {
        this.queue.push({ turn: m.turn, data: m.samples, off: 0 });
      } else if (m.type === "flush") {
        let dropped = 0;
        for (const q of this.queue) dropped += q.data.length - q.off;
        this.queue = [];
        this.port.postMessage({ type: "flushed", dropped });
        if (this.playing) {
          this.playing = false;
          this.port.postMessage({ type: "idle" });
        }
      } else if (m.type === "drop_turn") {
        this.queue = this.queue.filter((q) => q.turn !== m.turn);
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const q = this.queue[0];
      if (q.off === 0 && !this.startedTurns.has(q.turn)) {
        this.startedTurns.add(q.turn);
        this.port.postMessage({ type: "started", turn: q.turn, frame: currentFrame + i });
      }
      const n = Math.min(out.length - i, q.data.length - q.off);
      out.set(q.data.subarray(q.off, q.off + n), i);
      i += n;
      q.off += n;
      if (q.off >= q.data.length) this.queue.shift();
    }
    for (let k = i; k < out.length; k++) out[k] = 0;
    for (let k = 1; k < outputs[0].length; k++) outputs[0][k].set(out);
    const active = i > 0;
    if (active !== this.playing) {
      this.playing = active;
      this.port.postMessage({ type: active ? "playing" : "idle" });
    }
    let s = 0;
    for (let k = 0; k < out.length; k++) s += out[k] * out[k];
    this.levelAcc += s;
    this.levelN += out.length;
    if (this.levelN >= sampleRate / 20) {
      this.port.postMessage({ type: "level", rms: Math.sqrt(this.levelAcc / this.levelN) });
      this.levelAcc = 0;
      this.levelN = 0;
    }
    return true;
  }
}

registerProcessor("player-processor", PlayerProcessor);
