// Unit tests for the AudioWorklet processors and the binary protocol encoders (run: npm test).
// The worklet files are evaluated with minimal mocks of the AudioWorkletGlobalScope.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import ts from "typescript";

function loadWorklet(file, rate) {
  const registry = {};
  const posted = [];
  class AudioWorkletProcessor {
    constructor() {
      this.port = { postMessage: (m) => posted.push(m), onmessage: null };
    }
  }
  const src = readFileSync(new URL(`../public/worklets/${file}`, import.meta.url), "utf8");
  const fn = new Function("AudioWorkletProcessor", "registerProcessor", "sampleRate", "currentFrame", src);
  fn(AudioWorkletProcessor, (name, cls) => (registry[name] = cls), rate, 0);
  return { registry, posted };
}

function tone(freq, rate, seconds, amp = 0.5) {
  const n = Math.round(rate * seconds);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = amp * Math.sin((2 * Math.PI * freq * i) / rate);
  return x;
}

function runMic(rate, signal) {
  const { registry, posted } = loadWorklet("mic-processor.js", rate);
  const p = new registry["mic-processor"]();
  for (let i = 0; i + 128 <= signal.length; i += 128) p.process([[signal.subarray(i, i + 128)]]);
  const frames = posted.filter((m) => m.type === "frame").map((m) => new Int16Array(m.pcm));
  const all = new Float32Array(frames.length * 512);
  frames.forEach((f, k) => f.forEach((v, i) => (all[k * 512 + i] = v / 32768)));
  return { frames, all };
}

function goertzel(x, freq, rate) {
  const w = (2 * Math.PI * freq) / rate;
  let s1 = 0, s2 = 0;
  for (const v of x) {
    const s = v + 2 * Math.cos(w) * s1 - s2;
    s2 = s1;
    s1 = s;
  }
  return Math.sqrt(s1 * s1 + s2 * s2 - 2 * Math.cos(w) * s1 * s2) / x.length;
}

test("mic worklet: 48 kHz input -> 16 kHz frames of 512 samples, tone preserved", () => {
  const { frames, all } = runMic(48000, tone(440, 48000, 1.0));
  assert.ok(frames.length >= 30 && frames.length <= 32, `frames=${frames.length}`);   // 1 s = 31.25 frames
  frames.forEach((f) => assert.equal(f.length, 512));
  const body = all.subarray(2000, 14000);
  const at440 = goertzel(body, 440, 16000);
  const at1000 = goertzel(body, 1000, 16000);
  assert.ok(at440 > 0.2, `440 Hz magnitude ${at440}`);
  assert.ok(at1000 < at440 / 50, "energy leaked to other frequencies");
});

test("mic worklet: content above 8 kHz is filtered (no aliasing)", () => {
  // a 12 kHz tone would alias to 4 kHz without the low-pass filter
  const { all } = runMic(48000, tone(12000, 48000, 0.5));
  const alias = goertzel(all.subarray(1000, 7000), 4000, 16000);
  assert.ok(alias < 0.01, `alias magnitude ${alias}`);
});

test("mic worklet: 16 kHz context is a pass-through", () => {
  const sig = tone(300, 16000, 0.2);
  const { all } = runMic(16000, sig);
  for (let i = 0; i < 1000; i++) assert.ok(Math.abs(all[i] - sig[i]) < 1e-3);
});

test("player worklet: plays queued audio, reports start/playing/idle, flush drops the queue", () => {
  const { registry, posted } = loadWorklet("player-processor.js", 48000);
  const p = new registry["player-processor"]();
  const out = () => [[new Float32Array(128)]];
  p.port.onmessage({ data: { type: "push", turn: 7, samples: new Float32Array(1000).fill(0.25) } });
  const o = out();
  p.process([], o);
  assert.equal(o[0][0][0], 0.25);
  assert.ok(posted.some((m) => m.type === "started" && m.turn === 7));
  assert.ok(posted.some((m) => m.type === "playing"));
  p.port.onmessage({ data: { type: "flush" } });
  const fl = posted.find((m) => m.type === "flushed");
  assert.equal(fl.dropped, 1000 - 128);
  const o2 = out();
  p.process([], o2);
  assert.ok(o2[0][0].every((v) => v === 0), "audio continued after flush");
  assert.ok(posted.some((m) => m.type === "idle"));
});

test("protocol encoders produce the backend's wire format", async () => {
  const src = readFileSync(new URL("../src/protocol.ts", import.meta.url), "utf8");
  const js = ts.transpileModule(src, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 } }).outputText;
  const dir = mkdtempSync(join(tmpdir(), "proto-"));
  const f = join(dir, "protocol.mjs");
  writeFileSync(f, js);
  const P = await import("file://" + f.replace(/\\/g, "/"));
  const pcm = new Int16Array([1, -2, 32767, -32768]);
  const a = new DataView(P.encodeAudio(5, 1234.5, pcm.buffer));
  assert.equal(a.getUint8(0), 0x01);
  assert.equal(a.getUint32(1, true), 5);
  assert.equal(a.getFloat64(5, true), 1234.5);
  assert.equal(a.getInt16(13 + 4, true), 32767);
  const v = new DataView(P.encodeVideo(9, 1.5, 448, 336, new Uint8Array([0xff, 0xd8]).buffer));
  assert.equal(v.getUint8(0), 0x02);
  assert.equal(v.getUint16(13, true), 448);
  assert.equal(v.getUint16(15, true), 336);
  assert.equal(v.getUint8(17), 0xff);
  // TTS decode
  const buf = new ArrayBuffer(21 + 4);
  const d = new DataView(buf);
  d.setUint8(0, 0x11); d.setUint32(1, 3, true); d.setUint32(5, 2, true); d.setUint32(9, 22050, true);
  d.setFloat64(13, 99.5, true); d.setInt16(21, -7, true); d.setInt16(23, 300, true);
  const t = P.decodeTts(buf);
  assert.deepEqual([t.turnId, t.seq, t.sampleRate, t.serverTs, t.pcm[0], t.pcm[1]], [3, 2, 22050, 99.5, -7, 300]);
  // write fixtures for the cross-language test (backend decodes what the browser encodes)
  writeFileSync(new URL("./fixtures/audio_frame.bin", import.meta.url), new Uint8Array(P.encodeAudio(5, 1234.5, pcm.buffer)));
  writeFileSync(new URL("./fixtures/video_frame.bin", import.meta.url),
                new Uint8Array(P.encodeVideo(9, 1.5, 448, 336, new Uint8Array([0xff, 0xd8, 0xff, 0xd9]).buffer)));
});
