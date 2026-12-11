// Binary wire format shared with backend/app/protocol.py (all little-endian).
//   AUDIO 0x01 | u32 seq | f64 client_ts_ms | PCM16 mono @16 kHz
//   VIDEO 0x02 | u32 seq | f64 client_ts_ms | u16 width | u16 height | JPEG
//   TTS   0x11 | u32 turn_id | u32 chunk_seq | u32 sample_rate | f64 server_ts_ms | PCM16 mono
export const AUDIO = 0x01;
export const VIDEO = 0x02;
export const TTS_AUDIO = 0x11;

export function encodeAudio(seq: number, clientTs: number, pcm: ArrayBuffer): ArrayBuffer {
  const out = new ArrayBuffer(13 + pcm.byteLength);
  const v = new DataView(out);
  v.setUint8(0, AUDIO);
  v.setUint32(1, seq, true);
  v.setFloat64(5, clientTs, true);
  new Uint8Array(out, 13).set(new Uint8Array(pcm));
  return out;
}

export function encodeVideo(seq: number, clientTs: number, w: number, h: number, jpeg: ArrayBuffer): ArrayBuffer {
  const out = new ArrayBuffer(17 + jpeg.byteLength);
  const v = new DataView(out);
  v.setUint8(0, VIDEO);
  v.setUint32(1, seq, true);
  v.setFloat64(5, clientTs, true);
  v.setUint16(13, w, true);
  v.setUint16(15, h, true);
  new Uint8Array(out, 17).set(new Uint8Array(jpeg));
  return out;
}

export interface TtsChunk {
  turnId: number;
  seq: number;
  sampleRate: number;
  serverTs: number;
  pcm: Int16Array;
}

export function decodeTts(buf: ArrayBuffer): TtsChunk | null {
  if (buf.byteLength < 21) return null;
  const v = new DataView(buf);
  if (v.getUint8(0) !== TTS_AUDIO) return null;
  const n = (buf.byteLength - 21) >> 1;
  // copy: the PCM starts at an odd offset, Int16Array views need 2-byte alignment
  const pcm = new Int16Array(n);
  for (let i = 0; i < n; i++) pcm[i] = v.getInt16(21 + 2 * i, true);
  return { turnId: v.getUint32(1, true), seq: v.getUint32(5, true), sampleRate: v.getUint32(9, true),
           serverTs: v.getFloat64(13, true), pcm };
}

// ---- server -> client JSON events (subset used by the UI) -------------------------------------
export interface Summary { n: number; mean?: number; median?: number; p90?: number; p95?: number; min?: number; max?: number; std?: number }

export interface TurnMetricsMsg {
  ttfab_from_speech_end_ms?: number | null;
  ttfab_from_endpoint_ms?: number | null;
  endpoint_delay_ms?: number | null;
  asr_finalize_ms?: number | null;
  llm_ttft_ms?: number | null;
  first_clause_ms?: number | null;
  tts_first_chunk_ms?: number | null;
  pipeline_ms?: number | null;
}

export type ServerMsg =
  | { type: "ready"; session_id: string; tts_sample_rate: number; video: { fps: number; max_side: number; quality: number };
      models: Record<string, unknown>; vad: { start: number; end: number; speculative_ms: number; endpoint_ms: number } }
  | { type: "pong"; t_client: number; t_server: number }
  | { type: "vad"; p: number; speech: boolean; barge_mode: boolean }
  | { type: "speech_start"; barge_in: boolean; onset_client_ms: number }
  | { type: "speech_end"; text: string; last_voiced_client_ms: number; asr_finalize_ms: number }
  | { type: "transcript_partial"; text: string }
  | { type: "transcript_final"; text: string }
  | { type: "assistant_start"; turn_id: number; user_text: string; speculative: boolean }
  | { type: "assistant_delta"; turn_id: number; delta: string }
  | { type: "assistant_end"; turn_id: number; text: string; interrupted: boolean; metrics: TurnMetricsMsg;
      speculative_hit: boolean; prompt_tokens: number; reused_tokens: number; visual_context: string | null;
      stats: Record<string, Summary>; spec: { hit: number; miss: number } }
  | { type: "interrupt"; turn_id: number; reason: string; onset_client_ms: number }
  | { type: "barge_in"; turn_id: number; detect_ms: number; onset_to_cancel_ms: number; task_cancelled_ms: number;
      frames_purged: number; llm_stop_ack_ms: number | null; stats: { onset_to_cancel_ms: Summary } }
  | { type: "video_rate"; fps: number; max_side: number }
  | { type: "keyframe"; id: number; reason: string; score: number; thumb: string; analyze_ms: number;
      facts: { colors: string[]; background: string; faces: number; lighting: string }; caption_inherited: boolean }
  | { type: "caption"; id: number; caption: string; note: string; timing: Record<string, number> }
  | { type: "stats"; audio: { frames: number; gaps: number; windows: number; avg_vad_ms: number; max_vad_ms: number; echo_gated: number };
      video: { frames_in: number; frames_analyzed: number; keyframes: number; keep_ratio: number; reduction_pct: number;
               dropped_slot: number; fps: number; kb_in: number; captions: number; captions_inherited: number; avg_caption_ms: number };
      speculation: { hit: number; miss: number }; bytes_out: number; protocol_errors: number }
  | { type: "error"; message: string }
  | { type: "reset_done" };
