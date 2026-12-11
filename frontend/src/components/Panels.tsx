import { useEffect, useRef } from "react";
import type { ServerMsg, TurnMetricsMsg } from "../protocol";
import { fmt, summarize, type Summary } from "../stats";

export interface ChatItem {
  id: string;
  role: "user" | "assistant";
  text: string;
  turnId?: number;
  interrupted?: boolean;
  partial?: boolean;
  source?: "voice" | "text";
}

export interface TurnRow {
  turnId: number;
  clientTtfab?: number;          // speech end (client clock) -> first audio audible (incl. output latency)
  metrics?: TurnMetricsMsg;
  speculativeHit?: boolean;
  promptTokens?: number;
  reusedTokens?: number;
  interrupted?: boolean;
}

export interface BargeRow { turnId: number; onsetToCancel: number; detect: number; flushMs?: number; droppedMs?: number }

// ---------------------------------------------------------------------------------------------
export function Transcript({ items, partial, speaking }: { items: ChatItem[]; partial: string; speaking: boolean }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [items, partial]);
  return (
    <div className="transcript">
      {items.length === 0 && !partial && (
        <div className="empty">Start the microphone and say something, or type below. Iris can see your camera.</div>
      )}
      {items.map((it) => (
        <div key={it.id} className={`msg ${it.role}${it.interrupted ? " interrupted" : ""}`}>
          <div className="who">{it.role === "user" ? (it.source === "text" ? "You (typed)" : "You") : "Iris"}</div>
          <div className="bubble">
            {it.text || <span className="dots">…</span>}
            {it.interrupted && <span className="tag">interrupted</span>}
          </div>
        </div>
      ))}
      {(partial || speaking) && (
        <div className="msg user partial">
          <div className="who">You (listening)</div>
          <div className="bubble">{partial || <span className="dots">…</span>}</div>
        </div>
      )}
      <div ref={end} />
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
const STAGES: { key: keyof TurnMetricsMsg; label: string; color: string }[] = [
  { key: "endpoint_delay_ms", label: "endpoint (silence)", color: "#64748b" },
  { key: "llm_ttft_ms", label: "LLM first token", color: "#8b5cf6" },
  { key: "first_clause_ms", label: "first clause", color: "#3b82f6" },
  { key: "tts_first_chunk_ms", label: "TTS first chunk", color: "#14b8a6" },
];

function StatLine({ label, s, highlight }: { label: string; s: Summary; highlight?: boolean }) {
  return (
    <tr className={highlight ? "hl" : ""}>
      <td>{label}</td>
      <td>{s.n}</td>
      <td>{fmt(s.mean)}</td>
      <td>{fmt(s.median)}</td>
      <td>{fmt(s.p95)}</td>
      <td>{fmt(s.min)}</td>
      <td>{fmt(s.max)}</td>
    </tr>
  );
}

export function LatencyPanel({ turns, barges }: { turns: TurnRow[]; barges: BargeRow[] }) {
  const last = [...turns].reverse().find((t) => t.metrics && !t.interrupted) ?? turns[turns.length - 1];
  const done = turns.filter((t) => t.metrics);
  const col = (f: (t: TurnRow) => number | null | undefined) =>
    done.map(f).filter((x): x is number => typeof x === "number");
  const m = last?.metrics;
  const total = m?.ttfab_from_speech_end_ms ?? 0;
  return (
    <div className="panel latency">
      <h3>Latency</h3>
      <div className="big">
        <div>
          <span className="k">TTFAB (server)</span>
          <span className={`v ${total && total < 500 ? "good" : total ? "warn" : ""}`}>{fmt(m?.ttfab_from_speech_end_ms)} ms</span>
        </div>
        <div>
          <span className="k">TTFAB (heard)</span>
          <span className="v">{fmt(last?.clientTtfab)} ms</span>
        </div>
        <div>
          <span className="k">endpoint → audio</span>
          <span className="v">{fmt(m?.ttfab_from_endpoint_ms)} ms</span>
        </div>
      </div>
      {m && (
        <div className="bars" title="Stages overlap: the LLM starts speculatively during the end-of-speech silence">
          {STAGES.map((st) => {
            const v = m[st.key] ?? 0;
            return (
              <div key={st.key} className="bar-row">
                <span className="bl">{st.label}</span>
                <span className="bt">
                  <span className="bf" style={{ width: `${Math.min(100, (v / Math.max(total, 500)) * 100)}%`, background: st.color }} />
                </span>
                <span className="bv">{fmt(v)} ms</span>
              </div>
            );
          })}
          <div className="note">
            {last?.speculativeHit ? "speculative start hit" : "no speculation"} · prompt {last?.promptTokens ?? "–"} tok
            ({last?.reusedTokens ?? 0} from KV cache)
          </div>
        </div>
      )}
      <table className="stats">
        <thead>
          <tr><th>ms</th><th>n</th><th>mean</th><th>median</th><th>p95</th><th>min</th><th>max</th></tr>
        </thead>
        <tbody>
          <StatLine label="TTFAB server" s={summarize(col((t) => t.metrics?.ttfab_from_speech_end_ms))} highlight />
          <StatLine label="TTFAB heard" s={summarize(col((t) => t.clientTtfab))} />
          <StatLine label="endpoint→audio" s={summarize(col((t) => t.metrics?.ttfab_from_endpoint_ms))} />
          <StatLine label="LLM TTFT" s={summarize(col((t) => t.metrics?.llm_ttft_ms))} />
          <StatLine label="barge-in cancel" s={summarize(barges.map((b) => b.onsetToCancel))} highlight />
          <StatLine label="playback flush" s={summarize(barges.map((b) => b.flushMs ?? NaN))} />
        </tbody>
      </table>
      <p className="hint">
        TTFAB server: last voiced audio → first TTS frame written to the socket. TTFAB heard: the browser's own
        clock, speech end → first sample at the speaker (includes network, decoding and output latency).
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
export function VisionPanel({ keyframe, caption, note, stats }: {
  keyframe: Extract<ServerMsg, { type: "keyframe" }> | null;
  caption: string;
  note: string;
  stats: Extract<ServerMsg, { type: "stats" }> | null;
}) {
  const v = stats?.video;
  return (
    <div className="panel vision">
      <h3>What Iris sees</h3>
      <div className="kf">
        {keyframe?.thumb ? <img src={`data:image/jpeg;base64,${keyframe.thumb}`} alt="latest keyframe" /> : <div className="kf-empty">no keyframe yet</div>}
        <div className="kf-meta">
          <div className="caption">{caption || "…"}</div>
          {keyframe && (
            <div className="facts">
              keyframe #{keyframe.id} · {keyframe.reason} · score {fmt(keyframe.score, 2)}
              {keyframe.facts?.colors?.length ? ` · ${keyframe.facts.colors.join(", ")} on ${keyframe.facts.background}` : ""}
              {keyframe.facts?.faces ? ` · ${keyframe.facts.faces} face(s)` : ""}
            </div>
          )}
        </div>
      </div>
      {note && <div className="note-box" title="Exactly what the language model receives about the camera">[Camera] {note}</div>}
      {v && (
        <div className="grid4">
          <div><b>{v.frames_in}</b><span>frames in</span></div>
          <div><b>{v.keyframes}</b><span>keyframes</span></div>
          <div><b>{fmt(v.reduction_pct, 1)}%</b><span>filtered out</span></div>
          <div><b>{v.fps}</b><span>fps (adaptive)</span></div>
          <div><b>{v.captions}</b><span>VLM captions</span></div>
          <div><b>{v.captions_inherited}</b><span>inherited</span></div>
          <div><b>{fmt(v.avg_caption_ms)}</b><span>ms / caption</span></div>
          <div><b>{v.kb_in}</b><span>KB uploaded</span></div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
export function VadMeter({ p, speech, bargeMode, micPeak, outLevel }: { p: number; speech: boolean; bargeMode: boolean; micPeak: number; outLevel: number }) {
  return (
    <div className="vad">
      <div className="meter" title="Silero speech probability">
        <span className="lbl">speech</span>
        <span className="track"><span className={`fill ${speech ? "on" : ""}`} style={{ width: `${p * 100}%` }} /></span>
      </div>
      <div className="meter" title="microphone peak level">
        <span className="lbl">mic</span>
        <span className="track"><span className="fill mic" style={{ width: `${Math.min(1, micPeak * 1.5) * 100}%` }} /></span>
      </div>
      <div className="meter" title="assistant output level">
        <span className="lbl">voice</span>
        <span className="track"><span className="fill out" style={{ width: `${Math.min(1, outLevel * 5) * 100}%` }} /></span>
      </div>
      <div className="flags">
        <span className={`pill ${speech ? "on" : ""}`}>{speech ? "user speaking" : "silence"}</span>
        <span className={`pill ${bargeMode ? "warn" : ""}`}>{bargeMode ? "barge-in armed" : "listening"}</span>
      </div>
    </div>
  );
}
