import { useCallback, useEffect, useRef, useState } from "react";
import { Connection, type ConnState } from "./connection";
import { CameraSender, MicCapture, Player } from "./media";
import { decodeTts, encodeAudio, encodeVideo, type ServerMsg } from "./protocol";
import { LatencyPanel, Transcript, VadMeter, VisionPanel, type BargeRow, type ChatItem, type TurnRow } from "./components/Panels";
import { fmt } from "./stats";

type Ready = Extract<ServerMsg, { type: "ready" }>;
type Keyframe = Extract<ServerMsg, { type: "keyframe" }>;
type Stats = Extract<ServerMsg, { type: "stats" }>;

let uid = 0;
const nextId = () => `m${++uid}`;

export default function App() {
  const [conn, setConn] = useState<ConnState>("connecting");
  const [connDetail, setConnDetail] = useState("");
  const [rtt, setRtt] = useState<number | null>(null);
  const [ready, setReady] = useState<Ready | null>(null);
  const [micOn, setMicOn] = useState(false);
  const [camOn, setCamOn] = useState(false);
  const [muted, setMuted] = useState(false);
  const [error, setError] = useState("");
  const [items, setItems] = useState<ChatItem[]>([]);
  const [partial, setPartial] = useState("");
  const [vad, setVad] = useState({ p: 0, speech: false, barge: false });
  const [micPeak, setMicPeak] = useState(0);
  const [outLevel, setOutLevel] = useState(0);
  const [turns, setTurns] = useState<TurnRow[]>([]);
  const [barges, setBarges] = useState<BargeRow[]>([]);
  const [keyframe, setKeyframe] = useState<Keyframe | null>(null);
  const [caption, setCaption] = useState("");
  const [note, setNote] = useState("");
  const [stats, setStats] = useState<Stats | null>(null);
  const [text, setText] = useState("");

  const connRef = useRef<Connection | null>(null);
  const micRef = useRef<MicCapture | null>(null);
  const camRef = useRef<CameraSender | null>(null);
  const playerRef = useRef<Player | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const audioSeq = useRef(0);
  const pendingTurnStart = useRef<{ t: number; source: "voice" | "text" } | null>(null);
  const turnStartRef = useRef(new Map<number, number>());   // turn -> client reference time
  const ignored = useRef(new Set<number>());
  const idleTimer = useRef<number | null>(null);
  const lastPlayback = useRef<"playing" | "idle">("idle");

  const upsertTurn = useCallback((turnId: number, patch: Partial<TurnRow>) => {
    setTurns((ts) => {
      const i = ts.findIndex((t) => t.turnId === turnId);
      if (i < 0) return [...ts, { turnId, ...patch }].slice(-200);
      const copy = ts.slice();
      copy[i] = { ...copy[i], ...patch };
      return copy;
    });
  }, []);

  const ensurePlayer = useCallback(async () => {
    if (playerRef.current) return playerRef.current;
    const p = new Player({
      onStarted: (turn, at) => {
        const t0 = turnStartRef.current.get(turn);
        if (t0 !== undefined) upsertTurn(turn, { clientTtfab: at - t0 });
      },
      onPlaying: (playing) => {
        // report playback state to the server (it arms barge-in and its echo gate); debounce idle
        if (playing) {
          if (idleTimer.current) window.clearTimeout(idleTimer.current);
          if (lastPlayback.current !== "playing") {
            lastPlayback.current = "playing";
            connRef.current?.send({ type: "playback", state: "playing" });
          }
        } else {
          if (idleTimer.current) window.clearTimeout(idleTimer.current);
          idleTimer.current = window.setTimeout(() => {
            lastPlayback.current = "idle";
            connRef.current?.send({ type: "playback", state: "idle" });
          }, 150);
        }
      },
      onFlushed: () => undefined,
      onLevel: setOutLevel,
    });
    await p.start();
    playerRef.current = p;
    return p;
  }, [upsertTurn]);

  const handleMessage = useCallback((m: ServerMsg) => {
    switch (m.type) {
      case "ready":
        setReady(m);
        camRef.current?.setRate(m.video.fps, m.video.max_side);
        break;
      case "vad":
        setVad({ p: m.p, speech: m.speech, barge: m.barge_mode });
        break;
      case "speech_start":
        setPartial("");
        break;
      case "transcript_partial":
        setPartial(m.text);
        break;
      case "speech_end":
        pendingTurnStart.current = { t: m.last_voiced_client_ms, source: "voice" };
        break;
      case "transcript_final":
        setPartial("");
        break;
      case "assistant_start": {
        const ref = pendingTurnStart.current;
        if (ref) turnStartRef.current.set(m.turn_id, ref.t);
        pendingTurnStart.current = null;
        setItems((xs) => [
          ...xs,
          { id: nextId(), role: "user", text: m.user_text, source: ref?.source ?? "voice" },
          { id: nextId(), role: "assistant", text: "", turnId: m.turn_id },
        ]);
        upsertTurn(m.turn_id, {});
        break;
      }
      case "assistant_delta":
        if (ignored.current.has(m.turn_id)) break;
        setItems((xs) => xs.map((x) => (x.role === "assistant" && x.turnId === m.turn_id ? { ...x, text: x.text + m.delta } : x)));
        break;
      case "assistant_end":
        upsertTurn(m.turn_id, { metrics: m.metrics, speculativeHit: m.speculative_hit, promptTokens: m.prompt_tokens,
                                reusedTokens: m.reused_tokens, interrupted: m.interrupted });
        if (m.interrupted) {
          setItems((xs) => xs.map((x) => (x.role === "assistant" && x.turnId === m.turn_id ? { ...x, interrupted: true } : x)));
        }
        break;
      case "interrupt": {
        // barge-in: stop playback immediately and drop any audio still in flight for this turn
        const t0 = performance.now();
        ignored.current.add(m.turn_id);
        playerRef.current?.flush(m.turn_id);
        connRef.current?.send({ type: "interrupt_ack", turn_id: m.turn_id, flush_ms: performance.now() - t0 });
        setItems((xs) => xs.map((x) => (x.role === "assistant" && x.turnId === m.turn_id ? { ...x, interrupted: true } : x)));
        break;
      }
      case "barge_in":
        setBarges((b) => [...b, { turnId: m.turn_id, onsetToCancel: m.onset_to_cancel_ms, detect: m.detect_ms }].slice(-200));
        break;
      case "video_rate":
        camRef.current?.setRate(m.fps, m.max_side);
        break;
      case "keyframe":
        setKeyframe(m);
        break;
      case "caption":
        setCaption(m.caption);
        setNote(m.note);
        break;
      case "stats":
        setStats(m);
        break;
      case "error":
        setError(m.message);
        break;
      case "reset_done":
        setItems([]);
        setTurns([]);
        setBarges([]);
        break;
    }
  }, [upsertTurn]);

  useEffect(() => {
    const c = new Connection(Connection.defaultUrl(), {
      onState: (s, d) => {
        setConn(s);
        setConnDetail(d ?? "");
        if (s !== "open") setRtt(null);
      },
      onMessage: handleMessage,
      onBinary: (buf) => {
        const ch = decodeTts(buf);
        if (!ch || ignored.current.has(ch.turnId)) return;
        playerRef.current?.push(ch.turnId, ch.pcm, ch.sampleRate);
      },
      onRtt: setRtt,
    });
    connRef.current = c;
    c.open();
    return () => c.close();
  }, [handleMessage]);

  const toggleMic = async () => {
    setError("");
    try {
      if (micOn) {
        await micRef.current?.stop();
        micRef.current = null;
        setMicOn(false);
        return;
      }
      await ensurePlayer();
      const mic = new MicCapture((pcm, peak) => {
        setMicPeak(peak);
        connRef.current?.sendBinary(encodeAudio(++audioSeq.current, performance.now(), pcm));
      });
      await mic.start();
      micRef.current = mic;
      setMicOn(true);
      setMuted(false);
    } catch (e) {
      setError(`Microphone: ${(e as Error).message}`);
    }
  };

  const toggleMute = () => {
    micRef.current?.setEnabled(muted);
    setMuted(!muted);
  };

  const toggleCam = async () => {
    setError("");
    try {
      if (camOn) {
        camRef.current?.stop();
        camRef.current = null;
        setCamOn(false);
        return;
      }
      const cam = new CameraSender(
        (seq, ts, w, h, jpeg) => connRef.current?.sendBinary(encodeVideo(seq, ts, w, h, jpeg)),
        () => (connRef.current?.buffered ?? 0) > 256 * 1024,
      );
      if (ready) cam.setRate(ready.video.fps, ready.video.max_side);
      await cam.start(videoRef.current!);
      camRef.current = cam;
      setCamOn(true);
    } catch (e) {
      setError(`Camera: ${(e as Error).message}`);
    }
  };

  const sendText = async (e: React.FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t) return;
    await ensurePlayer();
    pendingTurnStart.current = { t: performance.now(), source: "text" };
    connRef.current?.send({ type: "text_input", text: t });
    setText("");
  };

  const reset = () => connRef.current?.send({ type: "reset" });

  const models = ready?.models as Record<string, string | number | null> | undefined;
  const statusLabel: Record<ConnState, string> = {
    connecting: "connecting", loading: "server starting", open: "connected", reconnecting: "reconnecting", closed: "disconnected",
  };

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="logo" />
          <div>
            <h1>Iris</h1>
            <span className="sub">real-time multimodal voice agent</span>
          </div>
        </div>
        <div className="status">
          <span className={`dot ${conn}`} />
          <span>{statusLabel[conn]}</span>
          {rtt !== null && <span className="rtt">RTT {fmt(rtt, 1)} ms</span>}
          {stats && <span className="rtt">gaps {stats.audio.gaps} · proto err {stats.protocol_errors}</span>}
        </div>
      </header>
      {connDetail && conn !== "open" && <div className="banner">{connDetail}</div>}
      {error && <div className="banner error" onClick={() => setError("")}>{error}</div>}

      <main>
        <section className="left">
          <div className="panel camera">
            <video ref={videoRef} muted playsInline className={camOn ? "" : "off"} />
            {!camOn && <div className="cam-off">camera off</div>}
            <div className="controls">
              <button className={micOn ? "active" : ""} onClick={toggleMic} disabled={conn !== "open"}>
                {micOn ? "Stop mic" : "Start mic"}
              </button>
              <button onClick={toggleMute} disabled={!micOn}>{muted ? "Unmute" : "Mute"}</button>
              <button className={camOn ? "active" : ""} onClick={toggleCam} disabled={conn !== "open"}>
                {camOn ? "Stop camera" : "Start camera"}
              </button>
              <button onClick={reset} disabled={conn !== "open"}>New conversation</button>
            </div>
            <VadMeter p={vad.p} speech={vad.speech} bargeMode={vad.barge} micPeak={micOn && !muted ? micPeak : 0} outLevel={outLevel} />
          </div>
          <VisionPanel keyframe={keyframe} caption={caption} note={note} stats={stats} />
        </section>

        <section className="center panel">
          <h3>Conversation</h3>
          <Transcript items={items} partial={partial} speaking={vad.speech} />
          <form className="textin" onSubmit={sendText}>
            <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Type a message (the reply is spoken)…"
                   disabled={conn !== "open"} maxLength={500} />
            <button type="submit" disabled={conn !== "open" || !text.trim()}>Send</button>
          </form>
        </section>

        <section className="right">
          <LatencyPanel turns={turns} barges={barges} />
          <div className="panel system">
            <h3>Pipeline</h3>
            {models ? (
              <dl>
                {Object.entries(models).map(([k, v]) => (
                  <div key={k}><dt>{k}</dt><dd>{v === null ? "off" : String(v)}</dd></div>
                ))}
              </dl>
            ) : <p className="hint">waiting for the server…</p>}
            {stats && (
              <p className="hint">
                audio frames {stats.audio.frames} · VAD {fmt(stats.audio.avg_vad_ms, 2)} ms/window · echo-gated {stats.audio.echo_gated} ·
                speculation {stats.speculation.hit} hit / {stats.speculation.miss} miss · uplink {fmt((connRef.current?.bytesUp ?? 0) / 1024)} KB
              </p>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}
