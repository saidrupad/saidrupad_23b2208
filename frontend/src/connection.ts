// WebSocket connection: automatic reconnect with exponential backoff, ping/pong RTT, typed events.
import type { ServerMsg } from "./protocol";

export type ConnState = "connecting" | "loading" | "open" | "reconnecting" | "closed";

export interface ConnectionHandlers {
  onState: (s: ConnState, detail?: string) => void;
  onMessage: (m: ServerMsg) => void;
  onBinary: (b: ArrayBuffer) => void;
  onRtt: (ms: number) => void;
}

export class Connection {
  private ws: WebSocket | null = null;
  private attempt = 0;
  private closedByUser = false;
  private pingTimer: number | null = null;
  private retryTimer: number | null = null;
  bytesUp = 0;

  constructor(private url: string, private h: ConnectionHandlers) {}

  static defaultUrl(): string {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    return `${proto}://${location.host}/ws`;
  }

  open(): void {
    this.closedByUser = false;
    this.h.onState(this.attempt ? "reconnecting" : "connecting");
    const ws = new WebSocket(this.url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    ws.onopen = () => {
      this.h.onState("loading", "waiting for the server to be ready");
      this.send({ type: "hello", client: "web-ui" });
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        const m = JSON.parse(ev.data) as ServerMsg;
        if (m.type === "ready") {
          this.attempt = 0;
          this.h.onState("open");
          this.startPing();
        } else if (m.type === "pong") {
          this.h.onRtt(performance.now() - m.t_client);
        }
        this.h.onMessage(m);
      } else {
        this.h.onBinary(ev.data as ArrayBuffer);
      }
    };
    ws.onclose = (ev) => {
      this.stopPing();
      this.ws = null;
      if (this.closedByUser) {
        this.h.onState("closed");
        return;
      }
      const delay = Math.min(8000, 300 * 2 ** this.attempt) * (0.75 + Math.random() * 0.5);
      this.attempt++;
      this.h.onState("reconnecting", `connection lost (${ev.code}); retrying in ${(delay / 1000).toFixed(1)} s`);
      this.retryTimer = window.setTimeout(() => this.open(), delay);
    };
    ws.onerror = () => {
      /* onclose follows and schedules the retry */
    };
  }

  close(): void {
    this.closedByUser = true;
    if (this.retryTimer) window.clearTimeout(this.retryTimer);
    this.stopPing();
    this.ws?.close();
  }

  get isOpen(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  /** Bytes queued in the socket but not yet sent: used to apply backpressure to video. */
  get buffered(): number {
    return this.ws?.bufferedAmount ?? 0;
  }

  send(obj: object): void {
    if (this.isOpen) this.ws!.send(JSON.stringify(obj));
  }

  sendBinary(buf: ArrayBuffer): void {
    if (this.isOpen) {
      this.ws!.send(buf);
      this.bytesUp += buf.byteLength;
    }
  }

  private startPing(): void {
    this.stopPing();
    const ping = () => this.send({ type: "ping", t_client: performance.now() });
    ping();
    this.pingTimer = window.setInterval(ping, 2000);
  }

  private stopPing(): void {
    if (this.pingTimer) window.clearInterval(this.pingTimer);
    this.pingTimer = null;
  }
}
