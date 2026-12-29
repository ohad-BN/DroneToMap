/**
 * Backpressure-safe WebSocket client for live CUDA foveated rendering
 * (WS /api/viewer/{job_id}/render). Keeps at most 1 frame in flight so rapid
 * mouse drags / timeline scrubbing never queue stale latency.
 */

import { releaseViewerSession, wsUrl } from "../api/client";
import type { ViewerFrameMeta, ViewerRenderRequest } from "../api/types";

export interface ViewerWsCallbacks {
  onOpen?: () => void;
  onFrame: (blob: Blob, meta: ViewerFrameMeta, renderedReq?: ViewerRenderRequest | null) => void;
  onConflict409?: (detail: string) => void;
  onError?: (code: number, detail: string) => void;
  onClose?: () => void;
}

export class ViewerWsClient {
  private readonly jobId: string;
  private readonly callbacks: ViewerWsCallbacks;
  private ws: WebSocket | null = null;
  private inFlight = false;
  private inFlightReq: ViewerRenderRequest | null = null;
  private pendingMeta: ViewerFrameMeta | null = null;
  private queuedRequest: ViewerRenderRequest | null = null;
  private released = false;

  constructor(jobId: string, callbacks: ViewerWsCallbacks) {
    this.jobId = jobId;
    this.callbacks = callbacks;
  }

  connect(): void {
    this.released = false;
    const socket = new WebSocket(
      wsUrl(`/api/viewer/${encodeURIComponent(this.jobId)}/render`)
    );
    socket.binaryType = "blob";
    this.ws = socket;

    socket.onopen = () => {
      this.inFlight = false;
      this.pendingMeta = null;
      this.callbacks.onOpen?.();
      this.flushQueue();
    };

    socket.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        let parsed: Record<string, unknown>;
        try {
          parsed = JSON.parse(ev.data) as Record<string, unknown>;
        } catch {
          return;
        }
        if (parsed.type === "frame") {
          this.pendingMeta = parsed as unknown as ViewerFrameMeta;
        } else if (parsed.type === "error") {
          this.inFlight = false;
          this.pendingMeta = null;
          const code = typeof parsed.code === "number" ? parsed.code : 500;
          const detail = typeof parsed.detail === "string" ? parsed.detail : "Viewer error";
          if (code === 409) {
            this.callbacks.onConflict409?.(detail);
          } else {
            this.callbacks.onError?.(code, detail);
          }
        }
        return;
      }

      const blob =
        ev.data instanceof Blob
          ? ev.data
          : new Blob([ev.data as ArrayBuffer], { type: "image/jpeg" });
      const meta = this.pendingMeta;
      const renderedReq = this.inFlightReq;
      this.pendingMeta = null;
      this.inFlight = false;
      this.inFlightReq = null;

      if (meta) {
        this.callbacks.onFrame(blob, meta, renderedReq);
      }
      this.flushQueue();
    };

    socket.onclose = () => {
      this.inFlight = false;
      this.pendingMeta = null;
      if (this.ws === socket) {
        this.ws = null;
      }
      this.callbacks.onClose?.();
    };

    socket.onerror = () => {
      this.inFlight = false;
    };
  }

  requestFrame(req: ViewerRenderRequest): void {
    if (this.released) return;
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN || this.inFlight) {
      this.queuedRequest = req;
      return;
    }
    this.sendNow(req);
  }

  private sendNow(req: ViewerRenderRequest): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.inFlight = true;
    this.inFlightReq = req;
    this.ws.send(JSON.stringify(req));
  }

  private flushQueue(): void {
    if (this.released || !this.queuedRequest) return;
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN || this.inFlight) return;
    const next = this.queuedRequest;
    this.queuedRequest = null;
    this.sendNow(next);
  }

  release(): void {
    if (this.released) return;
    this.released = true;
    this.queuedRequest = null;
    const socket = this.ws;
    this.ws = null;
    if (socket) {
      try {
        if (socket.readyState === WebSocket.OPEN) {
          socket.send(JSON.stringify({ action: "release" }));
        }
        socket.close();
      } catch {
        // ignore close errors
      }
    }
    void releaseViewerSession(this.jobId).catch(() => {});
  }
}
