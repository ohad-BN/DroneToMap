import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, getJob, getJobLogs, wsUrl } from "../api/client";
import type { JobRecord, JobStreamMessage } from "../api/types";

const TERMINAL_STATUSES = new Set(["completed", "failed", "cancelled"]);

export interface JobStreamState {
  job: JobRecord | null;
  logLines: string[];
  liveVramMb: number | null;
  activeGpuOwner: string | null;
  wsConnected: boolean;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

export function useJobStream(jobId: string | undefined): JobStreamState {
  const [job, setJob] = useState<JobRecord | null>(null);
  const [logLines, setLogLines] = useState<string[]>([]);
  const [liveVramMb, setLiveVramMb] = useState<number | null>(null);
  const [activeGpuOwner, setActiveGpuOwner] = useState<string | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [streamEpoch, setStreamEpoch] = useState(0);
  const wsRef = useRef<WebSocket | null>(null);

  const fetchFull = useCallback(async () => {
    if (!jobId) return;
    try {
      const [rec, logs] = await Promise.all([
        getJob(jobId),
        getJobLogs(jobId, 300).catch(() => ({ job_id: jobId, lines: [] })),
      ]);
      setJob(rec);
      setLogLines(logs.lines);
      setError(null);
      if (!TERMINAL_STATUSES.has(rec.status)) {
        setStreamEpoch((e) => e + 1);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : err instanceof Error ? err.message : "Failed to load job.");
    } finally {
      setLoading(false);
    }
  }, [jobId]);

  useEffect(() => {
    setLoading(true);
    setJob(null);
    setLogLines([]);
    setLiveVramMb(null);
    setError(null);
    void fetchFull();
  }, [fetchFull]);

  useEffect(() => {
    if (!jobId) return;
    let active = true;
    const ws = new WebSocket(wsUrl(`/api/jobs/${encodeURIComponent(jobId)}/stream`));
    wsRef.current = ws;

    ws.onopen = () => {
      if (active) setWsConnected(true);
    };

    ws.onmessage = (ev) => {
      if (!active || typeof ev.data !== "string") return;
      let msg: JobStreamMessage;
      try {
        msg = JSON.parse(ev.data) as JobStreamMessage;
      } catch {
        return;
      }
      if (msg.type === "error") {
        if (msg.detail) setError(msg.detail);
        return;
      }
      if (typeof msg.vram_mb === "number") {
        setLiveVramMb(msg.vram_mb);
      }
      if (msg.active_gpu_owner !== undefined) {
        setActiveGpuOwner(msg.active_gpu_owner);
      }
      setJob((prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          status: msg.status ?? prev.status,
          current_stage: msg.current_stage !== undefined ? msg.current_stage : prev.current_stage,
          progress_pct: typeof msg.progress_pct === "number" ? msg.progress_pct : prev.progress_pct,
          stages: msg.stages ?? prev.stages,
          error: msg.error !== undefined ? msg.error : prev.error,
        };
      });
      if (Array.isArray(msg.log_lines) && msg.log_lines.length > 0) {
        if (msg.type === "snapshot") {
          setLogLines((prev) => (prev.length >= msg.log_lines!.length ? prev : msg.log_lines!));
        } else {
          setLogLines((prev) => [...prev, ...msg.log_lines!].slice(-1500));
        }
      }
      if (msg.type === "terminal") {
        // Hydrate final metrics & timestamps from REST API
        void getJob(jobId)
          .then((fresh) => {
            if (active) setJob(fresh);
          })
          .catch(() => {});
      }
    };

    ws.onclose = () => {
      if (active) setWsConnected(false);
    };
    ws.onerror = () => {
      if (active) setWsConnected(false);
    };

    return () => {
      active = false;
      ws.close();
      if (wsRef.current === ws) wsRef.current = null;
    };
  }, [jobId, streamEpoch]);

  return { job, logLines, liveVramMb, activeGpuOwner, wsConnected, loading, error, refresh: fetchFull };
}
