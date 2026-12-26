import { useCallback, useEffect, useState } from "react";
import { getHealth } from "../api/client";
import type { HealthResponse } from "../api/types";

export interface HealthState {
  health: HealthResponse | null;
  online: boolean;
  loading: boolean;
  refresh: () => Promise<void>;
}

export function useHealth(pollIntervalMs = 5000): HealthState {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [online, setOnline] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);

  const refresh = useCallback(async () => {
    try {
      const data = await getHealth();
      setHealth(data);
      setOnline(true);
    } catch {
      setOnline(false);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const data = await getHealth();
        if (!active) return;
        setHealth(data);
        setOnline(true);
      } catch {
        if (!active) return;
        setOnline(false);
      } finally {
        if (active) setLoading(false);
      }
    };
    void poll();
    const timer = window.setInterval(() => void poll(), pollIntervalMs);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [pollIntervalMs]);

  return { health, online, loading, refresh };
}
