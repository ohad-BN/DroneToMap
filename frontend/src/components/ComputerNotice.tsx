import { useEffect, useState } from "react";
import { getTiers } from "../api/client";
import type { EnginesInfo } from "../api/types";
import { NO_NVIDIA } from "./EnginePicker";

/** Tells the user up front when this computer cannot train, trains slowly, or has only one of the engines. */
export function ComputerNotice() {
  const [engines, setEngines] = useState<EnginesInfo | null>(null);
  useEffect(() => {
    const ctrl = new AbortController();
    getTiers(ctrl.signal)
      .then((res) => setEngines(res.engines ?? null))
      .catch(() => {
        // The job form asks again
      });
    return () => ctrl.abort();
  }, []);
  if (!engines || engines.native.available) return null;
  const { level, message } = engines.spirula;
  if (level !== "unsupported" && level !== "slow") {
    if (engines.nvidia) return null;
    return (
      <p role="status" className="rounded-2xl border border-sky-400/25 bg-sky-500/10 px-5 py-3 text-xs text-sky-100">
        {NO_NVIDIA}
      </p>
    );
  }
  const blocked = level === "unsupported";
  return (
    <div
      role="alert"
      className={`rounded-2xl border px-5 py-4 text-sm ${
        blocked ? "border-rose-400/35 bg-rose-500/10 text-rose-100" : "border-amber-400/35 bg-amber-500/10 text-amber-100"
      }`}
    >
      <p className="font-semibold">
        {blocked ? "This computer cannot train new models" : "This computer can train models, but slowly"}
      </p>
      <p className="mt-1 text-xs">
        {!blocked && !engines.nvidia && `${NO_NVIDIA} `}
        {message}{" "}
        {blocked &&
          "Finished scenes can still be opened and flown here with the Minimap, Crash Counter, Occluded Hitboxes, and 3D Hologram. "}
        The minimum requirements are in the README.
      </p>
    </div>
  );
}
