import { Map as MapIcon } from "lucide-react";
import type { ReflightPlace } from "../api/types";

export interface ReflightPanelProps {
  places: ReflightPlace[];
  mapUrl: string | null;
  onGo: (place: ReflightPlace) => void;
}

function advice(p: ReflightPlace): string {
  const why = p.reason === "barely_filmed" ? "Barely filmed" : "Blurred";
  return p.advice === "closer"
    ? `${why}. Filmed from ${p.filmed_from_m.toFixed(1)} m; from here it is ${p.distance_m.toFixed(1)} m.`
    : `${why}, although filmed from close by. Fly slower here.`;
}

/** Where to fly again. A click shows the weak part as the drone would see it from there. */
export function ReflightPanel({ places, mapUrl, onGo }: ReflightPanelProps) {
  return (
    <section aria-label="Where to fly again" className="glass-panel fixed left-4 top-20 z-30 w-72 rounded-xl p-3 text-xs text-[#f1efe9]">
      <div className="flex items-center justify-between gap-2">
        <h2 className="font-semibold">Where to fly again</h2>
        {mapUrl && (
          <a href={mapUrl} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-[#f2c230] hover:underline">
            <MapIcon className="h-3.5 w-3.5" /> Map
          </a>
        )}
      </div>
      {places.length === 0 ? (
        <p className="mt-2 text-[#cbd5e1]">No weak part can be improved by flying closer.</p>
      ) : (
        <ol className="mt-2 max-h-80 space-y-1 overflow-y-auto">
          {places.map((place, i) => (
            <li key={place.pos.join()}>
              <button type="button" onClick={() => onGo(place)} className="flex w-full gap-2 rounded-lg p-1.5 text-left hover:bg-white/10">
                <span className="mono-num text-[#f2c230]">{i + 1}</span>
                <span>{advice(place)}</span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
