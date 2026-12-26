import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDownToLine, Copy, Search, Terminal } from "lucide-react";
import { useToast } from "./ToastProvider";

export interface LogConsoleProps {
  lines: string[];
  title?: string;
}

export function LogConsole({ lines, title = "Worker Logs" }: LogConsoleProps) {
  const toast = useToast();
  const [filter, setFilter] = useState("");
  const [autoScroll, setAutoScroll] = useState(true);
  const endRef = useRef<HTMLDivElement | null>(null);

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return lines;
    return lines.filter((line) => line.toLowerCase().includes(q));
  }, [lines, filter]);

  useEffect(() => {
    if (autoScroll && endRef.current) {
      endRef.current.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [filtered.length, autoScroll]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(lines.join("\n"));
      toast.push("success", "Logs copied", `${lines.length} lines copied to clipboard.`);
    } catch {
      toast.push("error", "Copy failed", "Clipboard permission denied.");
    }
  };

  return (
    <div className="glass-panel overflow-hidden rounded-2xl">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] px-4 py-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#f1efe9]">
          <Terminal className="h-4 w-4 text-[#f2c230]" />
          {title}
          <span className="mono-num rounded-full bg-white/[0.07] px-2 py-0.5 text-[10px] text-[#9aa0a8]">
            {filtered.length}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#6f7680]" />
            <input
              type="search"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter logs…"
              className="accent-ring w-40 rounded-lg border border-white/10 bg-[#0e1014] py-1 pl-8 pr-2 text-xs text-[#f1efe9] placeholder:text-[#6f7680]"
            />
          </div>
          <button
            type="button"
            onClick={() => setAutoScroll((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
              autoScroll
                ? "border-[#f2c230]/40 bg-[#f2c230]/12 text-[#f2c230]"
                : "border-white/10 bg-white/5 text-[#9aa0a8]"
            }`}
            title="Toggle auto-scroll"
          >
            <ArrowDownToLine className="h-3 w-3" />
            Tail
          </button>
          <button
            type="button"
            onClick={() => void handleCopy()}
            className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2.5 py-1 text-[11px] font-medium text-[#cbd5e1] transition hover:bg-white/10"
            aria-label="Copy logs"
          >
            <Copy className="h-3 w-3" />
            Copy
          </button>
        </div>
      </div>

      <div className="mono-num max-h-80 overflow-y-auto bg-[#0b0d11]/90 p-3 text-xs leading-relaxed">
        {filtered.length === 0 ? (
          <p className="py-8 text-center text-[#6f7680]">
            {lines.length === 0 ? "No log output recorded for this run yet." : "No matching lines."}
          </p>
        ) : (
          filtered.map((line, i) => (
            <div key={i} className="flex gap-3 rounded px-1.5 py-0.5 hover:bg-white/[0.03]">
              <span className="w-7 shrink-0 select-none text-right text-[#4b5563]">{i + 1}</span>
              <span className="break-all text-[#d1d5db]">{line}</span>
            </div>
          ))
        )}
        <div ref={endRef} />
      </div>
    </div>
  );
}
