import React, { useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { motion } from "framer-motion";
import { Activity, Box, Cpu, Database, Lock, WifiOff } from "lucide-react";
import { listJobs } from "../api/client";
import { useHealth } from "../hooks/useHealth";

interface NavItem {
  label: string;
  to: string;
  match: (pathname: string) => boolean;
  icon: React.ComponentType<{ className?: string }>;
}

const DEFAULT_HERO_VIEWER = "/viewer/run-m10_5_hero_0006_25s";

function buildNavItems(viewerHref: string): NavItem[] {
  return [
    {
      label: "Datasets",
      to: "/",
      match: (p) => p === "/",
      icon: Database,
    },
    {
      label: "Jobs",
      to: "/jobs",
      match: (p) => p.startsWith("/jobs"),
      icon: Activity,
    },
    {
      label: "3D Viewer",
      to: viewerHref,
      match: (p) => p.startsWith("/viewer"),
      icon: Box,
    },
  ];
}

function shortGpuName(name: string | null): string {
  if (!name) return "No NVIDIA card";
  return name
    .replace("NVIDIA GeForce ", "")
    .replace(" Laptop GPU", "")
    .trim();
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const location = useLocation();
  const { health, online, loading } = useHealth(5000);
  const [viewerHref, setViewerHref] = useState(DEFAULT_HERO_VIEWER);

  useEffect(() => {
    let active = true;
    void listJobs()
      .then((jobs) => {
        if (!active) return;
        const completed = jobs.filter(
          (j) => !j.mock_mode && j.status === "completed" && Boolean(j.metrics?.scene_path)
        );
        const hero =
          completed.find(
            (j) =>
              j.job_id.includes("m10_5_hero_") ||
              j.metrics?.tier === "ultra_plus" ||
              j.request?.tier === "ultra_plus"
          ) ??
          completed.find(
            (j) => j.job_id.includes("m10_") || j.job_id.includes("m9_p4_")
          ) ??
          completed[0];
        if (hero) setViewerHref(`/viewer/${encodeURIComponent(hero.job_id)}`);
      })
      .catch(() => {
        // Keep default hero link when offline
      });
    return () => {
      active = false;
    };
  }, [location.pathname]);

  const navItems = buildNavItems(viewerHref);

  const vramPct =
    health && health.vram_total_mb > 0
      ? Math.min(100, Math.round((health.vram_allocated_mb / health.vram_total_mb) * 100))
      : 0;
  const gpuLocked = Boolean(health?.active_gpu_owner);

  return (
    <div className="bg-grid-subtle flex min-h-screen flex-col">
      <header className="sticky top-0 z-40 border-b border-white/[0.07] bg-[#0e1014]/75 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
          <Link to="/" className="group flex items-center gap-2.5">
            <motion.div
              whileHover={{ rotate: 12, scale: 1.06 }}
              transition={{ type: "spring", stiffness: 400, damping: 22 }}
              className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#f2c230] text-[#14120c] shadow-[0_0_24px_rgba(242,194,48,0.28)]"
            >
              <Box className="h-5 w-5 stroke-[2.2]" />
            </motion.div>
            <div className="flex items-baseline gap-1.5">
              <span className="font-display text-lg font-bold tracking-tight text-[#f1efe9]">
                DroneToMap
              </span>
              <span className="mono-num rounded-md bg-[#f2c230]/15 px-1.5 py-0.5 text-[11px] font-semibold text-[#f2c230]">
                360
              </span>
            </div>
          </Link>

          <nav
            className="glass-pill hidden items-center gap-1 rounded-full p-1 sm:flex"
            aria-label="Primary navigation"
          >
            {navItems.map((item) => {
              const active = item.match(location.pathname);
              const Icon = item.icon;
              return (
                <Link
                  key={item.to}
                  to={item.to}
                  className={`relative flex items-center gap-2 rounded-full px-4 py-1.5 text-sm font-medium transition-colors ${
                    active ? "text-[#14120c]" : "text-[#9aa0a8] hover:text-[#f1efe9]"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="nav-pill"
                      transition={{ type: "spring", stiffness: 460, damping: 34 }}
                      className="absolute inset-0 rounded-full bg-[#f2c230] shadow-[0_0_18px_rgba(242,194,48,0.3)]"
                    />
                  )}
                  <Icon className="relative z-10 h-4 w-4" />
                  <span className="relative z-10">{item.label}</span>
                </Link>
              );
            })}
          </nav>

          <div className="flex items-center gap-2">
            {online && health ? (
              <div
                className="glass-pill flex items-center gap-2.5 rounded-full px-3.5 py-1.5 text-xs"
                title={health.gpu_name ?? "CPU"}
              >
                <span className="relative flex h-2 w-2">
                  <span
                    className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-75 ${
                      gpuLocked ? "bg-amber-400" : "bg-emerald-400"
                    }`}
                  />
                  <span
                    className={`relative inline-flex h-2 w-2 rounded-full ${
                      gpuLocked ? "bg-amber-400" : "bg-emerald-400"
                    }`}
                  />
                </span>
                <Cpu className="h-3.5 w-3.5 text-[#9aa0a8]" />
                <span className="hidden font-medium text-[#f1efe9] md:inline">
                  {shortGpuName(health.gpu_name)}
                </span>
                {health.vram_total_mb > 0 && (
                  <span className="mono-num text-[#9aa0a8]">
                    {Math.round(health.vram_allocated_mb)}/{Math.round(health.vram_total_mb)} MB
                  </span>
                )}
                {typeof health.ram_avail_mb === "number" && health.ram_avail_mb > 0 && (
                  <span className="mono-num hidden border-l border-white/10 pl-2.5 text-[#9aa0a8] xl:inline">
                    RAM {(health.ram_avail_mb / 1024).toFixed(1)} GB free
                  </span>
                )}
                {health.vram_total_mb > 0 && (
                  <div className="hidden h-1.5 w-12 overflow-hidden rounded-full bg-white/10 lg:block">
                    <motion.div
                      animate={{ width: `${Math.max(3, vramPct)}%` }}
                      transition={{ type: "spring", stiffness: 220, damping: 28 }}
                      className={`h-full rounded-full ${
                        vramPct > 85
                          ? "bg-rose-400"
                          : gpuLocked
                            ? "bg-amber-400"
                            : "bg-emerald-400"
                      }`}
                    />
                  </div>
                )}
                {gpuLocked && (
                  <span
                    className="inline-flex items-center gap-1 rounded-full bg-amber-400/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300"
                    title={`Active GPU owner: ${health.active_gpu_owner}`}
                  >
                    <Lock className="h-2.5 w-2.5" />
                    <span className="hidden xl:inline">{health.active_gpu_owner}</span>
                  </span>
                )}
              </div>
            ) : loading ? (
              <div className="glass-pill h-8 w-36 animate-pulse rounded-full" />
            ) : (
              <div className="glass-pill flex items-center gap-2 rounded-full border-rose-500/30 px-3.5 py-1.5 text-xs text-rose-300">
                <WifiOff className="h-3.5 w-3.5" />
                <span>API Offline</span>
              </div>
            )}
          </div>
        </div>

        {/* Mobile nav */}
        <div className="flex items-center gap-1 border-t border-white/[0.06] px-4 py-2 sm:hidden">
          {navItems.map((item) => {
            const active = item.match(location.pathname);
            const Icon = item.icon;
            return (
              <Link
                key={item.to}
                to={item.to}
                className={`flex flex-1 items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-medium transition ${
                  active ? "bg-[#f2c230] text-[#14120c]" : "text-[#9aa0a8] hover:bg-white/5"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </Link>
            );
          })}
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6 lg:px-8">
        {children}
      </main>

      <footer className="border-t border-white/[0.06] py-4 text-center text-xs text-[#6f7680]">
        DroneToMap 360 Studio · Native Dual-Fisheye 3D Gaussian Splatting ·{" "}
        <span className="mono-num">OpenAPI 3.1</span>
      </footer>
    </div>
  );
}
