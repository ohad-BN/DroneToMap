"""Diagnostic markdown report & matplotlib plot generator for osv-extract (M1.P5.2)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from d2m.osv.schema import OSVManifest


def generate_diagnostic_plots(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    gyro_thresh_deg_s: float = 120.0,
) -> list[str]:
    """Generate path XY, vertical height profile, and Gyro Veto histogram PNGs.

    Gracefully returns an empty list if ``matplotlib`` is not installed.
    """
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        return []

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    pos_rows = [r for r in rows if r.get("east_m") is not None and r.get("north_m") is not None]
    if pos_rows:
        east = np.array([float(r["east_m"]) for r in pos_rows])
        north = np.array([float(r["north_m"]) for r in pos_rows])
        up = np.array([float(r["up_m"]) for r in pos_rows])
        t_s = np.array([float(r["t_s"]) for r in pos_rows])
        sel = np.array([bool(r.get("keyframe_selected")) for r in pos_rows])

        # 1. Flight path XY (ENU)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(east, north, color="#3a7bd5", lw=1.5, label="Drone path (ENU)")
        if np.any(sel):
            ax.scatter(east[sel], north[sel], color="#f2c230", s=16, zorder=4, label="Selected keyframes")
        ax.scatter([east[0]], [north[0]], color="#2ecc71", s=60, zorder=5, label="Start")
        ax.scatter([east[-1]], [north[-1]], color="#e74c3c", s=60, zorder=5, label="End")
        ax.set_xlabel("East [m]")
        ax.set_ylabel("North [m]")
        ax.set_title("Drone Flight Path (ENU, raw .OSV telemetry)")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        p1 = plots_dir / "path_xy.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=120)
        plt.close(fig)
        saved.append("plots/path_xy.png")

        # 2. Height profile
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t_s, up - up[0], color="#e67e22", lw=1.5, label="Relative height (telemetry)")
        ax.axhline(0.0, color="#888888", ls="--", lw=1.0)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Relative Up [m]")
        ax.set_title("Relative Telemetry Height Profile (watch for indoor step drift)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        p2 = plots_dir / "height_profile.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=120)
        plt.close(fig)
        saved.append("plots/height_profile.png")

    # 3. Gyro Veto histogram
    omegas = np.array([float(r.get("omega_p95_deg_s") or 0.0) for r in rows])
    if len(omegas) > 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(omegas, bins=40, color="#34495e", alpha=0.85, edgecolor="white")
        ax.axvline(gyro_thresh_deg_s, color="#e74c3c", ls="--", lw=2.0, label=f"Gyro Veto ({gyro_thresh_deg_s:.0f} deg/s)")
        ax.set_xlabel("Per-frame p95 Angular Velocity [deg/s]")
        ax.set_ylabel("Frame Count")
        ax.set_title("High-Rate IMU Angular Velocity Distribution")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        p3 = plots_dir / "gyro_histogram.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=120)
        plt.close(fig)
        saved.append("plots/gyro_histogram.png")

    return saved


def write_inspection_report(
    manifest: OSVManifest,
    kf_stats: dict[str, Any],
    gyro_stats: dict[str, Any],
    out_dir: Path,
    *,
    elapsed_s: float,
    plot_paths: list[str],
) -> Path:
    """Write human- & agent-readable ``inspection_report.md``."""
    lines = [
        "# OSV Extraction & Inspection Report",
        "",
        f"* **Source Files:** {', '.join(f'`{s.file_name}`' for s in manifest.source_files)}",
        f"* **Coordinate Frame:** `{manifest.coords.frame}` ({manifest.coords.handedness}-handed, `neu_to_enu_applied={manifest.coords.neu_to_enu_applied}`)",
        f"* **Streams:** front=`{manifest.streams.front_video_idx}`, rear=`{manifest.streams.rear_video_idx}`, cam_meta=`{manifest.streams.cam_meta_idx}`, secondary_meta=`{manifest.streams.cam_meta_secondary_idx}`, camd=`{manifest.streams.cam_camd_idx}`",
        f"* **High-Rate IMU Rate:** `{manifest.imu_est_rate_hz}` Hz",
        f"* **Slice Window:** `{manifest.slice_start_s}` s – `{manifest.slice_end_s}` s",
        f"* **Raw Frames (window):** `{kf_stats['window_raw_frames']}`",
        f"* **Gyro Vetoed (window):** `{kf_stats['window_vetoed_count']}` (`{kf_stats['window_veto_pct']}%`) @ `{gyro_stats['gyro_thresh_deg_s']} deg/s`",
        f"* **Selected Keyframes:** **`{manifest.selected_count}`** (`{kf_stats['effective_fps']}` fps effective)",
        f"* **Keyframe Triggers:** `{kf_stats['triggers']}`",
        f"* **Wall Time:** `{elapsed_s:.2f} s` | **Peak VRAM:** `0.0 MB` (CPU/FFmpeg only)",
        "",
        "## Height-Drift Check",
        f"* Start→End Horizontal: `{manifest.height_drift.start_end_horiz_m} m`",
        f"* Start→End Vertical: `{manifest.height_drift.start_end_vert_m} m`",
        f"* Max |vz|: `{manifest.height_drift.max_abs_vert_vel_m_s} m/s`",
        f"* Likely Indoor Drift: **`{manifest.height_drift.likely_indoor_drift}`**",
    ]
    if manifest.height_drift.warning:
        lines.append(f"* **Warning:** {manifest.height_drift.warning}")
    if gyro_stats.get("warning"):
        lines.append(f"* **Gyro Warning:** {gyro_stats['warning']}")
    if plot_paths:
        lines.extend(["", "## Diagnostic Plots"])
        for p in plot_paths:
            lines.append(f"* `{p}`")

    out_path = out_dir / "inspection_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
