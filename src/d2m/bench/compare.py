"""CLI delta comparator against legacy drone360 e6 baseline (M0.P3.2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from d2m.bench.schema import BenchmarkRecord, load_benchmark
from d2m.vram import HARD_VRAM_LIMIT_MB

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
E6_FIXTURE = FIXTURES_DIR / "e6_reference.json"
WARNINGS_FIXTURE = FIXTURES_DIR / "legacy_warnings.json"


def _diff(cand: float | None, base: float | None) -> float | None:
    if cand is None or base is None:
        return None
    return round(cand - base, 4)


def _speedup(base_s: float, cand_s: float) -> float | None:
    if base_s <= 0.0 or cand_s <= 0.0:
        return None
    return round(base_s / cand_s, 3)


def load_warning_thresholds() -> dict[str, Any]:
    return json.loads(WARNINGS_FIXTURE.read_text(encoding="utf-8"))


def compare_records(
    candidate: BenchmarkRecord,
    baseline: BenchmarkRecord,
    *,
    vram_limit_mb: float = HARD_VRAM_LIMIT_MB,
) -> dict[str, Any]:
    warn_cfg = load_warning_thresholds()["thresholds"]

    deltas = {
        "psnr_onpath_db": _diff(candidate.quality.psnr_onpath_db, baseline.quality.psnr_onpath_db),
        "ssim_onpath": _diff(candidate.quality.ssim_onpath, baseline.quality.ssim_onpath),
        "lpips_onpath": _diff(candidate.quality.lpips_onpath, baseline.quality.lpips_onpath),
        "psnr_offpath_1_4m_db": _diff(
            candidate.quality.psnr_offpath_1_4m_db, baseline.quality.psnr_offpath_1_4m_db
        ),
        "path_closure_horiz_m": _diff(
            candidate.trajectory.path_closure_horiz_m, baseline.trajectory.path_closure_horiz_m
        ),
        "path_closure_vert_m": _diff(
            candidate.trajectory.path_closure_vert_m, baseline.trajectory.path_closure_vert_m
        ),
    }

    speedups = {
        "total_x": _speedup(baseline.stage_times.total_s, candidate.stage_times.total_s),
        "pose_x": _speedup(baseline.stage_times.pose_s, candidate.stage_times.pose_s),
    }

    vram_pass = candidate.peak_vram_mb <= vram_limit_mb
    warnings: list[str] = []

    if not vram_pass:
        warnings.append(
            f"CRITICAL_VRAM: peak_vram_mb={candidate.peak_vram_mb:.2f} exceeds {vram_limit_mb:.2f} MB cap."
        )

    is_open_slice = (
        candidate.slice_start_s is not None and float(candidate.slice_start_s) > 2.0
    )

    dpsnr = deltas["psnr_onpath_db"]
    if dpsnr is not None and not is_open_slice:
        if dpsnr <= warn_cfg["psnr_drop_critical_db"]:
            warnings.append(
                f"CRITICAL_QUALITY_REGRESSION: dPSNR={dpsnr:+.2f} dB is in legacy e10/e14 failure regime "
                f"(e10=-2.84 dB, e14=-3.47 dB)."
            )
        elif dpsnr <= warn_cfg["psnr_drop_warn_db"]:
            warnings.append(f"WARN_QUALITY_DROP: dPSNR={dpsnr:+.2f} dB below baseline.")

    if not is_open_slice:
        for axis_key, label in (
            ("path_closure_horiz_m", "horizontal"),
            ("path_closure_vert_m", "vertical"),
        ):
            val = getattr(candidate.trajectory, axis_key)
            if val is not None:
                if val >= warn_cfg["closure_critical_m"]:
                    warnings.append(
                        f"CRITICAL_DRIFT: {label} closure={val:.2f} m approaches legacy e10/e14 drift "
                        f"(e10=1.90 m, e14=1.30 m)."
                    )
                elif val >= warn_cfg["closure_warn_m"]:
                    warnings.append(f"WARN_DRIFT: {label} closure={val:.2f} m exceeds 0.50 m target.")

    return {
        "candidate_run_id": candidate.run_id,
        "baseline_run_id": baseline.run_id,
        "dataset": candidate.dataset,
        "deltas": deltas,
        "speedups": speedups,
        "vram": {
            "peak_vram_mb": candidate.peak_vram_mb,
            "limit_mb": vram_limit_mb,
            "pass": vram_pass,
        },
        "warnings": warnings,
    }


def _fmt(val: float | None, suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "n/a"
    fmt = f"{val:+.3f}" if signed else f"{val:.3f}"
    return f"{fmt}{suffix}"


def render_markdown(result: dict[str, Any]) -> str:
    d = result["deltas"]
    s = result["speedups"]
    v = result["vram"]
    lines = [
        f"### Benchmark Comparison: `{result['candidate_run_id']}` vs `{result['baseline_run_id']}`",
        "",
        "| Metric | Value / Delta |",
        "|---|---|",
        f"| Total Speedup | {_fmt(s['total_x'], 'x')} |",
        f"| Pose Speedup | {_fmt(s['pose_x'], 'x')} |",
        f"| ΔPSNR (on-path) | {_fmt(d['psnr_onpath_db'], ' dB', signed=True)} |",
        f"| ΔSSIM (on-path) | {_fmt(d['ssim_onpath'], '', signed=True)} |",
        f"| ΔLPIPS (on-path) | {_fmt(d['lpips_onpath'], '', signed=True)} |",
        f"| ΔPSNR (off-path 1–4 m) | {_fmt(d['psnr_offpath_1_4m_db'], ' dB', signed=True)} |",
        f"| ΔClosure (horiz) | {_fmt(d['path_closure_horiz_m'], ' m', signed=True)} |",
        f"| ΔClosure (vert) | {_fmt(d['path_closure_vert_m'], ' m', signed=True)} |",
        f"| Peak VRAM | {v['peak_vram_mb']:.2f} / {v['limit_mb']:.2f} MB ({'PASS' if v['pass'] else 'FAIL'}) |",
    ]
    if result["warnings"]:
        lines.append("")
        lines.append("#### Warnings")
        for w in result["warnings"]:
            lines.append(f"- **{w}**")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare a benchmark.json against e6 or another baseline.")
    parser.add_argument("candidate", type=Path, help="Path to candidate benchmark.json.")
    parser.add_argument("--baseline", default="e6", help="Path to baseline JSON or 'e6' (default).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional output path for comparison JSON.")
    parser.add_argument("--markdown", action="store_true", help="Print markdown summary table.")
    args = parser.parse_args(argv)

    base_path = E6_FIXTURE if args.baseline.lower() == "e6" else Path(args.baseline)
    candidate = load_benchmark(args.candidate)
    baseline = load_benchmark(base_path)
    result = compare_records(candidate, baseline)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    if args.markdown:
        print(render_markdown(result))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
