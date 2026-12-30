"""Environment verification, gsplat opacity-reset audit, and CUDA micro-test (M0.P2)."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from d2m.config import D2MConfig, is_ascii_path
from d2m.vram import VRAMTracker, release_cuda_cache, vram_snapshot

M0_SMOKE_VRAM_LIMIT_MB = 1500.0


def _run_cmd(args: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        return proc.returncode, proc.stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        return 1, str(exc)


def check_gsplat_opacity_reset() -> dict[str, Any]:
    """Audit gsplat strategy/default.py for the legacy '&' vs 'and' precedence bug."""
    try:
        import gsplat  # type: ignore
    except ImportError as exc:
        return {"status": "missing", "version": None, "file": None, "detail": str(exc)}

    version = getattr(gsplat, "__version__", "unknown")
    try:
        import gsplat.strategy.default as default_strat  # type: ignore
    except ImportError:
        return {
            "status": "not_applicable",
            "version": version,
            "file": None,
            "detail": "gsplat.strategy.default not present in this version",
        }

    src_path = Path(inspect.getfile(default_strat))
    text = src_path.read_text(encoding="utf-8", errors="replace")
    bug_pattern = "step % self.reset_every == 0 & step > 0"
    patched_pattern = "step % self.reset_every == 0 and step > 0"

    if bug_pattern in text:
        return {
            "status": "bug_present",
            "version": version,
            "file": str(src_path),
            "detail": (
                "Found legacy gsplat precedence bug ('0 & step > 0'). "
                "Re-run scripts\\setup_env.ps1 -PatchGsplatOpacityReset."
            ),
        }
    if patched_pattern in text:
        status = "patched" if "d2m opacity-reset patch" in text or "drone360 patch" in text else "ok"
        return {
            "status": status,
            "version": version,
            "file": str(src_path),
            "detail": "Opacity reset condition uses logical 'and'.",
        }
    return {
        "status": "not_applicable",
        "version": version,
        "file": str(src_path),
        "detail": "Legacy condition pattern not found (API refactored).",
    }


def run_gsplat_smoke_test(limit_mb: float = M0_SMOKE_VRAM_LIMIT_MB) -> dict[str, Any]:
    """Run a synthetic 100-Gaussian forward + backward rasterization test on CUDA."""
    try:
        import torch  # type: ignore
        from gsplat import rasterization  # type: ignore
    except ImportError as exc:
        return {"ok": False, "detail": f"Missing CUDA/gsplat dependency: {exc}", "peak_vram_mb": 0.0}

    if not torch.cuda.is_available():
        return {"ok": False, "detail": "CUDA is not available in PyTorch.", "peak_vram_mb": 0.0}

    device = torch.device("cuda:0")
    release_cuda_cache()

    with VRAMTracker(limit_mb=limit_mb, enforce=False, label="m0-gsplat-smoke") as tracker:
        torch.manual_seed(0)
        n = 100
        means = (torch.randn(n, 3, device=device) * 0.5 + torch.tensor([0.0, 0.0, 3.0], device=device)).requires_grad_(True)
        quats = torch.zeros(n, 4, device=device)
        quats[:, 0] = 1.0
        quats = quats.requires_grad_(True)
        scales = torch.full((n, 3), 0.1, device=device, requires_grad=True)
        opacities = torch.full((n,), 0.8, device=device, requires_grad=True)
        colors = torch.rand(n, 3, device=device, requires_grad=True)

        viewmat = torch.eye(4, device=device).unsqueeze(0)
        K = torch.tensor([[128.0, 0.0, 64.0], [0.0, 128.0, 64.0], [0.0, 0.0, 1.0]], device=device).unsqueeze(0)

        renders, alphas, _meta = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=128,
            height=128,
        )
        loss = (renders ** 2).mean() + (alphas ** 2).mean() * 0.1
        loss.backward()

        grads_finite = all(
            t.grad is not None and bool(torch.isfinite(t.grad).all().item())
            for t in (means, quats, scales, opacities, colors)
        )
        render_finite = bool(torch.isfinite(renders).all().item())
        loss_val = float(loss.detach().item())
        del renders, alphas, _meta, loss, means, quats, scales, opacities, colors, viewmat, K

    release_cuda_cache()
    under_budget = tracker.peak_allocated_mb <= limit_mb
    ok = grads_finite and render_finite and under_budget
    return {
        "ok": ok,
        "loss": round(loss_val, 6),
        "render_finite": render_finite,
        "grads_finite": grads_finite,
        "peak_vram_mb": tracker.peak_allocated_mb,
        "limit_mb": limit_mb,
        "under_budget": under_budget,
        "detail": "ok" if ok else "smoke test failed finite/budget assertion",
    }


def collect_env_report(cfg: D2MConfig | None = None, *, run_smoke: bool = True) -> dict[str, Any]:
    config = cfg or D2MConfig.from_env()
    config.ensure_cache_dirs()

    # Basic write test on cache dir
    probe_file = config.cache_dir / "tmp" / ".write_probe"
    cache_writable = False
    try:
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink(missing_ok=True)
        cache_writable = True
    except OSError:
        cache_writable = False

    torch_info: dict[str, Any] = {"installed": False, "version": None, "cuda_version": None, "cuda_available": False}
    try:
        import torch  # type: ignore

        torch_info = {
            "installed": True,
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
        }
    except ImportError:
        pass

    nvcc_rc, nvcc_out = _run_cmd(["nvcc", "--version"])
    smi_rc, smi_out = _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    ff_rc, ff_out = _run_cmd(["ffmpeg", "-version"])
    fp_rc, fp_out = _run_cmd(["ffprobe", "-version"])

    opacity_audit = check_gsplat_opacity_reset()
    smoke = run_gsplat_smoke_test() if run_smoke else {"ok": True, "skipped": True}
    disk = config.check_disk(min_gb=20.0)
    cache_ascii_clean = is_ascii_path(config.cache_dir, allow_spaces=False, allow_parens=False)

    checks = {
        "cache_ascii_clean": cache_ascii_clean,
        "cache_writable": cache_writable,
        "disk_ok": bool(disk["ok"]),
        "ffmpeg_ok": ff_rc == 0,
        "ffprobe_ok": fp_rc == 0,
        "nvidia_smi_ok": smi_rc == 0,
        "torch_cuda_ok": bool(torch_info["cuda_available"]),
        "gsplat_opacity_reset_ok": opacity_audit["status"] in ("ok", "patched", "not_applicable"),
        "gsplat_smoke_ok": bool(smoke["ok"]),
    }

    # Our own engine and the server's live drawing need these. Without them Spirula trains and the browser draws.
    nvidia_only = {"nvidia_smi_ok", "torch_cuda_ok", "gsplat_opacity_reset_ok", "gsplat_smoke_ok"}
    return {
        "ok": all(passed for name, passed in checks.items() if name not in nvidia_only),
        "nvidia_ok": all(checks[name] for name in nvidia_only),
        "checks": checks,
        "nvidia_only": sorted(nvidia_only),
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
        },
        "os": platform.platform(),
        "paths": {
            "project_root": str(config.project_root),
            "data_dir": str(config.data_dir),
            "data_dir_exists": config.data_dir.exists(),
            "cache_dir": str(config.cache_dir),
            "cache_ascii_clean": cache_ascii_clean,
            "cache_writable": cache_writable,
        },
        "disk": disk,
        "gpu": {
            "nvidia_smi": smi_out if smi_rc == 0 else None,
            "vram_snapshot": vram_snapshot(),
            "nvcc_line": nvcc_out.splitlines()[-1] if nvcc_rc == 0 and nvcc_out else None,
        },
        "tools": {
            "ffmpeg": ff_out.splitlines()[0] if ff_rc == 0 and ff_out else None,
            "ffprobe": fp_out.splitlines()[0] if fp_rc == 0 and fp_out else None,
            "ffmpeg_path": shutil.which("ffmpeg"),
            "ffprobe_path": shutil.which("ffprobe"),
        },
        "torch": torch_info,
        "gsplat_opacity_reset": opacity_audit,
        "gsplat_smoke": smoke,
        "env_vars": {
            "D2M_CACHE_DIR": os.getenv("D2M_CACHE_DIR"),
            "D2M_DATA_DIR": os.getenv("D2M_DATA_DIR"),
        },
    }


def _print_summary(report: dict[str, Any]) -> None:
    print("=== d2m environment check ===")
    print(f"Python  : {report['python']['version']} ({report['python']['executable']})")
    print(f"GPU     : {report['gpu']['nvidia_smi']}")
    print(f"PyTorch : {report['torch']['version']} (CUDA {report['torch']['cuda_version']})")
    print(f"gsplat  : {report['gsplat_opacity_reset']['version']} | opacity_reset={report['gsplat_opacity_reset']['status']}")
    smoke = report["gsplat_smoke"]
    if not smoke.get("skipped"):
        print(f"Smoke   : ok={smoke['ok']} | peak_vram_mb={smoke.get('peak_vram_mb')} / {smoke.get('limit_mb')}")
    print(f"Disk    : {report['disk']['free_gb']} GB free on {report['disk']['probe_path']}")
    print(f"Cache   : {report['paths']['cache_dir']}")
    print("--- Checks ---")
    for name, passed in report["checks"].items():
        tag = "PASS" if passed else "NONE" if name in report["nvidia_only"] else "FAIL"
        print(f"  [{tag}] {name}")
    if report["gsplat_opacity_reset"]["status"] == "bug_present":
        print(f"  NOTE: {report['gsplat_opacity_reset']['detail']}")
    if not report["nvidia_ok"]:
        print("  NOTE: no working NVIDIA setup. Models are trained by Spirula, and scenes are drawn by your browser.")
    print(f"OVERALL : {'PASS' if report['ok'] else 'FAIL'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that this computer has what DroneToMap needs.")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Write JSON report to this path.")
    parser.add_argument("--no-smoke", action="store_true", help="Skip the synthetic gsplat CUDA smoke test.")
    args = parser.parse_args(argv)

    report = collect_env_report(run_smoke=not args.no_smoke)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_summary(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
