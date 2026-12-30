"""Hardware-aware reconstruction tier specs, RAM/NVMe auto-tuning, and ETA estimation (M10.P2.1)."""
from __future__ import annotations

import ctypes
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from d2m.gs.native_paths import engine_path
from d2m.vram import vram_snapshot

if TYPE_CHECKING:
    from d2m.api.schemas import JobCreateRequest

TierId = Literal["quick", "standard", "ultra", "ultra_plus"]


@dataclass(frozen=True)
class TierSpec:
    """Locked M10 reconstruction preset matching ``docs/archive/milestones/M10_PLAN.md`` Section 2.1."""

    id: TierId
    label: str
    target_gpu: str
    m1_resize: int
    m3_work_res: int
    m4_work_res: int
    iters: int
    max_gaussians: int
    grow_grad2d: float
    refine_every: int
    reset_every: int
    kf_spacing_s: float
    kf_cap: int
    est_120s_min_s: int
    est_120s_max_s: int
    peak_vram_mb_est: float
    est_ram_120s_mb: float
    recommended_default: bool = False
    description: str = ""


TIERS: dict[TierId, TierSpec] = {
    "quick": TierSpec(
        id="quick",
        label="Quick / 6 GB",
        target_gpu="6 GB RTX / low RAM",
        m1_resize=2048,
        m3_work_res=768,
        m4_work_res=768,
        iters=16_000,
        max_gaussians=600_000,
        grow_grad2d=0.00075,
        refine_every=150,
        reset_every=3000,
        kf_spacing_s=1.10,
        kf_cap=110,
        est_120s_min_s=660,
        est_120s_max_s=780,
        peak_vram_mb_est=1500.0,
        est_ram_120s_mb=1800.0,
        description="Fast 768px unstitched single_lens build tuned for 6 GB RTX laptops and tight RAM.",
    ),
    "standard": TierSpec(
        id="standard",
        label="Standard",
        target_gpu="RTX 4070 8 GB",
        m1_resize=2560,
        m3_work_res=1024,
        m4_work_res=1024,
        iters=20_000,
        max_gaussians=900_000,
        grow_grad2d=0.00075,
        refine_every=150,
        reset_every=3000,
        kf_spacing_s=0.92,
        kf_cap=135,
        est_120s_min_s=1140,
        est_120s_max_s=1320,
        peak_vram_mb_est=2500.0,
        est_ram_120s_mb=3800.0,
        recommended_default=False,
        description="Balanced 1024px single_lens overview with clean solar roofs and ~20 min 120s runtime.",
    ),
    "ultra": TierSpec(
        id="ultra",
        label="Ultra Detail",
        target_gpu="8+ GB RTX / desktop",
        m1_resize=3200,
        m3_work_res=1024,
        m4_work_res=1024,
        iters=25_000,
        max_gaussians=1_200_000,
        grow_grad2d=0.00050,
        refine_every=100,
        reset_every=3000,
        kf_spacing_s=0.65,
        kf_cap=190,
        est_120s_min_s=1800,
        est_120s_max_s=2100,
        peak_vram_mb_est=3000.0,
        est_ram_120s_mb=5500.0,
        description="High-density 1.2M GS single_lens build with reset_every=3000 + keep2 floater cleanup.",
    ),
    "ultra_plus": TierSpec(
        id="ultra_plus",
        label="Ultra+",
        target_gpu="8+ GB RTX (>= 16 GB RAM)",
        m1_resize=3200,
        m3_work_res=1024,
        m4_work_res=1536,
        iters=7_500,
        max_gaussians=2_200_000,
        grow_grad2d=0.00025,
        refine_every=100,
        reset_every=3000,
        kf_spacing_s=0.35,
        kf_cap=300,
        est_120s_min_s=3600,
        est_120s_max_s=4800,
        peak_vram_mb_est=4500.0,
        est_ram_120s_mb=7200.0,
        recommended_default=True,
        description="Smart chunked 3DGS + sky-downweight: 1536px hero (<=35s) or 1280px long flights (>35s).",
    ),
}

TIER_ORDER: tuple[TierId, ...] = ("quick", "standard", "ultra", "ultra_plus")


def resolve_ultra_plus_params(slice_duration_s: float) -> dict[str, Any]:
    """Return adaptive chunked ``Ultra+`` hyperparameters for *slice_duration_s*."""
    dur = max(1.0, float(slice_duration_s))
    if dur <= 35.0:
        return {
            "hero_mode": True,
            "work_res": 1536,
            "chunk_length_m": 22.0,
            "overlap_kfs": 4,
            "chunk_max_gaussians": 1_100_000,
            "chunk_iters": 7_500,
            "max_total_gaussians": 2_200_000,
            "grow_grad2d": 0.00025,
            "refine_every": 100,
            "reset_every": 3000,
            "polish_iters": 1_000,
            "importance_sampling": True,
            "strategy": "mcmc",
            "skybox": True,
            "appearance_mode": "bilagrid",
            "merge_mode": "neighbor_dedup",
            "auto_polish_iters": True,
        }
    return {
        "hero_mode": False,
        "work_res": 1280,
        "chunk_length_m": 25.0,
        "overlap_kfs": 4,
        "chunk_max_gaussians": 850_000,
        "chunk_iters": 7_500,
        "max_total_gaussians": 3_200_000,
        "grow_grad2d": 0.00025,
        "refine_every": 100,
        "reset_every": 3000,
        "polish_iters": 1_200,
        "importance_sampling": True,
        "strategy": "mcmc",
        "skybox": True,
        "appearance_mode": "bilagrid",
        "merge_mode": "neighbor_dedup",
        "auto_polish_iters": True,
    }


# Steps and splat limit of the C++/CUDA engine for up to 120 s of flight. "standard" is the measured recipe.
NATIVE_PRESETS: dict[TierId, tuple[int, int]] = {
    "quick": (12_000, 1_000_000),
    "standard": (23_500, 1_500_000),
    "ultra": (23_500, 2_250_000),
    "ultra_plus": (23_500, 3_000_000),
}
NATIVE_MAX_SPLATS = 4_000_000


def resolve_native_params(tier_id: TierId, slice_duration_s: float) -> tuple[int, int]:
    """``(steps, splat limit)`` of the native engine; longer flights have more to learn, so both grow with length."""
    iters, splats = NATIVE_PRESETS[tier_id]
    longer = min(3.0, max(1.0, float(slice_duration_s) / 120.0))
    return int(round(iters * longer, -2)), min(NATIVE_MAX_SPLATS, int(round(splats * longer, -4)))


def resolve_v2_cli_flags(
    tier_id: TierId,
    *,
    engine_version: str = "v2",
    skybox: bool | None = None,
    appearance_mode: str | None = None,
    merge_mode: str | None = None,
    use_chunked: bool = False,
) -> list[str]:
    """Return engine-specific ``d2m-train`` CLI flags (``v2`` MCMC/Skybox/Bilagrid or empty for ``v1``)."""
    if str(engine_version).lower() != "v2":
        return []
    use_sky = True if skybox is None else bool(skybox)
    app_mode = str(appearance_mode) if appearance_mode is not None else (
        "affine" if tier_id == "quick" else "bilagrid"
    )
    flags = [
        "--strategy", "mcmc",
        "--mcmc-noise-lr", "50000",
        "--mcmc-opacity-reg", "0.002",
        "--mcmc-scale-reg", "0.002",
        "--appearance-mode", app_mode,
    ]
    if use_sky:
        flags += ["--skybox", "--skybox-res", "64", "--skybox-lr", "0.01", "--skybox-tv-weight", "0.05"]
    if app_mode == "bilagrid":
        flags += ["--bilagrid-shape", "auto", "--bilagrid-lr", "0.002", "--bilagrid-tv-weight", "10.0", "--bilagrid-anchor-weight", "0.05"]
    if use_chunked:
        m_mode = str(merge_mode) if merge_mode is not None else "neighbor_dedup"
        flags += ["--merge-mode", m_mode, "--voxel-dedup-m", "0.08", "--auto-polish-iters"]
    return flags


def detect_host_ram_mb() -> tuple[float, float]:
    """Return ``(total_mb, avail_mb)`` for host system memory without third-party dependencies."""
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                mib = 1024.0 ** 2
                return round(stat.ullTotalPhys / mib, 1), round(stat.ullAvailPhys / mib, 1)
        except Exception:
            pass

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            total_kb = 0.0
            avail_kb = 0.0
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = float(line.split()[1])
            if total_kb > 0.0:
                return round(total_kb / 1024.0, 1), round(avail_kb / 1024.0, 1)
        except Exception:
            pass

    return 0.0, 0.0


def detect_free_disk_gb(path: Path | str) -> float:
    """Return free disk space in GiB for *path* (walks up to the first existing parent)."""
    p = Path(path)
    try:
        while not p.exists() and p != p.parent:
            p = p.parent
        usage = shutil.disk_usage(p)
        return round(usage.free / (1024.0 ** 3), 2)
    except OSError:
        return 0.0


def recommend_tier(vram_total_mb: float, avail_ram_mb: float) -> TierId:
    """Auto-recommend a safe tier for the detected GPU VRAM and available RAM."""
    if vram_total_mb < 7000.0:
        return "quick"
    if 0.0 < avail_ram_mb < 10_000.0:
        return "quick"
    if avail_ram_mb == 0.0 or avail_ram_mb >= 16_000.0:
        return "ultra_plus"
    return "standard"


def should_use_nvme_cache(est_ram_mb: float, avail_ram_mb: float) -> bool:
    """Trigger NVMe ring-buffer crop cache when RAM footprint exceeds 25% of free RAM."""
    if avail_ram_mb <= 0.0:
        return False
    return float(est_ram_mb) > 0.25 * float(avail_ram_mb)


def estimate_max_train_kfs(tier: TierSpec, slice_duration_s: float) -> int:
    """Compute evenly spaced training keyframe cap for *slice_duration_s*."""
    dur = max(1.0, float(slice_duration_s))
    raw_kfs = int(round(dur / tier.kf_spacing_s))
    return max(35, min(tier.kf_cap, raw_kfs))


def estimate_ram_mb(
    tier: TierSpec,
    slice_duration_s: float,
    *,
    work_res: int | None = None,
) -> float:
    """Estimate RAM needed for preloading 10-crop RGB uint8 views into CPU RAM."""
    eff_res = int(work_res) if work_res is not None else tier.m4_work_res
    kfs = estimate_max_train_kfs(tier, slice_duration_s)
    bytes_total = kfs * 10 * eff_res * eff_res * 3
    return round(bytes_total / (1024.0 ** 2), 1)


def estimate_eta_s(
    tier: TierId | TierSpec,
    slice_duration_s: float,
    *,
    repair_blindspots: bool = False,
) -> dict[str, float]:
    """Return per-stage and total ETA estimates (seconds) calibrated to M9 RTX 4070 runs."""
    spec = TIERS[tier] if isinstance(tier, str) else tier
    dur = max(1.0, float(slice_duration_s))
    dur_scale = dur / 120.0

    # Extract and Rig-BA scale roughly linearly with clip duration (and extract resize).
    resize_factor = (spec.m1_resize / 2560.0) ** 0.7
    extract_s = round(max(15.0, 270.0 * dur_scale * resize_factor), 1)
    depth_s = 0.0
    m3_factor = 0.72 if spec.m3_work_res <= 768 else 1.0
    pose_s = round(max(20.0, 215.0 * dur_scale * m3_factor), 1)

    # M4 train scales primarily with iterations and pixel resolution (GPU-bound).
    if spec.id == "ultra_plus":
        up = resolve_ultra_plus_params(dur)
        # Approximate flight length (~1.7 m/s avg) for chunk count ETA
        est_chunks = max(1, int(round((dur * 1.7) / float(up["chunk_length_m"]))))
        per_chunk_s = 560.0 if up["hero_mode"] else 480.0
        polish_s = 90.0 if up["hero_mode"] else 120.0
        train_s = round(est_chunks * per_chunk_s + polish_s, 1)
    else:
        res_factor = (spec.m4_work_res / 1024.0) ** 1.35
        iter_factor = spec.iters / 20_000.0
        density_factor = 1.15 if spec.id == "ultra" else 1.0
        train_s = round(max(90.0, 994.0 * iter_factor * res_factor * density_factor), 1)

    blindspots_s = 60.0 if repair_blindspots else 0.0
    render_bench_s = 12.0
    total_s = round(extract_s + depth_s + pose_s + train_s + blindspots_s + render_bench_s, 1)

    return {
        "extract_s": extract_s,
        "depth_s": depth_s,
        "pose_s": pose_s,
        "train_s": train_s,
        "blindspots_s": blindspots_s,
        "render_bench_s": render_bench_s,
        "total_s": total_s,
        "min_s": round(total_s * 0.90, 1),
        "max_s": round(total_s * 1.12, 1),
    }


def resolve_job_tier(req: "JobCreateRequest") -> TierSpec:
    """Resolve effective ``TierSpec`` from explicit ``req.tier`` or legacy size fields."""
    if req.tier is not None and req.tier in TIERS:
        return TIERS[req.tier]
    if req.work_res <= 768 and req.max_gaussians <= 650_000:
        return TIERS["quick"]
    if req.work_res > 1024 or req.max_gaussians > 1_000_000:
        return TIERS["ultra"]
    return TIERS["standard"]


def serialize_tier(
    tier: TierSpec,
    *,
    slice_duration_s: float = 120.0,
    avail_ram_mb: float = 0.0,
) -> dict[str, Any]:
    """Serialize a ``TierSpec`` plus dynamic ETA/NVMe metadata for ``GET /api/tiers``."""
    data = asdict(tier)
    est_ram = estimate_ram_mb(
        tier,
        slice_duration_s,
        work_res=(resolve_ultra_plus_params(slice_duration_s)["work_res"] if tier.id == "ultra_plus" else None),
    )
    data["est_ram_mb"] = est_ram
    data["nvme_fallback_recommended"] = should_use_nvme_cache(est_ram, avail_ram_mb)
    data["eta_120s"] = estimate_eta_s(tier, 120.0, repair_blindspots=False)
    data["max_train_kfs_120s"] = estimate_max_train_kfs(tier, 120.0)
    data["chunked"] = tier.id == "ultra_plus"
    data["importance_sampling"] = tier.id == "ultra_plus"
    data["engine_version"] = "v2"
    data["native_iters"], data["native_max_gaussians"] = NATIVE_PRESETS[tier.id]
    data["v2_features"] = ["nvdec", "mcmc", "skybox", "bilagrid" if tier.id != "quick" else "affine"] + (
        ["neighbor_dedup"] if tier.id == "ultra_plus" else []
    )
    if tier.id == "ultra_plus":
        data["hero_params"] = resolve_ultra_plus_params(25.0)
        data["long_params"] = resolve_ultra_plus_params(60.0)
    return data


def engines_payload(ram_total_mb: float) -> dict[str, Any]:
    """Which engines this computer can run, and why not. Without an NVIDIA card only Spirula is offered."""
    from d2m.spirula.hardware import check
    from d2m.spirula.levels import LEVELS

    nvidia, built = bool(vram_snapshot()["cuda_available"]), engine_path().is_file()
    reason = (
        None if nvidia and built
        else "The C++ engine is not built on this computer yet." if nvidia
        else "Needs an NVIDIA graphics card."
    )
    return {
        "nvidia": nvidia,
        "native": {"available": nvidia and built, "reason": reason},
        "spirula": {**check(ram_total_mb / 1024.0).to_dict(), "levels": {name: asdict(level) for name, level in LEVELS.items()}},
    }


def get_tiers_payload(
    *,
    vram_total_mb: float,
    ram_total_mb: float | None = None,
    ram_avail_mb: float | None = None,
    nvme_cache_free_gb: float = 0.0,
) -> dict[str, Any]:
    """Build the JSON payload returned by ``GET /api/tiers``."""
    if ram_total_mb is None or ram_avail_mb is None:
        det_total, det_avail = detect_host_ram_mb()
        ram_total_mb = det_total if ram_total_mb is None else ram_total_mb
        ram_avail_mb = det_avail if ram_avail_mb is None else ram_avail_mb
    rec = recommend_tier(vram_total_mb, ram_avail_mb)
    return {
        "recommended_tier": rec,
        "vram_total_mb": float(vram_total_mb),
        "ram_total_mb": float(ram_total_mb),
        "avail_ram_mb": float(ram_avail_mb),
        "nvme_cache_free_gb": float(nvme_cache_free_gb),
        "native_engine_ready": engine_path().is_file(),
        "engines": engines_payload(ram_total_mb),
        "tiers": [serialize_tier(TIERS[tid], avail_ram_mb=ram_avail_mb) for tid in TIER_ORDER],
    }


def _env_is_ci_or_headless() -> bool:
    return bool(os.environ.get("CI"))
