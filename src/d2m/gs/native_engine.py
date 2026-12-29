"""Hands single-lens training to the C++/CUDA engine (native/) and reads back its model.

The file layouts must match native/src/train/scene.cpp and Trainer::save in native/src/train/trainer.cpp.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from d2m.gs.init_points import GaussianModel, init_gaussians_from_landmarks
from d2m.gs.single_lens_crops import CROP_LENS_IDS, StreamingSingleLensCropDataset
from d2m.gs.trainer import TrainResult, compute_view_sampling_weights

_VIEW = np.dtype([("keyframe", "<i4"), ("crop", "<i4"), ("lens", "<i4"), ("weight", "<f4")])

# Default length and size of a run, before the polish that follows pruning.
NATIVE_ITERS, NATIVE_MAX_SPLATS = 23_500, 1_500_000


def recipe(iters: int, max_splats: int, polish_iters: int) -> dict[str, Any]:
    """Settings for a run of *iters* steps plus *polish_iters* after pruning.

    Schedules are fractions of the run; everything else keeps the engine's defaults.
    """
    refine_start, refine_stop, refine_every = min(500, iters // 10), int(0.65 * iters), 100
    # Reach the cap two thirds of the way through densification, from roughly 80k landmarks.
    refinements = max(1, int((refine_stop - refine_start) / refine_every * 2 / 3))
    return {
        "iters": iters + polish_iters,
        "max_splats": max_splats,
        "sh_ramp": max(1, iters // 15),
        "half_until": int(0.27 * iters),
        "pose_start": int(0.133 * iters),
        "refine_start": refine_start,
        "refine_stop": refine_stop,
        "refine_every": refine_every,
        "growth": round(max(1.05, (max_splats / 80_000) ** (1.0 / refinements)), 4),
        "prune_at": iters if polish_iters > 0 else 0,
        "support_steps": min(2000, iters // 4),
    }


def engine_path() -> Path:
    """The engine built by native/build.ps1; D2M_NATIVE_BUILD overrides the build directory."""
    return Path(os.environ.get("D2M_NATIVE_BUILD", r"C:\d2m_cache\native_build")) / "bin" / "d2m.exe"


def lens_keys(dataset: StreamingSingleLensCropDataset) -> list[tuple[int, int]]:
    """(keyframe, lens) of every row of per-lens parameters."""
    return sorted({(int(kf), CROP_LENS_IDS[int(cid)]) for kf, cid in dataset.train_views})


def write_scene(
    path: Path | str,
    dataset: StreamingSingleLensCropDataset,
    model: GaussianModel,
    *,
    importance_sampling: bool = True,
    sky_weight: float = 0.25,
) -> None:
    """Write everything but the images, which the engine reads from the dataset's NVMe crop cache."""
    image_dir = dataset._nvme_cache_dir
    if image_dir is None:
        raise ValueError("The native engine reads crops from disk: give the dataset an nvme_cache_dir.")
    keys = lens_keys(dataset)
    row = {k: i for i, k in enumerate(keys)}
    cams = dataset.cameras
    w2c = np.stack([(cams.w2c_top if lens == 0 else cams.w2c_bot)[kf] for kf, lens in keys])

    n = len(dataset.train_views)
    weights = (
        compute_view_sampling_weights(dataset, dataset.train_views, sky_weight=sky_weight)
        if importance_sampling
        else np.full(n, 1.0 / n)
    )
    views = np.empty(n, _VIEW)
    for i, (kf, cid) in enumerate(dataset.train_views):
        views[i] = (kf, cid, row[(int(kf), CROP_LENS_IDS[int(cid)])], weights[i] * n)

    bot = cams.w2c_bot[dataset.train_kf_positions]
    centres = -np.einsum("nji,nj->ni", bot[:, :3, :3], bot[:, :3, 3])
    with torch.no_grad():
        geometry = torch.cat([model.means, model.quats, model.scales, model.opacities[:, None]], 1)
        colour = torch.zeros(len(geometry), 16, 3, device=geometry.device)
        sh = torch.cat([model.sh0, model.shN], 1)
        colour[:, : sh.shape[1]] = sh

    def floats(a: np.ndarray) -> bytes:
        return np.ascontiguousarray(a, dtype="<f4").tobytes()

    def count(v: int) -> bytes:
        return np.int32(v).tobytes()

    dataset.use_half_pixel_centres()
    k = dataset.K
    folder = str(image_dir).replace("\\", "/").encode("mbcs" if os.name == "nt" else "utf-8")
    with open(path, "wb") as f:
        f.write(b"D2MSCN01" + count(dataset.width) + count(dataset.height))
        f.write(floats(np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2], dataset.camera_radius_m])))
        f.write(count(len(dataset._R_crops)) + floats(dataset._R_crops))
        f.write(np.stack(dataset._crop_masks_np).astype(np.uint8).tobytes())
        f.write(count(len(keys)) + floats(np.concatenate([w2c[:, :3, :3].reshape(-1, 9), w2c[:, :3, 3]], 1)))
        f.write(count(n) + views.tobytes())
        f.write(count(len(centres)) + floats(centres))
        f.write(count(len(geometry)) + floats(geometry.cpu().numpy()) + floats(colour.cpu().numpy()))
        f.write(count(len(folder)) + folder)


def read_model(
    path: Path | str, dataset: StreamingSingleLensCropDataset, device: str | torch.device
) -> tuple[GaussianModel, dict[str, Any], dict[str, Any], float, float]:
    """``(model, exposure state, pose state, training seconds, peak GPU MB)``."""
    keys = lens_keys(dataset)
    with open(path, "rb") as f:
        if f.read(8) != b"D2MMDL01":
            raise ValueError(f"{path} is not a model written by this engine version.")
        n, lenses = (int(v) for v in np.fromfile(f, "<i4", 2))
        seconds, memory = (float(v) for v in np.fromfile(f, "<f4", 2))
        geometry = np.fromfile(f, "<f4", n * 11).reshape(n, 11)
        colour = np.fromfile(f, "<f4", n * 48).reshape(n, 16, 3)
        exposure = np.fromfile(f, "<f4", lenses * 12).reshape(lenses, 12)
        pose = np.fromfile(f, "<f4", lenses * 6).reshape(lenses, 6)
    if lenses != len(keys):
        raise ValueError(f"{path} was trained on {lenses} lens images, the dataset has {len(keys)}.")
    g, c = torch.from_numpy(geometry).to(device), torch.from_numpy(colour).to(device)
    index = {k: i for i, k in enumerate(keys)}
    model = GaussianModel(g[:, :3], g[:, 3:7], g[:, 7:10], g[:, 10], c[:, :1], c[:, 1:], sh_degree=3)
    exposure_state = {
        "key_to_idx": dict(index),
        "exp_a": torch.from_numpy(exposure[:, :9].reshape(-1, 3, 3).copy()),
        "exp_b": torch.from_numpy(exposure[:, 9:].copy()),
        "is_single_lens_10": True,
        "camera_model": "pinhole",
    }
    return model, exposure_state, {"key_to_idx": index, "deltas": torch.from_numpy(pose.copy())}, seconds, memory


def train_native(
    dataset: StreamingSingleLensCropDataset,
    out_dir: Path | str,
    settings: dict[str, Any] | None = None,
    *,
    sky_shell_points: int = 2_000,
    importance_sampling: bool = True,
    sky_weight: float = 0.25,
    seed: int = 42,
    device: str | torch.device = "cuda:0",
    on_line: Callable[[str], None] = lambda line: print(f"[native] {line}", flush=True),
) -> TrainResult:
    """Train with the native engine. *settings* are fields of TrainConfig in native/src/train/trainer.h."""
    exe = engine_path()
    if not exe.is_file():
        raise FileNotFoundError(f"Native engine not found at {exe}; build it with native/build.ps1.")
    if dataset.sparse_xyz is None or len(dataset.sparse_xyz) == 0:
        raise ValueError("The native engine starts from landmarks, and the pose solve has none.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = init_gaussians_from_landmarks(
        dataset.sparse_xyz, dataset.sparse_rgb, init_opacity=0.1, sky_shell_points=sky_shell_points,
        scene_scale_m=dataset.camera_radius_m, device="cpu", seed=seed,
    )
    scene, result = out / "native_scene.bin", out / "native_model.bin"
    write_scene(scene, dataset, model, importance_sampling=importance_sampling, sky_weight=sky_weight)
    result.unlink(missing_ok=True)
    command = [str(exe), "train", str(scene), str(result), "--seed", str(seed)]
    for name, value in (settings or {}).items():
        command += [f"--{name}", str(value)]
    tail: list[str] = []
    progress: dict[str, str] = {}
    losses: list[float] = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                tail = [*tail[-9:], line.rstrip()]
                on_line(line.rstrip())
                if line.startswith("progress "):
                    progress = dict(item.split("=", 1) for item in line.split()[1:])
                    losses.append(float(progress["loss"]))
        except BaseException:
            process.kill()
            raise
    if process.returncode != 0:
        raise RuntimeError(f"Native training failed (exit code {process.returncode}):\n" + "\n".join(tail))
    trained, exposure_state, pose_state, seconds, memory = read_model(result, dataset, device)
    scene.unlink()
    result.unlink()
    steps = int(progress["step"].split("/")[1])
    return TrainResult(
        model=trained,
        total_iters=steps,
        stage1_iters=0,
        stage2_iters=steps,
        initial_gaussians=model.num_gaussians,
        final_gaussians=trained.num_gaussians,
        temporal_seeded_gaussians=0,
        opacity_resets_fired=0,
        train_loss_start=losses[0],
        train_loss_end=losses[-1],
        train_psnr_end=0.0,
        train_time_s=round(seconds, 3),
        peak_vram_mb=round(memory, 2),
        exposure_state=exposure_state,
        pose_state=pose_state,
        strategy="mcmc",
        mcmc_relocated_total=int(progress["recycled"]),
    )
