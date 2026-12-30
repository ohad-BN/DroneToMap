"""Frozen fp16 streaming Depth Anything V2 runner & depth manifest schema (M2.P1.2)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from d2m.config import default_cache_dir
from d2m.osv.schema import load_manifest
from d2m.vram import VRAMTracker, release_cuda_cache

MODEL_IDS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
}
M2_DEPTH_VRAM_LIMIT_MB = 2500.0


class DepthKeyframeEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_idx: int = Field(ge=0)
    t_s: float = Field(ge=0.0)
    front_rgb_path: str | None = None
    rear_rgb_path: str | None = None
    front_depth_path: str | None = None
    rear_depth_path: str | None = None
    front_median_rel: float | None = None
    rear_median_rel: float | None = None


class DepthManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    source_manifest: str
    model_id: str
    work_res: int = Field(gt=0)
    dtype: str = "float16"
    sign_convention: str = "near=small_d_rel, far=large_d_rel (d_rel = 1 / max(disp_norm, eps))"
    depth_s: float = Field(ge=0.0)
    peak_vram_mb: float = Field(ge=0.0)
    entries: list[DepthKeyframeEntry] = Field(default_factory=list)


def disparity_to_rel_depth(
    disparity: np.ndarray,
    *,
    eps: float = 1e-3,
    max_rel_depth: float = 50.0,
) -> np.ndarray:
    """Convert Depth Anything V2 relative inverse depth (higher = closer) to positive relative depth.

    Output convention: **near = small d_rel**, **far = large d_rel**.
    Normalizes disparity by its positive maximum so outputs are numerically well-scaled.
    """
    disp = np.asarray(disparity, dtype=np.float32)
    disp = np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0)
    disp = np.maximum(disp, 0.0)
    dmax = float(np.max(disp))
    if dmax <= eps:
        return np.full(disp.shape, max_rel_depth, dtype=np.float32)
    disp_norm = disp / dmax
    d_rel = 1.0 / np.maximum(disp_norm, eps)
    return np.clip(d_rel, 1.0, max_rel_depth).astype(np.float32)


def save_depth_npz(depth_rel: np.ndarray, out_path: Path, *, model_id: str = "") -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        depth_rel=np.asarray(depth_rel, dtype=np.float16),
        model_id=np.asarray([model_id]),
    )
    return out_path


def load_depth_npz(path: Path | str) -> np.ndarray:
    data = np.load(path)
    return data["depth_rel"].astype(np.float32)


def load_depth_manifest(path: Path | str) -> DepthManifest:
    return DepthManifest.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def save_depth_manifest(dm: DepthManifest, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dm.model_dump(), indent=2, allow_nan=False), encoding="utf-8")
    return out


class DepthAnythingV2Runner:
    """Frozen fp16 Depth Anything V2 inference wrapper with explicit CUDA cleanup."""

    def __init__(
        self,
        model_key: str = "small",
        *,
        device: str = "cuda:0",
        hf_cache_dir: Path | None = None,
    ) -> None:
        self.model_id = MODEL_IDS.get(model_key, model_key)
        self.device = device
        self.hf_cache_dir = hf_cache_dir or default_cache_dir() / "hf_cache"
        self._processor: Any = None
        self._model: Any = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # type: ignore

        self.hf_cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(self.hf_cache_dir))

        self._processor = AutoImageProcessor.from_pretrained(self.model_id, cache_dir=str(self.hf_cache_dir))
        dtype = torch.float16 if self.device.startswith("cuda") and torch.cuda.is_available() else torch.float32
        self._model = AutoModelForDepthEstimation.from_pretrained(
            self.model_id,
            cache_dir=str(self.hf_cache_dir),
            torch_dtype=dtype,
        ).to(self.device)
        self._model.eval()

    def predict_rel_depth(self, image: Image.Image | Path, *, work_res: int = 768) -> np.ndarray:
        """Predict positive relative depth ``[work_res, work_res]`` float32 (near=small, far=large)."""
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        self.load()
        if isinstance(image, Path):
            with Image.open(image) as im:
                pil = im.convert("RGB")
        else:
            pil = image.convert("RGB")

        inputs = self._processor(images=pil, return_tensors="pt")
        dtype = next(self._model.parameters()).dtype
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=dtype)

        with torch.inference_mode():
            outputs = self._model(pixel_values=pixel_values)
            pred_disp = outputs.predicted_depth.float().unsqueeze(1)  # [1, 1, H', W']
            resized = F.interpolate(
                pred_disp, size=(work_res, work_res), mode="bicubic", align_corners=False
            ).squeeze(0).squeeze(0)
            disp_np = resized.cpu().numpy()

        del inputs, pixel_values, outputs, pred_disp, resized
        return disparity_to_rel_depth(disp_np)

    def predict_rel_depth_batch(
        self, images: list[Image.Image | Path], *, work_res: int = 768
    ) -> list[np.ndarray]:
        """Predict positive relative depth for a batch of images in a single fp16 forward pass."""
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        if not images:
            return []
        self.load()
        pils: list[Image.Image] = []
        for item in images:
            if isinstance(item, Path):
                with Image.open(item) as im:
                    pils.append(im.convert("RGB"))
            else:
                pils.append(item.convert("RGB"))

        inputs = self._processor(images=pils, return_tensors="pt")
        dtype = next(self._model.parameters()).dtype
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=dtype)

        with torch.inference_mode():
            outputs = self._model(pixel_values=pixel_values)
            pred_disp = outputs.predicted_depth.float().unsqueeze(1)
            resized = F.interpolate(
                pred_disp, size=(work_res, work_res), mode="bicubic", align_corners=False
            ).squeeze(1)
            batch_np = resized.cpu().numpy()

        del inputs, pixel_values, outputs, pred_disp, resized
        return [disparity_to_rel_depth(batch_np[i]) for i in range(batch_np.shape[0])]

    def unload(self) -> None:
        """Release model weights from GPU and clear CUDA allocator cache."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        release_cuda_cache()


def run_depth_on_manifest(
    manifest_path: Path,
    out_dir: Path,
    *,
    model_key: str = "small",
    work_res: int = 768,
    max_frames: int | None = None,
    batch_size: int = 8,
    limit_mb: float = M2_DEPTH_VRAM_LIMIT_MB,
) -> DepthManifest:
    """Stream keyframes CPU -> GPU in batched fp16, save compressed float16 depth maps, and free VRAM."""
    manifest_path = Path(manifest_path).resolve()
    src_root = manifest_path.parent
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(manifest_path)
    keyframes = manifest.keyframes[:max_frames] if max_frames is not None else manifest.keyframes

    runner = DepthAnythingV2Runner(model_key=model_key)
    entries: list[DepthKeyframeEntry] = []
    bs = max(1, int(batch_size))
    t0 = time.perf_counter()

    # Collect pending inference tasks: (entry_idx, side, rgb_abs_path, rel_depth_path)
    entry_dicts: list[dict[str, Any]] = []
    tasks: list[tuple[int, str, Path, str]] = []
    for idx, kf in enumerate(keyframes):
        f_rgb_abs = str((src_root / kf.front_path).resolve()) if kf.front_path else None
        r_rgb_abs = str((src_root / kf.rear_path).resolve()) if kf.rear_path else None
        entry_dicts.append(
            {
                "frame_idx": kf.frame_idx,
                "t_s": kf.t_s,
                "front_rgb_path": f_rgb_abs,
                "rear_rgb_path": r_rgb_abs,
                "front_depth_path": None,
                "rear_depth_path": None,
                "front_median_rel": None,
                "rear_median_rel": None,
            }
        )
        if kf.front_path and (src_root / kf.front_path).exists():
            tasks.append((idx, "front", src_root / kf.front_path, f"front/frame_{kf.frame_idx:06d}.npz"))
        if kf.rear_path and (src_root / kf.rear_path).exists():
            tasks.append((idx, "rear", src_root / kf.rear_path, f"rear/frame_{kf.frame_idx:06d}.npz"))

    with VRAMTracker(limit_mb=limit_mb, enforce=False, label="m2-depth-fp16") as tracker:
        try:
            runner.load()
            for start in range(0, len(tasks), bs):
                chunk = tasks[start : start + bs]
                depths = runner.predict_rel_depth_batch([t[2] for t in chunk], work_res=work_res)
                for (e_idx, side, _rgb_p, rel_p), d_map in zip(chunk, depths):
                    save_depth_npz(d_map, out_dir / rel_p, model_id=runner.model_id)
                    med = round(float(np.median(d_map)), 4)
                    entry_dicts[e_idx][f"{side}_depth_path"] = rel_p
                    entry_dicts[e_idx][f"{side}_median_rel"] = med
                if (start + len(chunk)) % max(bs * 10, 80) == 0 or (start + len(chunk)) == len(tasks):
                    print(
                        f"[M2] Depth {start + len(chunk)}/{len(tasks)} views "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        finally:
            runner.unload()

    entries = [DepthKeyframeEntry(**d) for d in entry_dicts]

    depth_s = round(time.perf_counter() - t0, 3)
    dm = DepthManifest(
        source_manifest=str(manifest_path),
        model_id=runner.model_id,
        work_res=work_res,
        dtype="float16",
        depth_s=depth_s,
        peak_vram_mb=tracker.peak_allocated_mb,
        entries=entries,
    )
    save_depth_manifest(dm, out_dir / "depth_manifest.json")
    return dm
