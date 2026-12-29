"""Frame-streaming session API for M7 WS /api/viewer/{id}/render & M8 6DOF viewer (M6.P3)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import cv2  # type: ignore
import numpy as np
import torch

from d2m.foveated.camera import CameraMode, TrajectoryPlayer
from d2m.foveated.renderer import FoveatedMode, FoveatedRenderer, pinhole_K
from d2m.foveated.scene import GPUSceneBuffer
from d2m.gs.init_points import sh0_to_rgb
from d2m.vram import vram_snapshot

EncodeFormat = Literal["jpeg", "webp"]


class FoveatedRenderSession:
    """Reusable GPU rendering session decoupling exact ``gpu_ms`` from CPU encode time."""

    def __init__(
        self,
        scene: GPUSceneBuffer,
        *,
        trajectory: TrajectoryPlayer | None = None,
        mode: FoveatedMode = "balanced",
        skybox: Any | None = None,
    ) -> None:
        self.scene = scene
        self.trajectory = trajectory
        self.renderer = FoveatedRenderer(scene, mode=mode, skybox=skybox)
        self._reliability: FoveatedRenderer | None = None

    def _reliability_renderer(self) -> FoveatedRenderer:
        """Draws the same scene coloured by how well it matches the photos."""
        if self._reliability is None:
            from d2m.gs import reliability

            source = Path(self.scene.source_path)
            found = reliability.load(source.parent, self.scene) if source.name == "splat.ply" else None
            if found is None:
                raise ValueError("This model has no reliability map. Build it with: d2m-train reliability <run folder>")
            rgb = sh0_to_rgb(self.scene.sh0[:, 0, :])
            self._reliability = FoveatedRenderer(
                self.scene.recoloured(reliability.colours(*found, rgb)), mode=self.renderer.mode
            )
        self._reliability.config = self.renderer.config
        return self._reliability

    @classmethod
    def from_paths(
        cls,
        scene_path: Path | str,
        path_json: Path | str | None = None,
        *,
        mode: FoveatedMode = "balanced",
        device: str = "cuda:0",
    ) -> "FoveatedRenderSession":
        p = Path(scene_path).resolve()
        if p.suffix.lower() == ".splat":
            scene = GPUSceneBuffer.from_splat(p, device=device)
        elif p.suffix.lower() == ".ply":
            scene = GPUSceneBuffer.from_ply(p, device=device)
        else:
            raise ValueError(f"Unsupported scene file format: {p.suffix!r} (expected .ply or .splat)")
        traj = TrajectoryPlayer.from_path_json(path_json) if path_json is not None else None
        skybox_obj = None
        sb_cand = p.parent / "skybox.npz"
        if sb_cand.is_file():
            from d2m.gs.skybox import DirectionalSkybox

            skybox_obj = DirectionalSkybox.from_npz(sb_cand, device=device)
        return cls(scene, trajectory=traj, mode=mode, skybox=skybox_obj)

    def __enter__(self) -> "FoveatedRenderSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def set_mode(self, mode: FoveatedMode) -> None:
        self.renderer.set_mode(mode)

    def render_frame(
        self,
        viewmat: np.ndarray | torch.Tensor,
        width: int = 1280,
        height: int = 720,
        *,
        fov_deg: float = 70.0,
        mode: FoveatedMode | None = None,
        gaze_xy: tuple[float, float] = (0.5, 0.5),
        show_debug_ring: bool = False,
        reliability: bool = False,
        fmt: EncodeFormat = "jpeg",
        quality: int = 85,
    ) -> tuple[bytes, dict[str, Any]]:
        """Render one view and return ``(encoded_bytes, telemetry_dict)``."""
        if mode is not None and mode != self.renderer.mode:
            self.renderer.set_mode(mode)

        renderer = self._reliability_renderer() if reliability else self.renderer
        rgb_t, info = renderer.render(
            viewmat=viewmat,
            width=int(width),
            height=int(height),
            fov_deg=float(fov_deg),
            gaze_xy=gaze_xy,
            show_debug_ring=show_debug_ring,
            measure_gpu_ms=True,
        )

        t_enc0 = time.perf_counter()
        rgb_u8 = (rgb_t * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8).cpu().numpy()
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        fmt_l = str(fmt).lower()
        if fmt_l in ("jpeg", "jpg"):
            ok, buf = cv2.imencode(".jpg", bgr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        elif fmt_l == "webp":
            ok, buf = cv2.imencode(".webp", bgr_u8, [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)])
        else:
            raise ValueError(f"Unsupported image format: {fmt!r} (expected jpeg|webp)")
        if not ok:
            raise RuntimeError(f"Failed to encode rendered frame as {fmt_l}")
        payload = buf.tobytes()
        encode_ms = (time.perf_counter() - t_enc0) * 1000.0

        gpu_ms = float(info["gpu_ms"]) if info["gpu_ms"] is not None else 0.0
        total_ms = gpu_ms + encode_ms
        fps_gpu_est = round(1000.0 / max(gpu_ms, 1e-3), 1) if gpu_ms > 0.0 else 0.0
        dev_idx = self.scene.device.index if (self.scene.device.type == "cuda" and self.scene.device.index is not None) else 0
        vram_mb = float(vram_snapshot(dev_idx)["allocated_mb"])

        telemetry: dict[str, Any] = {
            "mode": info["mode"],
            "width": int(width),
            "height": int(height),
            "fmt": "jpeg" if fmt_l in ("jpeg", "jpg") else "webp",
            "bytes_len": len(payload),
            "gpu_ms": round(gpu_ms, 3),
            "encode_ms": round(encode_ms, 3),
            "total_ms": round(total_ms, 3),
            "fps_gpu_est": fps_gpu_est,
            "vram_mb": round(vram_mb, 2),
        }
        return payload, telemetry

    def pick(
        self, viewmat: np.ndarray, *, width: int, height: int, fov_deg: float, xy: tuple[float, float]
    ) -> dict[str, Any] | None:
        """The surface seen at *xy* (0..1 across the image): its position, distance and depth spread. None for empty space."""
        import gsplat

        dev, size = self.scene.device, 9
        w2c = torch.as_tensor(np.asarray(viewmat), dtype=torch.float32, device=dev)
        # Pixel (i, j) covers [i, i+1), so a small image around the click keeps the click at its centre.
        K = pinhole_K(width, height, fov_deg, dev)
        K[0, 0, 2] -= xy[0] * width - size / 2
        K[0, 1, 2] -= xy[1] * height - size / 2
        z = self.scene.means @ w2c[2, :3] + w2c[2, 3]
        with torch.no_grad():
            drawn, alpha, _ = gsplat.rasterization(
                means=self.scene.means, quats=self.scene.quats, scales=self.scene.scales, opacities=self.scene.opacities,
                colors=torch.stack([z, z * z, torch.ones_like(z)], dim=-1), viewmats=w2c[None], Ks=K, width=size, height=size,
                sh_degree=None, near_plane=self.renderer.config.near_plane, packed=True, rasterize_mode="antialiased",
            )
        middle = size // 2
        covered = float(alpha[0, middle, middle, 0])
        if covered < 0.5:
            return None
        depth, squared = (drawn[0, middle, middle, :2] / covered).tolist()
        ray = torch.tensor([(size / 2 - K[0, 0, 2]) / K[0, 0, 0], (size / 2 - K[0, 1, 2]) / K[0, 1, 1], 1.0], device=dev)
        in_camera = ray * depth
        point = w2c[:3, :3].T @ (in_camera - w2c[:3, 3])
        return {
            "point": point.tolist(),
            "distance_m": float(in_camera.norm()),
            "spread_m": max(squared - depth * depth, 0.0) ** 0.5,
        }

    def render_at_time(
        self,
        t_s: float,
        *,
        camera_mode: CameraMode = "fpv",
        width: int = 1280,
        height: int = 720,
        fov_deg: float = 70.0,
        mode: FoveatedMode | None = None,
        gaze_xy: tuple[float, float] = (0.5, 0.5),
        show_debug_ring: bool = False,
        reliability: bool = False,
        fmt: EncodeFormat = "jpeg",
        quality: int = 85,
    ) -> tuple[bytes, dict[str, Any]]:
        """Render at interpolated flight timestamp *t_s* (forward/reverse playback hook)."""
        if self.trajectory is None:
            raise RuntimeError("TrajectoryPlayer not attached to FoveatedRenderSession.")
        pose = self.trajectory.pose_at(t_s, mode=camera_mode)
        payload, telemetry = self.render_frame(
            pose.viewmat,
            width=width,
            height=height,
            fov_deg=fov_deg,
            mode=mode,
            gaze_xy=gaze_xy,
            show_debug_ring=show_debug_ring,
            reliability=reliability,
            fmt=fmt,
            quality=quality,
        )
        telemetry["t_s"] = round(pose.t_s, 4)
        telemetry["camera_mode"] = camera_mode
        telemetry["camera_pos"] = [round(float(v), 3) for v in pose.pos.tolist()]
        return payload, telemetry

    def close(self) -> None:
        self._reliability = None
        self.scene.release()
