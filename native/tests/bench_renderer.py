"""Milliseconds per render and backward pass, against gsplat, on a trained scene.

python native/tests/bench_renderer.py <splat.ply> <poses.json> [size]
"""
from __future__ import annotations

import ctypes
import statistics
import sys
import time

import numpy as np
import torch

from conftest import DLL, Native
from rendering import Renderer, camera, gsplat_render
from d2m.blindspots.visdom import load_ply_to_gaussian_model
from d2m.gs.camera import load_fisheye_cameras
from d2m.gs.single_lens_crops import CROP_LENS_IDS, build_single_lens_crop_rotations


def timed(fn, repeats=5):
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1e3)
    return statistics.median(out)


def main() -> None:
    ply, poses, size = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    m = load_ply_to_gaussian_model(ply, device="cuda")
    geometry = torch.cat([m.means, m.quats, m.scales, m.opacities.reshape(-1, 1)], 1).detach().contiguous()
    rest = m.shN.reshape(len(m.means), -1, 3)
    rest = torch.nn.functional.pad(rest, (0, 0, 0, 15 - rest.shape[1]))
    colour = torch.cat([m.sh0.reshape(-1, 1, 3), rest], 1).reshape(-1, 48).detach().contiguous()
    cams, rot = load_fisheye_cameras(poses), build_single_lens_crop_rotations()
    k = torch.tensor([[size / 2, 0, size / 2], [0, size / 2, size / 2], [0, 0, 1.0]], device="cuda")
    renderer = Renderer(Native(DLL))
    native, reference, load = [], [], []
    for kf in np.linspace(0, len(cams.w2c_top) - 1, 4).astype(int):
        for crop in (0, 2, 5, 6, 8):
            w2c = (cams.w2c_top if CROP_LENS_IDS[crop] == 0 else cams.w2c_bot)[kf]
            v = np.eye(4, dtype=np.float32)
            v[:3, :3], v[:3, 3] = rot[crop] @ w2c[:3, :3], rot[crop] @ w2c[:3, 3]
            v = torch.from_numpy(v).cuda()
            cam = camera(v, k, size, size)
            rgb, alpha = renderer.render(geometry, colour, cam, 3)
            w = torch.randn_like(rgb)
            native.append((
                timed(lambda: renderer.render(geometry, colour, cam, 3)),
                timed(lambda: renderer.backward(geometry, colour, cam, 3, rgb, alpha, w))))
            st = renderer.stats()
            load.append((st.visible, st.intersections))
            g, c = geometry.clone().requires_grad_(), colour.clone().requires_grad_()
            keep = {}

            def fwd():
                keep["i"] = gsplat_render(g, c, v, k, size, size, 3)[0]

            f = timed(fwd, 3)
            b = []
            for _ in range(3):
                fwd()
                b.append(timed(lambda: keep["i"].backward(w), 1))
            reference.append((f, statistics.median(b)))
    n, r = np.array(native).mean(0), np.array(reference).mean(0)
    print(f"{len(geometry):,} splats at {size}: visible {np.mean([x[0] for x in load]):,.0f}, "
          f"tile entries {np.mean([x[1] for x in load]):,.0f}")
    print(f"native  forward {n[0]:.2f}  backward {n[1]:.2f}  total {n.sum():.2f} ms")
    print(f"gsplat  forward {r[0]:.2f}  backward {r[1]:.2f}  total {r.sum():.2f} ms  ({r.sum() / n.sum():.2f}x)")


if __name__ == "__main__":
    main()
