"""Removing haze: which splats count as haze, and that every file of a run stays consistent."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from d2m.foveated.scene import GPUSceneBuffer
from d2m.gs import defog

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _run(folder: Path, n: int = 50) -> np.ndarray:
    rng = np.random.default_rng(0)
    rows = rng.random((n, 17), dtype=np.float32)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n" + "".join(f"property float {p}\n" for p in names) + "end_header\n"
    (folder / "splat.ply").write_bytes(header.encode() + rows.tobytes())
    web = np.zeros((n, 32), dtype=np.uint8)
    web[:, :12] = rows[:, :3].copy().view(np.uint8).reshape(n, 12)
    web[rng.permutation(n)].tofile(folder / "scene.splat")
    np.savez_compressed(folder / "reliability.npz", error=np.arange(n, dtype=np.uint8), views=np.arange(n, dtype=np.uint8))
    return rows


def test_only_layers_well_in_front_of_the_surface_count() -> None:
    # A little light in layers 0 and 2, the surface in layer 3.
    layers = torch.tensor([[0.1, 0.0, 0.1, 0.8, 0.0]])
    assert defog.in_front(layers).tolist() == [[True, True, False, False, False]]


def test_removed_splats_leave_every_file_and_are_kept_aside(tmp_path: Path) -> None:
    rows = _run(tmp_path)
    fog = np.zeros(50, dtype=bool)
    fog[[3, 17, 49]] = True
    defog.remove_rows(tmp_path, fog)

    kept, removed = (GPUSceneBuffer.from_ply(tmp_path / name, device="cpu") for name in ("splat.ply", "fog.ply"))
    assert np.array_equal(kept.means[torch.argsort(kept.order)].numpy(), rows[~fog, :3])
    assert np.array_equal(removed.means[torch.argsort(removed.order)].numpy(), rows[fog, :3])
    web = np.fromfile(tmp_path / "scene.splat", dtype=np.uint8).reshape(-1, 32)[:, :12].copy().view(np.float32)
    assert {tuple(p) for p in web} == {tuple(p) for p in rows[~fog, :3]}
    assert np.array_equal(np.load(tmp_path / "reliability.npz")["error"], np.flatnonzero(~fog))
    assert not list(tmp_path.glob("*.tmp"))


def test_a_mask_for_another_model_changes_nothing(tmp_path: Path) -> None:
    _run(tmp_path)
    before = (tmp_path / "splat.ply").read_bytes()
    with pytest.raises(ValueError, match="does not hold"):
        defog.remove_rows(tmp_path, np.zeros(51, dtype=bool))
    assert (tmp_path / "splat.ply").read_bytes() == before


def test_a_cleaned_run_is_not_cleaned_twice(tmp_path: Path) -> None:
    (tmp_path / defog.FOG_FILE).write_bytes(b"")
    with pytest.raises(ValueError, match="already cleaned"):
        defog.clean(tmp_path, dataset=None)


@CUDA
def test_a_faint_splat_in_the_air_is_haze_and_the_wall_is_not() -> None:
    y, x = torch.meshgrid(torch.linspace(-3, 3, 60), torch.linspace(-3, 3, 60), indexing="ij")
    wall = torch.stack([x, y, torch.full_like(x, 3.0)], dim=-1).reshape(-1, 3)
    means = torch.cat([wall, torch.tensor([[0.1, 0.0, 1.0]])])
    n = len(means)
    opacity = torch.full((n,), 0.95)
    opacity[-1] = 0.08
    scales = torch.full((n, 3), 0.08)
    parts = (means, torch.tensor([1.0, 0, 0, 0]).expand(n, 4), scales, opacity, torch.zeros(n, 1, 3))
    scene = GPUSceneBuffer(*(t.contiguous().cuda() for t in parts), sh_degree=0)
    views = {k: np.eye(4, dtype=np.float32) for k in range(3)}
    for k in views:
        views[k][0, 3] = 0.2 * k
    dataset = SimpleNamespace(
        K=np.array([[256.0, 0, 128], [0, 256, 128], [0, 0, 1]]), height=256, width=256, train_views=[(k, 0) for k in views],
        crop_masks=[np.ones((256, 256), dtype=bool)], crop_w2c=lambda kf, crop: views[kf],
    )
    fog = defog.find_fog(scene, dataset)
    assert scene.order[fog].tolist() == [n - 1]
