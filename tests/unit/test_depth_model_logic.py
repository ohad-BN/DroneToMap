"""Unit tests for d2m.depth.model & d2m.depth.scale (Layer 1, M2)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from d2m.depth.model import (
    DepthKeyframeEntry,
    DepthManifest,
    disparity_to_rel_depth,
    load_depth_manifest,
    load_depth_npz,
    save_depth_manifest,
    save_depth_npz,
)
from d2m.depth.scale import rel_to_metric_depth


@pytest.mark.unit
def test_disparity_to_rel_depth_preserves_near_small_far_large() -> None:
    # Higher disparity (10.0) = closer object -> must have smaller relative depth than far (2.0)
    disp = np.array([[10.0, 2.0], [0.0, math.nan]], dtype=np.float32)
    d_rel = disparity_to_rel_depth(disp)
    assert np.all(np.isfinite(d_rel))
    assert d_rel[0, 0] < d_rel[0, 1]
    assert d_rel[0, 1] < d_rel[1, 0]
    assert d_rel[0, 0] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.unit
def test_depth_npz_and_manifest_roundtrip(tmp_path: Path) -> None:
    arr = np.array([[1.0, 2.5], [5.0, 10.0]], dtype=np.float32)
    p = save_depth_npz(arr, tmp_path / "front" / "frame_000001.npz", model_id="small")
    loaded = load_depth_npz(p)
    assert np.allclose(loaded, arr, atol=1e-2)

    dm = DepthManifest(
        source_manifest="manifest.json",
        model_id="depth-anything/Depth-Anything-V2-Small-hf",
        work_res=768,
        depth_s=12.3,
        peak_vram_mb=1200.0,
        entries=[DepthKeyframeEntry(frame_idx=1, t_s=0.0, front_depth_path="front/frame_000001.npz")],
    )
    mp = save_depth_manifest(dm, tmp_path / "depth_manifest.json")
    assert load_depth_manifest(mp) == dm


@pytest.mark.unit
def test_rel_to_metric_depth_clamps_and_handles_median_anchor() -> None:
    d_rel = np.array([[1.0, 5.0, 10.0, -3.0, math.inf]], dtype=np.float32)
    d_m, scale = rel_to_metric_depth(d_rel, target_median_m=6.0, min_m=0.2, max_m=80.0)
    assert scale == pytest.approx(6.0 / 5.0, abs=1e-4)
    assert np.all(np.isfinite(d_m))
    assert float(np.min(d_m)) >= 0.2
    assert float(np.max(d_m)) <= 80.0
