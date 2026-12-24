"""CUDA & VRAM lifecycle test for Depth Anything V2 fp16 runner (Layer 3, M2.P1)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from d2m.depth.model import M2_DEPTH_VRAM_LIMIT_MB, DepthAnythingV2Runner
from d2m.vram import VRAMTracker, vram_snapshot


@pytest.mark.cuda
def test_depth_anything_v2_fp16_vram_under_budget_and_unloads() -> None:
    img = Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8))
    runner = DepthAnythingV2Runner(model_key="small")
    with VRAMTracker(limit_mb=M2_DEPTH_VRAM_LIMIT_MB, label="m2-depth-unit") as tracker:
        depth = runner.predict_rel_depth(img, work_res=256)
        assert depth.shape == (256, 256)
        assert np.all(np.isfinite(depth))
        assert float(np.min(depth)) >= 1.0
        runner.unload()

    assert tracker.peak_allocated_mb < M2_DEPTH_VRAM_LIMIT_MB
    after = vram_snapshot()
    assert after["allocated_mb"] < 100.0
