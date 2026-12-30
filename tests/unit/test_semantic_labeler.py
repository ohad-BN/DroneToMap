"""Unit tests for M4.6 optional local OWLv2 semantic OBB labeler (CPU-mocked)."""
from __future__ import annotations

import math

import numpy as np

from d2m.collision.hitboxes import HitboxItem
from d2m.collision.semantic_labeler import (
    Detection2D,
    FrameDetections,
    assign_labels_from_detections,
    bbox_iou,
    label_obbs_with_owlv2,
    obb_corners_enu,
    project_obb_to_bbox_2d,
)


def test_obb_corners_and_projection() -> None:
    box = HitboxItem(
        id="obj_001",
        label="Obstacle 1",
        type="obb",
        kind="obstacle",
        center=[0.0, 4.0, 1.0],
        size=[1.0, 1.0, 1.0],
        quat_wxyz=[math.cos(0.25), 0.0, 0.0, math.sin(0.25)],
    )
    corners = obb_corners_enu(box)
    assert corners.shape == (8, 3)
    assert np.allclose(corners.mean(axis=0), np.array([0.0, 4.0, 1.0]), atol=1e-5)

    # Camera at origin looking toward +Y (East=right, Down=-Z, Forward=+Y)
    cam_pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cam_r = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    k_mat = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    bbox = project_obb_to_bbox_2d(corners, cam_pos, cam_r, k_mat, 640, 480)
    assert bbox is not None
    x1, y1, x2, y2 = bbox
    assert 200.0 < x1 < x2 < 440.0
    assert 140.0 < y1 < y2 < 340.0


def test_bbox_iou_and_multiframe_voting() -> None:
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    box = HitboxItem(
        id="obj_001",
        label="Obstacle 1",
        type="obb",
        kind="obstacle",
        center=[0.0, 4.0, 1.0],
        size=[1.0, 1.0, 1.0],
    )
    cam_pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cam_r = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    k_mat = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    proj = project_obb_to_bbox_2d(obb_corners_enu(box), cam_pos, cam_r, k_mat, 640, 480)
    assert proj is not None

    frames = [
        FrameDetections(
            cam_pos_enu=cam_pos,
            cam_r_world_to_cam=cam_r,
            k_mat=k_mat,
            width=640,
            height=480,
            detections=[
                Detection2D(label="chair", score=0.72, bbox_xyxy=proj),
                Detection2D(label="door", score=0.10, bbox_xyxy=proj),  # below min_score
                Detection2D(label="table", score=0.95, bbox_xyxy=(0, 0, 20, 20)),  # zero IoU
            ],
        ),
        FrameDetections(
            cam_pos_enu=cam_pos,
            cam_r_world_to_cam=cam_r,
            k_mat=k_mat,
            width=640,
            height=480,
            detections=[Detection2D(label="chair", score=0.65, bbox_xyxy=proj)],
        ),
    ]
    labeled = assign_labels_from_detections([box], frames, min_iou=0.25, min_score=0.20)
    assert labeled[0].label == "Chair"


def test_label_obbs_skips_gracefully_without_frames_index(tmp_path) -> None:
    box = HitboxItem(id="obj_001", label="Obstacle 1", type="obb", kind="obstacle", center=[0, 0, 1], size=[1, 1, 1])
    out_boxes, info = label_obbs_with_owlv2(tmp_path, [box])
    assert out_boxes[0].label == "Obstacle 1"
    assert info["semantic_ai"] == "skipped"
