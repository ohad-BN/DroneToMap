"""Optional local open-source AI semantic OBB labeler using OWLv2 (M4.6).

Runs **offline/locally** via ``transformers`` (``google/owlv2-base-patch16-ensemble``) on evenly
sampled keyframes from ``frames_index.json``, projects extracted 3D OBBs into camera pixel
coordinates using ``path.json`` extrinsics, votes semantic labels by 2D IoU + score, and
immediately unloads the model to keep peak VRAM well below the 7,200 MB project ceiling.

Gracefully skips with geometric fallback labels if ``frames_index.json`` is missing, weights
are unavailable offline, or ``transformers`` is not installed.
"""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from d2m.collision.hitboxes import HitboxItem

DEFAULT_SEMANTIC_LABELS: list[str] = [
    "chair",
    "table",
    "desk",
    "sofa",
    "couch",
    "pillar",
    "column",
    "door",
    "cabinet",
    "shelf",
    "bed",
    "car",
    "tree",
    "box",
    "monitor",
    "trash can",
]


@dataclass(frozen=True)
class Detection2D:
    """Single 2D object detection in pixel coordinates."""

    label: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class FrameDetections:
    """Camera pose + intrinsics + 2D detections for a single keyframe."""

    cam_pos_enu: np.ndarray
    cam_r_world_to_cam: np.ndarray
    k_mat: np.ndarray
    width: int
    height: int
    detections: list[Detection2D]


def _quat_wxyz_to_rot(quat_wxyz: list[float]) -> np.ndarray:
    w, x, y, z = (float(c) for c in quat_wxyz)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def obb_corners_enu(box: HitboxItem) -> np.ndarray:
    """Return the ``(8, 3)`` world ENU corners of an AABB or OBB ``HitboxItem``."""
    hx, hy, hz = 0.5 * float(box.size[0]), 0.5 * float(box.size[1]), 0.5 * float(box.size[2])
    local = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    rot = _quat_wxyz_to_rot(box.quat_wxyz) if box.type == "obb" else np.eye(3, dtype=np.float64)
    center = np.asarray(box.center, dtype=np.float64)
    return local @ rot.T + center[None, :]


def project_obb_to_bbox_2d(
    corners_enu: np.ndarray,
    cam_pos_enu: np.ndarray,
    cam_r_world_to_cam: np.ndarray,
    k_mat: np.ndarray,
    width: int,
    height: int,
    *,
    min_corners_in_front: int = 4,
) -> tuple[float, float, float, float] | None:
    """Project 8 OBB corners into a clipped 2D pixel bounding box ``(x1, y1, x2, y2)``."""
    rel = np.asarray(corners_enu, dtype=np.float64) - np.asarray(cam_pos_enu, dtype=np.float64)[None, :]
    cam = rel @ np.asarray(cam_r_world_to_cam, dtype=np.float64).T
    in_front = cam[:, 2] > 0.1
    if int(in_front.sum()) < int(min_corners_in_front):
        return None
    pts = cam[in_front]
    proj = pts @ np.asarray(k_mat, dtype=np.float64).T
    us = proj[:, 0] / proj[:, 2]
    vs = proj[:, 1] / proj[:, 2]
    x1 = float(np.clip(us.min(), 0.0, float(width)))
    y1 = float(np.clip(vs.min(), 0.0, float(height)))
    x2 = float(np.clip(us.max(), 0.0, float(width)))
    y2 = float(np.clip(vs.max(), 0.0, float(height)))
    if x2 - x1 < 4.0 or y2 - y1 < 4.0:
        return None
    return (x1, y1, x2, y2)


def bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Axis-aligned 2D bounding-box IoU."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def assign_labels_from_detections(
    boxes: list[HitboxItem],
    frame_detections: list[FrameDetections],
    *,
    min_iou: float = 0.25,
    min_score: float = 0.20,
) -> list[HitboxItem]:
    """Assign semantic labels to 3D OBBs by multi-frame 2D IoU × score voting."""
    if not boxes or not frame_detections:
        return list(boxes)

    corners_list = [obb_corners_enu(b) for b in boxes]
    votes: list[dict[str, float]] = [{} for _ in boxes]

    for frame in frame_detections:
        for i, corners in enumerate(corners_list):
            proj_box = project_obb_to_bbox_2d(
                corners,
                frame.cam_pos_enu,
                frame.cam_r_world_to_cam,
                frame.k_mat,
                frame.width,
                frame.height,
            )
            if proj_box is None:
                continue
            best_det: Detection2D | None = None
            best_weight = 0.0
            for det in frame.detections:
                if det.score < min_score:
                    continue
                iou = bbox_iou(proj_box, det.bbox_xyxy)
                if iou < min_iou:
                    continue
                weight = iou * det.score
                if weight > best_weight:
                    best_weight = weight
                    best_det = det
            if best_det is not None:
                key = best_det.label.strip().lower()
                if key:
                    votes[i][key] = votes[i].get(key, 0.0) + best_weight

    out: list[HitboxItem] = []
    for box, tally in zip(boxes, votes):
        if tally:
            winner = max(tally.items(), key=lambda kv: kv[1])[0]
            pretty = winner.title()
            out.append(box.model_copy(update={"label": pretty}))
        else:
            out.append(box)
    return out


def _look_rotation_from_forward(forward_enu: np.ndarray) -> np.ndarray:
    fwd = np.asarray(forward_enu, dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, world_up))) > 0.95:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-8)
    return np.stack([right, down, fwd], axis=0)


def label_obbs_with_owlv2(
    run_dir: Path | str,
    boxes: list[HitboxItem],
    *,
    model_id: str = "google/owlv2-base-patch16-ensemble",
    labels: list[str] | None = None,
    max_frames: int = 16,
    device: str = "cuda:0",
    min_score: float = 0.20,
    min_iou: float = 0.25,
) -> tuple[list[HitboxItem], dict[str, Any]]:
    """Run optional local OWLv2 semantic labeling on extracted OBBs with strict VRAM cleanup."""
    if not boxes:
        return boxes, {"semantic_ai": "skipped", "reason": "no_boxes"}

    run = Path(run_dir)
    frames_index_path = run / "frames_index.json"
    path_json_path = run / "path.json"
    if not frames_index_path.is_file() or not path_json_path.is_file():
        return boxes, {"semantic_ai": "skipped", "reason": "missing_frames_index_or_path"}

    try:
        frames_index = json.loads(frames_index_path.read_text(encoding="utf-8"))
        path_data = json.loads(path_json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return boxes, {"semantic_ai": "skipped", "reason": f"metadata_read_error: {exc}"}

    path_frames = path_data.get("frames", [])
    index_frames = frames_index.get("frames", []) if isinstance(frames_index, dict) else frames_index
    if not path_frames or not index_frames:
        return boxes, {"semantic_ai": "skipped", "reason": "empty_frames"}

    # Collect valid image entries paired with pose (supports FrameEntry rel_equirect/rel_front & generic keys)
    usable: list[tuple[Path, np.ndarray, np.ndarray]] = []
    for i, entry in enumerate(index_frames):
        if not isinstance(entry, dict):
            continue
        img_rel = (
            entry.get("rel_equirect")
            or entry.get("rel_front")
            or entry.get("image")
            or entry.get("path")
            or entry.get("file")
        )
        if not img_rel:
            continue
        img_path = Path(img_rel) if Path(img_rel).is_absolute() else (run / str(img_rel))
        if not img_path.is_file():
            continue
        if isinstance(entry.get("pos"), list) and len(entry["pos"]) == 3:
            pos = np.asarray(entry["pos"], dtype=np.float64)
            p_idx = min(i, len(path_frames) - 1)
        else:
            p_idx = min(i, len(path_frames) - 1)
            pos = np.asarray(path_frames[p_idx]["pos"], dtype=np.float64)

        if isinstance(entry.get("quat_wxyz"), list) and len(entry["quat_wxyz"]) == 4:
            rot_b2w = _quat_wxyz_to_rot(entry["quat_wxyz"])
            tangent = rot_b2w[:, 0]
        else:
            next_idx = min(p_idx + 1, len(path_frames) - 1)
            prev_idx = max(p_idx - 1, 0)
            tangent = np.asarray(path_frames[next_idx]["pos"], dtype=np.float64) - np.asarray(
                path_frames[prev_idx]["pos"], dtype=np.float64
            )
        if np.linalg.norm(tangent) < 1e-4:
            tangent = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        usable.append((img_path, pos, _look_rotation_from_forward(tangent)))

    if not usable:
        return boxes, {"semantic_ai": "skipped", "reason": "no_readable_keyframes"}

    if len(usable) > max_frames:
        pick = np.linspace(0, len(usable) - 1, num=max_frames, dtype=int)
        usable = [usable[j] for j in pick]

    vocab = list(labels) if labels else list(DEFAULT_SEMANTIC_LABELS)

    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except Exception as exc:
        return boxes, {"semantic_ai": "skipped", "reason": f"import_error: {exc}"}

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    processor = None
    model = None
    peak_vram_mb = 0.0
    frame_dets: list[FrameDetections] = []

    try:
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, torch_dtype=dtype).to(dev)
        model.eval()

        text_queries = [vocab]
        with torch.no_grad():
            for img_path, cam_pos, cam_r in usable:
                image = Image.open(img_path).convert("RGB")
                w, h = image.size
                fx = fy = float(max(w, h)) * 0.5
                k_mat = np.array([[fx, 0.0, w * 0.5], [0.0, fy, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

                inputs = processor(text=text_queries, images=image, return_tensors="pt")
                inputs = {
                    k: (v.to(dev, dtype=dtype) if v.is_floating_point() else v.to(dev))
                    for k, v in inputs.items()
                }
                outputs = model(**inputs)
                target_sizes = torch.tensor([[h, w]], device=dev)
                results = processor.post_process_object_detection(
                    outputs=outputs,
                    target_sizes=target_sizes,
                    threshold=min_score,
                )[0]

                dets: list[Detection2D] = []
                for score_t, label_idx_t, box_t in zip(
                    results["scores"].cpu().tolist(),
                    results["labels"].cpu().tolist(),
                    results["boxes"].cpu().tolist(),
                ):
                    idx_l = int(label_idx_t)
                    if 0 <= idx_l < len(vocab):
                        x1, y1, x2, y2 = (float(c) for c in box_t)
                        dets.append(Detection2D(label=vocab[idx_l], score=float(score_t), bbox_xyxy=(x1, y1, x2, y2)))

                frame_dets.append(
                    FrameDetections(
                        cam_pos_enu=cam_pos,
                        cam_r_world_to_cam=cam_r,
                        k_mat=k_mat,
                        width=w,
                        height=h,
                        detections=dets,
                    )
                )

        if use_cuda:
            peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / 1e6, 1)
    except Exception as exc:
        return boxes, {"semantic_ai": "skipped", "reason": f"model_error: {exc}"}
    finally:
        del model
        del processor
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    updated = assign_labels_from_detections(boxes, frame_dets, min_iou=min_iou, min_score=min_score)
    relabeled = sum(1 for old, new in zip(boxes, updated) if old.label != new.label)
    return updated, {
        "semantic_ai": "owlv2",
        "model_id": model_id,
        "frames_evaluated": len(frame_dets),
        "objects_relabeled": relabeled,
        "peak_vram_mb": peak_vram_mb,
    }
