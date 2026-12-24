"""Full-fidelity DJI .OSV djmd protobuf telemetry & high-rate ~4 kHz IMU decoder (M1.P2.1)."""
from __future__ import annotations

import csv
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from d2m.bench.probe_osv import probe_osv_file
from d2m.osv.coords import (
    compute_angular_velocity,
    detect_height_drift,
    neu_to_enu_vec,
    normalize_quaternions,
)
from d2m.osv.protobuf_reader import walk_protobuf

SCALAR_FIELDS = {
    "frame": ".3.1.1",
    "t_us": ".3.1.2",
    "iso": ".3.2.3.1",
    "alt_abs": ".3.2.11.1",
    "pos_x": ".3.4.14.2.1",
    "pos_y": ".3.4.14.2.2",
    "pos_z": ".3.4.14.2.3",
    "vel_x": ".3.4.14.3.1",
    "vel_y": ".3.4.14.3.2",
    "vel_z": ".3.4.14.3.3",
    "att_w": ".3.4.14.4.1",
    "att_x": ".3.4.14.4.2",
    "att_y": ".3.4.14.4.3",
    "att_z": ".3.4.14.4.4",
}

IMU_QUAT_PATHS = (".3.3.2.1.3.1", ".3.3.2.1.3.2", ".3.3.2.1.3.3", ".3.3.2.1.3.4")

TELEMETRY_CSV_COLUMNS = (
    "frame",
    "t_us",
    "t_s",
    "iso",
    "alt_abs",
    "east_m",
    "north_m",
    "up_m",
    "vel_e",
    "vel_n",
    "vel_u",
    "att_w",
    "att_x",
    "att_y",
    "att_z",
    "omega_max_deg_s",
    "omega_mean_deg_s",
    "omega_p95_deg_s",
    "imu_samples",
    "gps_present",
    "vetoed",
    "keyframe_selected",
)


def decode_djmd_packet(msg: bytes) -> dict[str, Any] | None:
    """Decode one protobuf ``djmd`` packet into scalar fields + ALL repeated IMU quaternions."""
    ok, entries = walk_protobuf(msg)
    if not ok or not entries:
        return None

    first: dict[str, Any] = {}
    imu_buckets: list[list[float]] = [[], [], [], []]
    imu_map = {p: i for i, p in enumerate(IMU_QUAT_PATHS)}

    for path, val in entries:
        if path not in first:
            first[path] = val
        b_idx = imu_map.get(path)
        if b_idx is not None and isinstance(val, (int, float)):
            imu_buckets[b_idx].append(float(val))

    frame = first.get(SCALAR_FIELDS["frame"])
    t_us = first.get(SCALAR_FIELDS["t_us"])
    if frame is None or t_us is None:
        return None

    # Build (K, 4) array of camera-orientation quaternions (w, x, y, z)
    k = min(len(b) for b in imu_buckets)
    if k > 0:
        imu_quats = np.column_stack([imu_buckets[0][:k], imu_buckets[1][:k], imu_buckets[2][:k], imu_buckets[3][:k]])
    else:
        imu_quats = np.zeros((0, 4), dtype=np.float64)

    raw_px = first.get(SCALAR_FIELDS["pos_x"])
    raw_py = first.get(SCALAR_FIELDS["pos_y"])
    raw_pz = first.get(SCALAR_FIELDS["pos_z"])
    if raw_px is not None and raw_py is not None and raw_pz is not None:
        east_m, north_m, up_m = neu_to_enu_vec(float(raw_px), float(raw_py), float(raw_pz))
    else:
        east_m = north_m = up_m = None

    raw_vx = first.get(SCALAR_FIELDS["vel_x"])
    raw_vy = first.get(SCALAR_FIELDS["vel_y"])
    raw_vz = first.get(SCALAR_FIELDS["vel_z"])
    if raw_vx is not None and raw_vy is not None and raw_vz is not None:
        vel_e, vel_n, vel_u = neu_to_enu_vec(float(raw_vx), float(raw_vy), float(raw_vz))
    else:
        vel_e = vel_n = vel_u = None

    att_vals = [first.get(SCALAR_FIELDS[f"att_{c}"]) for c in ("w", "x", "y", "z")]
    if all(v is not None for v in att_vals):
        att_q, _ = normalize_quaternions(np.array([[float(v) for v in att_vals]], dtype=np.float64))
        att_w, att_x, att_y, att_z = (float(x) for x in att_q[0])
    else:
        att_w = att_x = att_y = att_z = None

    return {
        "frame": int(frame),
        "t_us": int(t_us),
        "iso": int(first[SCALAR_FIELDS["iso"]]) if first.get(SCALAR_FIELDS["iso"]) is not None else None,
        "alt_abs": float(first[SCALAR_FIELDS["alt_abs"]]) if first.get(SCALAR_FIELDS["alt_abs"]) is not None else None,
        "east_m": east_m,
        "north_m": north_m,
        "up_m": up_m,
        "vel_e": vel_e,
        "vel_n": vel_n,
        "vel_u": vel_u,
        "att_w": att_w,
        "att_x": att_x,
        "att_y": att_y,
        "att_z": att_z,
        "imu_quats_wxyz": imu_quats,
    }


def _extract_stream_bytes_and_sizes(osv_path: Path, stream_idx: int, work_dir: Path) -> tuple[bytes, list[int]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_bin = work_dir / f"cam_meta_{stream_idx}.bin"
    try:
        cmd_ext = [
            "ffmpeg", "-v", "error", "-y", "-i", str(osv_path),
            "-map", f"0:{stream_idx}", "-c", "copy", "-f", "data", str(raw_bin),
        ]
        p_ext = subprocess.run(
            cmd_ext, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", timeout=180,
        )
        if p_ext.returncode != 0 or not raw_bin.exists():
            raise RuntimeError(f"ffmpeg failed extracting djmd stream {stream_idx}: {p_ext.stderr[-500:]}")

        cmd_sz = [
            "ffprobe", "-v", "error", "-select_streams", str(stream_idx),
            "-show_entries", "packet=size", "-of", "csv=p=0", str(osv_path),
        ]
        p_sz = subprocess.run(
            cmd_sz, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        if p_sz.returncode != 0:
            raise RuntimeError(f"ffprobe packet sizes failed on stream {stream_idx}: {p_sz.stderr[-500:]}")

        sizes = [int(x.split(",")[0]) for x in p_sz.stdout.split() if x.strip()]
        data = raw_bin.read_bytes()
        if sum(sizes) != len(data):
            raise RuntimeError(f"Packet sizes sum ({sum(sizes)}) != extracted bytes ({len(data)})")
        return data, sizes
    finally:
        raw_bin.unlink(missing_ok=True)


def extract_telemetry(
    osv_path: Path,
    work_dir: Path,
    *,
    meta_stream_idx: int | None = None,
    out_csv: Path | None = None,
    out_imu_npz: Path | None = None,
) -> dict[str, Any]:
    """Decode full-rate per-frame telemetry and ~4 kHz IMU quaternions from a single `.OSV`."""
    osv_path = Path(osv_path)
    inv = probe_osv_file(osv_path)
    meta_indices = inv["cam_meta_indices"]
    if not meta_indices:
        raise RuntimeError(f"No djmd / CAM meta stream found in '{osv_path.name}'")
    idx = meta_indices[0] if meta_stream_idx is None else meta_stream_idx

    data, sizes = _extract_stream_bytes_and_sizes(osv_path, idx, work_dir)
    rows: list[dict[str, Any]] = []
    imu_chunks: list[np.ndarray] = []
    imu_t_chunks: list[np.ndarray] = []
    samples_per_frame: list[int] = []
    frame_indices: list[int] = []

    offs = 0
    for sz in sizes:
        msg = data[offs : offs + sz]
        offs += sz
        rec = decode_djmd_packet(msg)
        if rec is None:
            continue
        q_raw = rec.pop("imu_quats_wxyz")
        q_unit, _ = normalize_quaternions(q_raw)
        rec["imu_samples"] = len(q_unit)
        rows.append(rec)
        frame_indices.append(rec["frame"])
        samples_per_frame.append(len(q_unit))
        if len(q_unit) > 0:
            imu_chunks.append(q_unit)

    if not rows:
        raise RuntimeError(f"No valid per-frame telemetry packets decoded from '{osv_path.name}'")

    t0_us = rows[0]["t_us"]
    for i, r in enumerate(rows):
        r["t_s"] = round((r["t_us"] - t0_us) / 1e6, 6)
        r["gps_present"] = False
        r["vetoed"] = False
        r["keyframe_selected"] = False
        k = samples_per_frame[i]
        if k > 0:
            # Linearly space sub-frame IMU timestamps across the frame interval
            if i + 1 < len(rows):
                dt_frame_us = max(1, rows[i + 1]["t_us"] - r["t_us"])
            elif i > 0:
                dt_frame_us = max(1, r["t_us"] - rows[i - 1]["t_us"])
            else:
                dt_frame_us = 33367
            imu_t_chunks.append(r["t_us"] + np.linspace(0.0, dt_frame_us, k, endpoint=False))

    # Concatenate high-rate IMU stream and compute shortest-arc angular velocity
    if imu_chunks:
        all_quats = np.vstack(imu_chunks)
        all_t_us = np.concatenate(imu_t_chunks)
        dt_s = np.diff(all_t_us) / 1e6
        dt_s = np.where(dt_s > 1e-7, dt_s, np.median(dt_s[dt_s > 1e-7]) if np.any(dt_s > 1e-7) else 0.00025)
        omega_rad_s, omega_deg_norm = compute_angular_velocity(all_quats, dt_s)
        est_rate_hz = float(round(1.0 / float(np.median(dt_s)), 1))
    else:
        all_quats = np.zeros((0, 4), dtype=np.float64)
        all_t_us = np.zeros((0,), dtype=np.float64)
        omega_rad_s = np.zeros((0, 3), dtype=np.float64)
        omega_deg_norm = np.zeros((0,), dtype=np.float64)
        est_rate_hz = 0.0

    # Per-frame omega statistics
    cursor = 0
    for i, r in enumerate(rows):
        k = samples_per_frame[i]
        if k > 1 and len(omega_deg_norm) >= cursor + (k - 1):
            window = omega_deg_norm[cursor : cursor + (k - 1)]
            r["omega_max_deg_s"] = round(float(np.max(window)), 3)
            r["omega_mean_deg_s"] = round(float(np.mean(window)), 3)
            r["omega_p95_deg_s"] = round(float(np.percentile(window, 95)), 3)
        else:
            r["omega_max_deg_s"] = 0.0
            r["omega_mean_deg_s"] = 0.0
            r["omega_p95_deg_s"] = 0.0
        cursor += k

    # Height drift check
    pos_rows = [r for r in rows if r["east_m"] is not None]
    if pos_rows:
        t_arr = np.array([r["t_s"] for r in pos_rows], dtype=np.float64)
        e_arr = np.array([r["east_m"] for r in pos_rows], dtype=np.float64)
        n_arr = np.array([r["north_m"] for r in pos_rows], dtype=np.float64)
        u_arr = np.array([r["up_m"] for r in pos_rows], dtype=np.float64)
        height_drift = detect_height_drift(t_arr, e_arr, n_arr, u_arr)
    else:
        height_drift = detect_height_drift(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))

    if out_csv is not None:
        write_telemetry_csv(rows, out_csv)
    if out_imu_npz is not None:
        out_imu_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_imu_npz,
            frame_idx=np.asarray(frame_indices, dtype=np.int32),
            t_us=all_t_us,
            quats_wxyz=all_quats,
            omega_rad_s=omega_rad_s,
            omega_deg_s_norm=omega_deg_norm,
            samples_per_frame=np.asarray(samples_per_frame, dtype=np.int32),
            est_rate_hz=np.asarray([est_rate_hz], dtype=np.float64),
        )

    return {
        "file_name": osv_path.name,
        "meta_stream_idx": idx,
        "secondary_meta_stream_idx": meta_indices[1] if len(meta_indices) > 1 else None,
        "duration_s": inv["duration_s"],
        "frame_count": len(rows),
        "imu_total_samples": int(len(all_quats)),
        "imu_est_rate_hz": est_rate_hz,
        "height_drift": height_drift.model_dump(),
        "rows": rows,
        "imu_frame_idx": np.asarray(frame_indices, dtype=np.int32),
        "imu_t_us": all_t_us,
        "imu_quats_wxyz": all_quats,
        "imu_omega_rad_s": omega_rad_s,
        "imu_omega_deg_s_norm": omega_deg_norm,
        "imu_samples_per_frame": np.asarray(samples_per_frame, dtype=np.int32),
    }


def extract_telemetry_multi(
    osv_paths: list[Path],
    work_dir: Path,
    *,
    out_csv: Path | None = None,
    out_imu_npz: Path | None = None,
) -> dict[str, Any]:
    """Join telemetry across a multi-file DJI `.OSV` sequence onto one continuous timeline."""
    if len(osv_paths) == 1:
        return extract_telemetry(osv_paths[0], work_dir, out_csv=out_csv, out_imu_npz=out_imu_npz)

    all_rows: list[dict[str, Any]] = []
    q_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    wn_list: list[np.ndarray] = []
    spf_list: list[np.ndarray] = []
    fidx_list: list[np.ndarray] = []
    t_base_us = 0
    f_base = 0
    t0_global: int | None = None
    est_rate = 0.0

    for i, path in enumerate(osv_paths):
        part = extract_telemetry(path, work_dir / f"part_{i}")
        part_rows = part["rows"]
        first_t = part_rows[0]["t_us"]
        if t0_global is None:
            t0_global = first_t
        for r in part_rows:
            r["t_us"] = int(t0_global + t_base_us + (r["t_us"] - first_t))
            r["t_s"] = round((r["t_us"] - t0_global) / 1e6, 6)
            r["frame"] = int(f_base + r["frame"])
        all_rows.extend(part_rows)
        if len(part["imu_quats_wxyz"]) > 0:
            q_list.append(part["imu_quats_wxyz"])
            t_list.append(t0_global + t_base_us + (part["imu_t_us"] - first_t))
            w_list.append(part["imu_omega_rad_s"])
            wn_list.append(part["imu_omega_deg_s_norm"])
        spf_list.append(part["imu_samples_per_frame"])
        fidx_list.append(f_base + part["imu_frame_idx"])
        est_rate = part["imu_est_rate_hz"] or est_rate
        t_base_us += int(round((part["duration_s"] or 0.0) * 1e6))
        f_base = all_rows[-1]["frame"]

    all_quats = np.vstack(q_list) if q_list else np.zeros((0, 4))
    all_t_us = np.concatenate(t_list) if t_list else np.zeros((0,))
    all_w = np.vstack(w_list) if w_list else np.zeros((0, 3))
    all_wn = np.concatenate(wn_list) if wn_list else np.zeros((0,))
    all_spf = np.concatenate(spf_list) if spf_list else np.zeros((0,), dtype=np.int32)
    all_fidx = np.concatenate(fidx_list) if fidx_list else np.zeros((0,), dtype=np.int32)

    if out_csv is not None:
        write_telemetry_csv(all_rows, out_csv)
    if out_imu_npz is not None:
        out_imu_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_imu_npz,
            frame_idx=all_fidx,
            t_us=all_t_us,
            quats_wxyz=all_quats,
            omega_rad_s=all_w,
            omega_deg_s_norm=all_wn,
            samples_per_frame=all_spf,
            est_rate_hz=np.asarray([est_rate], dtype=np.float64),
        )

    pos_rows = [r for r in all_rows if r["east_m"] is not None]
    hd = detect_height_drift(
        np.array([r["t_s"] for r in pos_rows]),
        np.array([r["east_m"] for r in pos_rows]),
        np.array([r["north_m"] for r in pos_rows]),
        np.array([r["up_m"] for r in pos_rows]),
    ) if pos_rows else detect_height_drift(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))

    return {
        "file_name": f"{len(osv_paths)}_files",
        "frame_count": len(all_rows),
        "imu_total_samples": int(len(all_quats)),
        "imu_est_rate_hz": est_rate,
        "height_drift": hd.model_dump(),
        "rows": all_rows,
        "imu_frame_idx": all_fidx,
        "imu_t_us": all_t_us,
        "imu_quats_wxyz": all_quats,
        "imu_omega_rad_s": all_w,
        "imu_omega_deg_s_norm": all_wn,
        "imu_samples_per_frame": all_spf,
    }


def write_telemetry_csv(rows: list[dict[str, Any]], out_csv: Path) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(TELEMETRY_CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return out_csv
