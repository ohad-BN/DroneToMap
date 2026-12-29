"""Standalone DJI Studio bypass CLI: ``osv-extract`` (M1.P5.1)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from d2m.bench.probe_osv import probe_osv_file
from d2m.config import D2MConfig
from d2m.osv.demux import extract_dual_fisheye_keyframes, filter_osv_inputs
from d2m.osv.factory_calib import read_factory_calibration
from d2m.osv.keyframing import score_gyro_veto, select_keyframes
from d2m.osv.report import generate_diagnostic_plots, write_inspection_report
from d2m.osv.schema import (
    CameraCalibrationInfo,
    HeightDriftNotice,
    KeyframeEntry,
    OSVManifest,
    SourceFileInfo,
    StreamMap,
    save_manifest,
)
from d2m.osv.telemetry import extract_telemetry_multi, write_telemetry_csv


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str:
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        d = float(den)
        return round(float(num) / d, 4) if d > 0 else 0.0
    return round(float(rate_str), 4)


def cmd_inspect(args: argparse.Namespace) -> int:
    osv_paths = filter_osv_inputs(args.osv)
    cfg = D2MConfig.from_env()
    work_dir = cfg.cache_dir / "tmp"

    file_summaries: list[dict[str, Any]] = []
    for p in osv_paths:
        inv = probe_osv_file(p)
        fps = 0.0
        for s in inv["streams"]:
            if s["index"] in inv["video_fisheye_indices"]:
                fps = _parse_fps(s.get("r_frame_rate"))
                break
        tel = extract_telemetry_multi([p], work_dir)
        file_summaries.append(
            {
                "file_name": p.name,
                "size_mb": inv["size_mb"],
                "duration_s": inv["duration_s"],
                "fps_nominal": fps,
                "frame_count": tel["frame_count"],
                "video_fisheye_indices": inv["video_fisheye_indices"],
                "cam_meta_indices": inv["cam_meta_indices"],
                "cam_camd_indices": inv["cam_camd_indices"],
                "imu_total_samples": tel["imu_total_samples"],
                "imu_est_rate_hz": tel["imu_est_rate_hz"],
                "height_drift": tel["height_drift"],
                "anomalies": inv["anomalies"],
            }
        )

    payload = {"file_count": len(file_summaries), "files": file_summaries}
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== osv-extract inspect ===")
    for f in file_summaries:
        hd = f["height_drift"]
        print(f"File       : {f['file_name']} ({f['size_mb']:.2f} MB, {f['duration_s']} s, {f['fps_nominal']} fps)")
        print(f"Streams    : fisheye={f['video_fisheye_indices']} | djmd={f['cam_meta_indices']} | camd={f['cam_camd_indices']}")
        print(f"Telemetry  : {f['frame_count']} frames | IMU={f['imu_total_samples']} samples ({f['imu_est_rate_hz']} Hz)")
        print(f"HeightDrift: likely={hd['likely_indoor_drift']} | h_close={hd['start_end_horiz_m']} m | v_close={hd['start_end_vert_m']} m")
        if hd.get("warning"):
            print(f"  WARNING  : {hd['warning']}")
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    osv_paths = filter_osv_inputs(args.osv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = D2MConfig.from_env()
    work_dir = cfg.cache_dir / "tmp"

    # Probe source files
    source_infos: list[SourceFileInfo] = []
    first_inv = probe_osv_file(osv_paths[0])
    for p in osv_paths:
        inv = first_inv if p == osv_paths[0] else probe_osv_file(p)
        fps = 0.0
        nb_frames = 0
        for s in inv["streams"]:
            if s["index"] in inv["video_fisheye_indices"]:
                fps = _parse_fps(s.get("r_frame_rate"))
                nb_frames = int(s.get("nb_frames") or 0)
                break
        source_infos.append(
            SourceFileInfo(
                file_name=p.name,
                path=str(p),
                size_bytes=inv["size_bytes"],
                duration_s=float(inv["duration_s"] or 0.0),
                fps_nominal=fps,
                frame_count=nb_frames,
            )
        )

    # Decode telemetry + ~4 kHz IMU
    out_csv = out_dir / "telemetry.csv"
    out_imu = out_dir / "imu_highrate.npz"
    tel = extract_telemetry_multi(osv_paths, work_dir, out_imu_npz=out_imu)
    rows = tel["rows"]

    # Gyro Veto + adaptive keyframe selection
    gyro_stats = score_gyro_veto(rows, gyro_thresh_deg_s=args.gyro_thresh)
    kf_stats = select_keyframes(
        rows,
        start_s=args.start,
        end_s=args.end,
        min_baseline_m=args.min_baseline,
        min_angle_deg=args.min_angle,
        max_gap_s=args.max_gap,
    )
    write_telemetry_csv(rows, out_csv)

    selected_indices = kf_stats["selected_frame_indices"]
    if not selected_indices:
        raise RuntimeError("No keyframes selected in the requested window.")

    front_idx = first_inv["video_fisheye_indices"][0]
    rear_idx = first_inv["video_fisheye_indices"][1]
    meta_indices = first_inv["cam_meta_indices"]
    camd_indices = first_inv["cam_camd_indices"]

    # Extract raw unstitched dual-fisheye keyframes
    if len(osv_paths) == 1:
        demux = extract_dual_fisheye_keyframes(
            osv_paths[0],
            selected_indices,
            out_dir,
            work_dir,
            front_stream_idx=front_idx,
            rear_stream_idx=rear_idx,
            image_format=args.format,
            resize=args.resize,
            hwaccel=args.hwaccel,
            parallel_streams=args.parallel_streams,
        )
        front_map = demux["front_paths"]
        rear_map = demux["rear_paths"]
    else:
        # Multi-file extraction: map global frame indices to per-file local frame indices
        front_map, rear_map = {}, {}
        offset = 0
        for p, sinfo in zip(osv_paths, source_infos):
            local_sel = [g - offset for g in selected_indices if offset < g <= offset + sinfo.frame_count]
            if local_sel:
                part = extract_dual_fisheye_keyframes(
                    p, local_sel, out_dir, work_dir,
                    front_stream_idx=front_idx, rear_stream_idx=rear_idx,
                    image_format=args.format, resize=args.resize,
                    hwaccel=args.hwaccel, parallel_streams=args.parallel_streams,
                )
                for loc, fpath in part["front_paths"].items():
                    front_map[loc + offset] = fpath
                for loc, rpath in part["rear_paths"].items():
                    rear_map[loc + offset] = rpath
            offset += sinfo.frame_count

    # Build KeyframeEntry list for manifest.json (selected frames)
    kf_entries: list[KeyframeEntry] = []
    for r in rows:
        if not r.get("keyframe_selected"):
            continue
        fidx = int(r["frame"])
        pos = (
            (float(r["east_m"]), float(r["north_m"]), float(r["up_m"]))
            if r.get("east_m") is not None else None
        )
        att = (
            (float(r["att_w"]), float(r["att_x"]), float(r["att_y"]), float(r["att_z"]))
            if r.get("att_w") is not None else None
        )
        kf_entries.append(
            KeyframeEntry(
                frame_idx=fidx,
                t_us=int(r["t_us"]),
                t_s=float(r["t_s"]),
                front_path=front_map.get(fidx),
                rear_path=rear_map.get(fidx),
                enu_pos_m=pos,
                att_wxyz=att,
                iso=int(r["iso"]) if r.get("iso") is not None else None,
                omega_max_deg_s=float(r.get("omega_max_deg_s") or 0.0),
                omega_mean_deg_s=float(r.get("omega_mean_deg_s") or 0.0),
                omega_p95_deg_s=float(r.get("omega_p95_deg_s") or 0.0),
                vetoed=bool(r.get("vetoed")),
                veto_reason=r.get("veto_reason"),
                selected=True,
            )
        )

    camd_pkt_count = 0
    if camd_indices:
        for s in first_inv["streams"]:
            if s["index"] == camd_indices[0]:
                camd_pkt_count = int(s.get("nb_frames") or 0)
                break

    factory = read_factory_calibration(osv_paths[0], meta_indices[0])
    manifest = OSVManifest(
        source_files=source_infos,
        streams=StreamMap(
            front_video_idx=front_idx,
            rear_video_idx=rear_idx,
            cam_meta_idx=meta_indices[0],
            cam_meta_secondary_idx=meta_indices[1] if len(meta_indices) > 1 else None,
            cam_camd_idx=camd_indices[0] if camd_indices else None,
        ),
        height_drift=HeightDriftNotice.model_validate(tel["height_drift"]),
        calibration=CameraCalibrationInfo(
            source="dji_pano_dewarp" if factory else ("camd_present_unparsed" if camd_pkt_count > 0 else "uncalibrated"),
            has_factory_calibration=factory is not None,
            camd_packet_count=camd_pkt_count,
            notes="camd stream holds embedded MP4/dvtm_AVATA360.proto chunks (inspected in M1.P1; parsing deferred to M3).",
            top=factory[0] if factory else None,
            bottom=factory[1] if factory else None,
        ),
        imu_est_rate_hz=float(tel["imu_est_rate_hz"]),
        gps_present=False,
        slice_start_s=args.start,
        slice_end_s=args.end,
        raw_frame_count=kf_stats["window_raw_frames"],
        vetoed_count=kf_stats["window_vetoed_count"],
        selected_count=len(kf_entries),
        keyframes=kf_entries,
    )
    save_manifest(manifest, out_dir / "manifest.json")

    elapsed_s = time.perf_counter() - t_start
    plot_paths: list[str] = []
    if not args.no_plots:
        plot_paths = generate_diagnostic_plots(rows, out_dir, gyro_thresh_deg_s=args.gyro_thresh)
    write_inspection_report(manifest, kf_stats, gyro_stats, out_dir, elapsed_s=elapsed_s, plot_paths=plot_paths)

    print("=== osv-extract extract complete ===")
    print(f"Out dir    : {out_dir}")
    print(f"Keyframes  : {len(kf_entries)} / {kf_stats['window_raw_frames']} raw ({kf_stats['window_vetoed_count']} vetoed)")
    print(f"IMU rate   : {tel['imu_est_rate_hz']} Hz ({tel['imu_total_samples']} total samples)")
    print(f"Elapsed    : {elapsed_s:.2f} s | Peak VRAM: 0.0 MB")
    print(f"Manifest   : {out_dir / 'manifest.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="osv-extract",
        description="Standalone DJI Studio bypass: extract raw dual-fisheye keyframes + ~4 kHz IMU from .OSV files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect stream layout, IMU rate, and height-drift stats.")
    p_ins.add_argument("osv", nargs="+", type=Path, help="Path(s) to raw .OSV file(s).")
    p_ins.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    p_ins.set_defaults(func=cmd_inspect)

    p_ext = sub.add_parser("extract", help="Extract raw dual-fisheye keyframes, telemetry, IMU & manifest.json.")
    p_ext.add_argument("osv", nargs="+", type=Path, help="Path(s) to raw .OSV file(s) in flight order.")
    p_ext.add_argument("--out", required=True, type=Path, help="Output directory (recommend C:\\d2m_cache\\extracted\\...).")
    p_ext.add_argument("--start", type=float, default=None, help="Slice start time [s].")
    p_ext.add_argument("--end", type=float, default=None, help="Slice end time [s].")
    p_ext.add_argument("--gyro-thresh", type=float, default=120.0, help="Gyro Veto p95 angular velocity threshold [deg/s].")
    p_ext.add_argument("--min-baseline", type=float, default=0.5, help="Min displacement between keyframes [m].")
    p_ext.add_argument("--min-angle", type=float, default=15.0, help="Min rotation angle between keyframes [deg].")
    p_ext.add_argument("--max-gap", type=float, default=2.0, help="Max time gap between keyframes [s].")
    p_ext.add_argument("--format", choices=["jpg", "png"], default="jpg", help="Output image format.")
    p_ext.add_argument("--resize", type=int, default=None, help="Optional square resize (e.g. 1920).")
    p_ext.add_argument(
        "--hwaccel",
        choices=["auto", "cuda", "none"],
        default="auto",
        help="FFmpeg decode acceleration ('auto' uses CUDA nvdec when available with CPU fallback).",
    )
    p_ext.add_argument(
        "--parallel-streams",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extract front and rear fisheye streams in parallel (default: True).",
    )
    p_ext.add_argument("--no-plots", action="store_true", help="Skip diagnostic PNG plots.")
    p_ext.set_defaults(func=cmd_extract)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
