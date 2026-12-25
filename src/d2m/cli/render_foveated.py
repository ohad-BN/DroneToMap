"""Standalone CLI: ``d2m-render`` — CUDA Foveated Renderer Benchmark & Preview (M6.P5)."""
from __future__ import annotations

import argparse
from pathlib import Path

from d2m.foveated.benchmark import run_flythrough_benchmark
from d2m.foveated.stream import FoveatedRenderSession


def _parse_res(spec: str) -> tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected WxH resolution (e.g. 1920x1080), got {spec!r}")
    return int(parts[0]), int(parts[1])


def cmd_bench(args: argparse.Namespace) -> int:
    print(
        f"[M6] Running {args.frames}-frame fly-through A/B benchmark ({args.camera_mode}) on {args.ply} ...",
        flush=True,
    )
    report = run_flythrough_benchmark(
        args.ply,
        args.path,
        args.out,
        num_frames=int(args.frames),
        camera_mode=args.camera_mode,
        fov_deg=float(args.fov),
        device=args.device,
    )
    print(
        f"\n=== M6 Foveated Benchmark ({report['gaussian_count']} GS | peak_vram={report['peak_vram_mb']:.1f} MB) ===",
        flush=True,
    )
    for res_key, stats in report["resolutions"].items():
        print(f"  [{res_key}]", flush=True)
        for mode in ("off", "balanced", "aggressive"):
            m = stats[mode]
            fov_s = f"{m['foveal_psnr_db']:.2f} dB" if m["foveal_psnr_db"] is not None else "ref"
            per_s = f"{m['periph_psnr_db']:.2f} dB" if m["periph_psnr_db"] is not None else "ref"
            print(
                f"    {mode:10s}: {m['fps_median']:6.1f} FPS (1%-low {m['fps_p1']:6.1f}) | "
                f"{m['frame_time_ms_median']:5.2f} ms | {m['speedup_vs_off']:.2f}x | "
                f"foveal={fov_s:9s} | periph={per_s}",
                flush=True,
            )
    print(f"  Comparison JPG : {report['comparison_image_path']}", flush=True)
    print(f"  Benchmark JSON : {report['benchmark_json']}", flush=True)
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    w, h = _parse_res(args.res)
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with FoveatedRenderSession.from_paths(args.ply, args.path, mode=args.mode, device=args.device) as sess:
        data, tel = sess.render_at_time(
            float(args.t),
            camera_mode=args.camera_mode,
            width=w,
            height=h,
            fov_deg=float(args.fov),
            show_debug_ring=bool(args.debug_ring),
            fmt="jpeg",
            quality=92,
        )
    out_p.write_bytes(data)
    print(
        f"[M6] Saved preview {out_p} | mode={tel['mode']} {w}x{h} | "
        f"gpu={tel['gpu_ms']:.2f} ms ({tel['fps_gpu_est']:.0f} FPS) | encode={tel['encode_ms']:.2f} ms",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2m-render",
        description="DroneToMap M6 CUDA foveated ('tunnel vision') renderer benchmark & preview CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_b = sub.add_parser("bench", help="Run automated fly-through OFF vs BALANCED vs AGGRESSIVE benchmark")
    p_b.add_argument("--ply", required=True, help="Path to splat.ply or scene.splat")
    p_b.add_argument("--path", required=True, help="Path to path.json")
    p_b.add_argument("--out", required=True, help="Output directory")
    p_b.add_argument("--frames", type=int, default=100)
    p_b.add_argument("--camera-mode", default="fpv", choices=["fpv", "chase", "overview"])
    p_b.add_argument("--fov", type=float, default=70.0)
    p_b.add_argument("--device", default="cuda:0")
    p_b.set_defaults(func=cmd_bench)

    p_p = sub.add_parser("preview", help="Render a single preview JPEG at timestamp t")
    p_p.add_argument("--ply", required=True)
    p_p.add_argument("--path", required=True)
    p_p.add_argument("--out", required=True)
    p_p.add_argument("--t", type=float, default=15.0)
    p_p.add_argument("--mode", default="balanced", choices=["off", "balanced", "aggressive"])
    p_p.add_argument("--res", default="1920x1080")
    p_p.add_argument("--fov", type=float, default=70.0)
    p_p.add_argument("--debug-ring", action="store_true")
    p_p.add_argument("--camera-mode", default="fpv", choices=["fpv", "chase", "overview"])
    p_p.add_argument("--device", default="cuda:0")
    p_p.set_defaults(func=cmd_preview)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
