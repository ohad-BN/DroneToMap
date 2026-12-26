"""Standalone CLI: ``d2m-api`` — FastAPI server launcher & OpenAPI exporter (M7.P5.1)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from d2m.api.app import create_app
from d2m.api.settings import APISettings
from d2m.check_env import check_gsplat_opacity_reset
from d2m.vram import HARD_VRAM_LIMIT_MB, vram_snapshot


def _print_banner(settings: APISettings, host: str, port: int) -> None:
    snap = vram_snapshot()
    gsplat_info = check_gsplat_opacity_reset()
    display_host = "localhost" if host in {"127.0.0.1", "0.0.0.0"} else host
    print("=== DroneToMap 360MoreBetter API ===", flush=True)
    if snap["cuda_available"]:
        print(
            f"GPU     : {snap['device_name']} | "
            f"free={snap['free_mb']:.0f} / total={snap['total_mb']:.0f} MB "
            f"(cap={HARD_VRAM_LIMIT_MB:.0f} MB)",
            flush=True,
        )
    else:
        print("GPU     : CUDA unavailable (CPU-only mode)", flush=True)
    print(
        f"gsplat  : {gsplat_info.get('version')} | "
        f"opacity_reset={gsplat_info.get('status')}",
        flush=True,
    )
    print(f"Cache   : {settings.cache_dir}", flush=True)
    print(f"Data    : {settings.data_dir}", flush=True)
    print(f"Runs    : {settings.runs_dir}", flush=True)
    print(f"Docs UI : http://{display_host}:{port}/docs", flush=True)
    print(f"Health  : http://{display_host}:{port}/api/health", flush=True)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn  # type: ignore[import-not-found]

    settings = APISettings.from_env()
    settings.ensure_dirs()
    _print_banner(settings, args.host, int(args.port))

    if args.reload:
        uvicorn.run(
            "d2m.api.app:create_app",
            factory=True,
            host=args.host,
            port=int(args.port),
            reload=True,
            log_level=args.log_level,
        )
    else:
        app = create_app(settings)
        uvicorn.run(
            app,
            host=args.host,
            port=int(args.port),
            log_level=args.log_level,
        )
    return 0


def cmd_openapi(args: argparse.Namespace) -> int:
    settings = APISettings.from_env()
    app = create_app(settings)
    spec = app.openapi()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[d2m-api] Exported OpenAPI {spec.get('openapi')} spec to {out_path}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="d2m-api",
        description="DroneToMap FastAPI REST & WebSocket backend service.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the uvicorn FastAPI server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    p_serve.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug"],
        help="Uvicorn log level (default: info).",
    )
    p_serve.set_defaults(func=cmd_serve)

    p_oa = sub.add_parser("openapi", help="Export frozen OpenAPI JSON schema for M8 frontend.")
    p_oa.add_argument(
        "--out",
        type=Path,
        default=Path("docs/api/openapi.json"),
        help="Output path for openapi.json (default: docs/api/openapi.json).",
    )
    p_oa.set_defaults(func=cmd_openapi)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
