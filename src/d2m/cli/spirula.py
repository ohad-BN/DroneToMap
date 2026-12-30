"""``d2m-spirula``: install, check and run Spirula Studio, the engine for every graphics card."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from d2m.spirula.levels import LEVELS
from d2m.spirula.release import SpirulaUnavailable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="d2m-spirula", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("install", help="Download the official program for this computer")
    sub.add_parser("check", help="Say whether this computer can train, and on which graphics card")
    run = sub.add_parser("train", help="Train a model from extracted keyframes and solved poses")
    run.add_argument("manifest", type=Path)
    run.add_argument("--poses", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--quality", choices=list(LEVELS), default="best")
    run.add_argument("--drone-mask-path", type=Path, default=None)
    run.add_argument("--keep-work", action="store_true", help="Keep the prepared photos and Spirula's own files")
    run.epilog = "Anything after -- is passed on to spirula train."
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index("--") if "--" in argv else len(argv)
    args, extra = build_parser().parse_args(argv[:cut]), argv[cut + 1 :]
    try:
        if args.command == "install":
            from d2m.spirula.release import install

            install()
            return 0
        if args.command == "check":
            from d2m.spirula.hardware import check

            result = check()
            print(f"{result.level}: {result.message}")
            for gpu in result.gpus:
                print(f"  {gpu.name} ({gpu.kind}, {gpu.memory_gb:g} GB){'' if gpu.usable else ': ' + str(gpu.problem)}")
            return 1 if result.level == "unsupported" else 0
        from d2m.spirula.train import train_flight

        train_flight(
            args.manifest, args.poses, args.out, quality=args.quality, drone_mask_path=args.drone_mask_path,
            keep_work=args.keep_work, extra=extra,
        )
        return 0
    except (SpirulaUnavailable, RuntimeError, ValueError, OSError) as exc:
        print(f"[spirula] {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
