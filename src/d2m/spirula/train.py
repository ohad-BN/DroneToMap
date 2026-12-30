"""Runs Spirula Studio on one flight and saves its model the way our own engine does."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections import deque
from pathlib import Path
from typing import Any, Callable

from d2m.spirula.dataset import write_dataset
from d2m.spirula.levels import LEVELS
from d2m.spirula.release import VERSION, install

# "step  12001/50000 ( 24%)  splats 1000000  images/step: 1  [elapsed 4m02s | ETA 12m10s]  rgb_loss=0.02 ..."
_STEP = re.compile(r"^step\s+(\d+)/(\d+) \(\s*\d+%\)\s+splats (\d+).*?\| ETA ([^\]]+)\]")


def progress_line(line: str) -> str | None:
    """A step report of Spirula in the form our own engine reports, or None for any other line."""
    m = _STEP.match(line)
    return f"progress step={m[1]}/{m[2]} splats={m[3]} eta={m[4].strip().replace(' ', '')}" if m else None


def train_command(program: Path, data: Path, out: Path, quality: str, extra: list[str] | None = None) -> list[str]:
    """Spirula's own preset for 360 cameras and its own quality levels; the rest only says where things are."""
    level = LEVELS[quality]
    command = [
        str(program), "train", "360-camera", "--lang", "en",
        "--data", str(data), "--data-format", "nerfstudio",
        "--output-dir-prefix", str(out.parent), "--output-dir-name", out.name,
        "--quality", level.quality, "--speed", level.speed, "--cap-max", str(level.max_splats),
        # Our coordinates are the ones the flight path, the walls and the simulator use.
        "--scene-center", "none", "--relative-scale", "1",
        "--eval-mode", "filename", "--eval-lpips", "false",
        "--disable-viewer", "true", "--keep-viewer-alive", "false",
    ]
    if os.environ.get("D2M_SPIRULA_DEVICE"):
        command += ["--device", os.environ["D2M_SPIRULA_DEVICE"]]
    return command + (extra or [])


def run_spirula(command: list[str], on_line: Callable[[str], None]) -> None:
    tail: deque[str] = deque(maxlen=12)
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"
    ) as process:
        assert process.stdout is not None
        try:
            for raw in process.stdout:
                line = raw.rstrip()
                if line:
                    tail.append(line)
                    on_line(progress_line(line) or line)
        except BaseException:
            process.kill()
            raise
    if process.returncode != 0:
        said = "\n".join(tail)
        advice = (
            "\nThe graphics card ran out of memory. Choose a lower quality or a shorter part of the flight."
            if re.search(r"out of (device |host )?memory|OUT_OF_(DEVICE|HOST)_MEMORY", said, re.I) else ""
        )
        raise RuntimeError(f"Spirula Studio stopped (exit code {process.returncode}):\n{said}{advice}")


def _find_ply(folder: Path) -> Path:
    found = sorted(folder.glob("*.ply"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise RuntimeError(f"Spirula Studio finished without a model in {folder}.")
    return found[-1]


def save_scene(ply: Path, spirula_out: Path, manifest: Path, poses: Path, out: Path, quality: str, photos: dict[str, Any]) -> dict[str, Any]:
    """Our usual files from Spirula's: model, flight path, scene bundle, benchmark and summary."""
    from d2m.bench.schema import BenchmarkRecord, QualityMetrics, StageTimes, TrajectoryMetrics, save_benchmark
    from d2m.blindspots.visdom import load_ply_to_gaussian_model
    from d2m.gs.export import export_path_json, export_ply, export_scene_bundle_artifacts, export_splat
    from d2m.osv.schema import load_manifest
    from d2m.pose.schema import load_pose_manifest

    def read(name: str) -> dict[str, Any]:
        path = spirula_out / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    run, scores = read("run.json"), read("metrics.json")
    model = load_ply_to_gaussian_model(ply)
    ply_meta = export_ply(model, out / "splat.ply", min_opacity=0.005)
    splat_meta = export_splat(model, out / "scene.splat", min_opacity=0.005)
    pm, m1 = load_pose_manifest(poses), load_manifest(manifest)
    export_path_json(pm, out / "path.json")
    export_scene_bundle_artifacts(out, pm, engine="spirula", manifest_path=manifest)
    seconds = round(float(run.get("training_time_s") or scores.get("training_time") or 0.0), 1)
    memory = round(float(scores.get("engine_vram") or 0.0), 1)
    # The plain scores also count the corners and the drone, which were never trained on.
    psnr, ssim = (scores.get(f"avg_masked_{k}", scores.get(f"avg_{k}")) for k in ("psnr", "ssim"))
    name = m1.source_files[0].file_name if m1.source_files else manifest.parent.name
    save_benchmark(
        BenchmarkRecord(
            run_id=out.name, dataset=name, frame_count=len(pm.poses), slice_start_s=m1.slice_start_s, slice_end_s=m1.slice_end_s,
            stage_times=StageTimes(pose_s=float(pm.stats.elapsed_s), opt_s=seconds, total_s=round(float(pm.stats.elapsed_s) + seconds, 1)),
            quality=QualityMetrics(psnr_onpath_db=psnr, ssim_onpath=ssim),
            trajectory=TrajectoryMetrics(
                path_closure_horiz_m=pm.stats.path_closure_horiz_m, path_closure_vert_m=pm.stats.path_closure_vert_m,
                rot_consistency_deg=pm.stats.rot_consistency_deg, reproj_error_px=pm.stats.mean_reproj_px,
            ),
            gaussian_count=int(ply_meta["num_gaussians"]),
            export_size_mb=round((ply_meta["size_bytes"] + splat_meta["size_bytes"]) / 1024**2, 3),
            peak_vram_mb=memory, notes=f"Spirula Studio {run.get('spirula_version', VERSION)}, {quality}, photos {photos['size']} px",
        ),
        out / "train_benchmark.json",
    )
    summary = {
        "schema_version": "1.0", "run_id": out.name, "dataset": name, "engine": "spirula", "quality": quality,
        "camera_mode": "single_lens", "work_res": photos["size"], "photos": photos,
        "spirula": {k: run.get(k) for k in ("spirula_version", "device", "backend", "preset", "num_iterations", "num_splats")},
        # Scored by Spirula on whole fisheye photos: not comparable with our engine's scores, which are on crops.
        "scores": {k: v for k, v in scores.items() if k.startswith("avg_")},
        "train": {"total_iters": run.get("final_step"), "final_gaussians": ply_meta["num_gaussians"], "train_time_s": seconds, "peak_vram_mb": memory},
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_flight(
    manifest: Path | str,
    poses: Path | str,
    out: Path | str,
    *,
    quality: str = "best",
    drone_mask_path: Path | str | None = None,
    extra: list[str] | None = None,
    keep_work: bool = False,
    on_line: Callable[[str], None] = lambda line: print(f"[spirula] {line}", flush=True),
) -> dict[str, Any]:
    """Prepare the photos, train, and save the scene in *out*. The photos and Spirula's own files are removed at the end."""
    program = install(on_line)
    manifest, poses, out = Path(manifest).resolve(), Path(poses).resolve(), Path(out).resolve()
    work = out / "spirula_work"
    shutil.rmtree(work, ignore_errors=True)
    try:
        on_line("Preparing the photos")
        photos = write_dataset(manifest, poses, work / "data", size=LEVELS[quality].image_size, drone_mask_path=drone_mask_path)
        on_line(f"{photos['photos']} photos of {photos['size']} px, {photos['points']} starting points")
        result = work / "model"
        run_spirula(train_command(program, work / "data", result, quality, extra), on_line)
        summary = save_scene(_find_ply(result), result, manifest, poses, out, quality, photos)
    finally:
        if not keep_work:
            shutil.rmtree(work, ignore_errors=True)
    done = summary["train"]
    on_line(f"Done: {done['final_gaussians']} splats in {done['train_time_s']:.0f} s")
    return summary
