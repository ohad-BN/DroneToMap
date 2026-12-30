"""Single-GPU VRAM-locked FIFO subprocess job orchestrator (M7.P2.2)."""
from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from d2m.api.schemas import JobCreateRequest, JobRecord, StageCheckpoint, StageName
from d2m.api.settings import APISettings
from d2m.api.store import JobStore
from d2m.api.tiers import (
    detect_free_disk_gb,
    detect_host_ram_mb,
    estimate_max_train_kfs,
    estimate_ram_mb,
    resolve_job_tier,
    resolve_ultra_plus_params,
    should_use_nvme_cache,
)
from d2m.vram import server_draws

DEFAULT_MIN_FREE_DISK_GB = 2.0
DEFAULT_WARN_FREE_DISK_GB = 15.0


def check_disk_preflight(
    cache_dir: Path | str,
    *,
    min_free_gb: float | None = None,
    warn_free_gb: float | None = None,
    free_gb_override: float | None = None,
) -> tuple[bool, float, str | None]:
    """Validate available disk space on *cache_dir* before starting a real job.

    Returns ``(ok, free_gb, message)``. When ``ok`` is ``False`` the caller
    should abort before invoking extraction/training; when ``ok`` is ``True``
    and ``message`` is not ``None``, emit a warning log.
    """
    if min_free_gb is None:
        raw_min = os.environ.get("D2M_MIN_FREE_DISK_GB", "").strip()
        try:
            min_free_gb = float(raw_min) if raw_min else DEFAULT_MIN_FREE_DISK_GB
        except ValueError:
            min_free_gb = DEFAULT_MIN_FREE_DISK_GB
    if warn_free_gb is None:
        raw_warn = os.environ.get("D2M_WARN_FREE_DISK_GB", "").strip()
        try:
            warn_free_gb = float(raw_warn) if raw_warn else DEFAULT_WARN_FREE_DISK_GB
        except ValueError:
            warn_free_gb = DEFAULT_WARN_FREE_DISK_GB

    free_gb = float(free_gb_override) if free_gb_override is not None else float(detect_free_disk_gb(cache_dir))
    if free_gb <= 0.0:
        return True, free_gb, None
    if free_gb < min_free_gb:
        return (
            False,
            free_gb,
            (
                f"Insufficient disk space on cache volume ({cache_dir}): "
                f"{free_gb:.2f} GB free < minimum {min_free_gb:.1f} GB. "
                "Free space or run scripts\\clean_cache.ps1 before launching a real job."
            ),
        )
    if free_gb < warn_free_gb:
        return (
            True,
            free_gb,
            (
                f"Low disk space on cache volume ({cache_dir}): "
                f"{free_gb:.2f} GB free (< recommended {warn_free_gb:.1f} GB). "
                "Consider running scripts\\clean_cache.ps1 if extraction fails."
            ),
        )
    return True, free_gb, None

PIPELINE_STAGES: tuple[StageName, ...] = (
    "extract",
    "depth",
    "pose",
    "train",
    "blindspots",
    "render_bench",
)

TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})

_MOCK_STAGE_SCRIPT = r"""
import json, pathlib, sys, time

stage = sys.argv[1]
stage_dir = pathlib.Path(sys.argv[2])
dataset_name = sys.argv[3]
job_id = sys.argv[4]
delay_s = float(sys.argv[5])
scene_ref_dir = pathlib.Path(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] else stage_dir

stage_dir.mkdir(parents=True, exist_ok=True)
print(f"[mock:{stage}] starting job={job_id} dataset={dataset_name}", flush=True)

steps = max(1, int(round(delay_s / 0.02)))
step_sleep = delay_s / steps if delay_s > 0 else 0.0
for i in range(steps):
    if step_sleep > 0:
        time.sleep(step_sleep)
    pct = int(((i + 1) / steps) * 100)
    if i == 0 or i == steps - 1 or (steps >= 4 and (i + 1) % max(1, steps // 2) == 0):
        print(f"[mock:{stage}] progress={pct}%", flush=True)

def _write_scene_artifacts(target: pathlib.Path, bench_name: str, fps_val):
    ply_path = target / "splat.ply"
    ply_path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n0 0 0\n",
        encoding="utf-8",
    )
    (target / "scene.splat").write_bytes(b"D2MSPLAT" * 64)
    path_payload = {
        "schema_version": "1.0",
        "enu_origin_m": [0.0, 0.0, 0.0],
        "frame_count": 10,
        "duration_s": 9.0,
        "total_length_m": 9.0,
        "frames": [
            {
                "frame_idx": idx,
                "t_s": float(idx),
                "pos": [float(idx), 0.0, 1.5],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
            for idx in range(10)
        ],
    }
    (target / "path.json").write_text(json.dumps(path_payload, indent=2), encoding="utf-8")
    bench = {
        "schema_version": "1.0",
        "run_id": f"{job_id}-{stage}",
        "dataset": dataset_name,
        "frame_count": 10,
        "slice_start_s": 0.0,
        "slice_end_s": 9.0,
        "stage_times": {
            "demux_s": 0.05,
            "depth_s": 0.05,
            "pose_s": 0.05,
            "opt_s": 0.05,
            "blindspots_s": 0.05 if stage == "blindspots" else 0.0,
            "export_s": 0.01,
            "total_s": 0.26,
        },
        "quality": {
            "psnr_onpath_db": 22.5,
            "ssim_onpath": 0.70,
            "lpips_onpath": None,
            "psnr_offpath_1_4m_db": 13.3,
        },
        "trajectory": {
            "path_closure_horiz_m": 0.1,
            "path_closure_vert_m": 0.05,
            "rot_consistency_deg": 0.2,
            "reproj_error_px": 0.65,
        },
        "render": {
            "fps_median": fps_val,
            "fps_p1": 210.0 if fps_val is not None else None,
            "frame_time_ms_median": 3.6 if fps_val is not None else None,
            "foveated_enabled": fps_val is not None,
            "foveal_psnr_db": 38.8 if fps_val is not None else None,
        },
        "gaussian_count": 1000,
        "export_size_mb": 0.01,
        "peak_vram_mb": 128.0,
        "notes": f"mock {stage}",
    }
    (target / bench_name).write_text(json.dumps(bench, indent=2), encoding="utf-8")

if stage == "extract":
    (stage_dir / "manifest.json").write_text(
        json.dumps({"dataset": dataset_name, "mock": True}), encoding="utf-8"
    )
elif stage == "depth":
    (stage_dir / "depth_manifest.json").write_text(
        json.dumps({"dataset": dataset_name, "mock": True}), encoding="utf-8"
    )
elif stage == "pose":
    (stage_dir / "poses.json").write_text(
        json.dumps({"dataset": dataset_name, "poses": [], "mock": True}), encoding="utf-8"
    )
elif stage == "train":
    _write_scene_artifacts(stage_dir, "train_benchmark.json", None)
elif stage == "blindspots":
    _write_scene_artifacts(stage_dir, "m5_benchmark.json", None)
elif stage == "render_bench":
    bench = {
        "schema_version": "1.0",
        "run_id": f"{job_id}-render_bench",
        "dataset": dataset_name,
        "frame_count": 10,
        "slice_start_s": 0.0,
        "slice_end_s": 9.0,
        "stage_times": {
            "demux_s": 0.05,
            "depth_s": 0.05,
            "pose_s": 0.05,
            "opt_s": 0.05,
            "blindspots_s": 0.05,
            "export_s": 0.01,
            "total_s": 0.26,
        },
        "quality": {
            "psnr_onpath_db": 22.5,
            "ssim_onpath": 0.70,
            "lpips_onpath": None,
            "psnr_offpath_1_4m_db": 13.3,
        },
        "trajectory": {
            "path_closure_horiz_m": 0.1,
            "path_closure_vert_m": 0.05,
            "rot_consistency_deg": 0.2,
            "reproj_error_px": 0.65,
        },
        "render": {
            "fps_median": 278.2,
            "fps_p1": 221.0,
            "frame_time_ms_median": 3.59,
            "foveated_enabled": True,
            "foveal_psnr_db": 38.79,
        },
        "gaussian_count": 1000,
        "export_size_mb": 0.01,
        "peak_vram_mb": 320.0,
        "notes": "mock render_bench",
    }
    (stage_dir / "m6_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    report = {
        "schema_version": "1.0",
        "scene_path": str((scene_ref_dir / "splat.ply").resolve()),
        "path_json": str((scene_ref_dir / "path.json").resolve()),
        "gaussian_count": 1000,
        "peak_vram_mb": 320.0,
        "resolutions": {
            "1920x1080": {
                "balanced": {"fps_median": 278.2, "foveal_psnr_db": 38.79}
            }
        },
    }
    (stage_dir / "m6_render_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

print(f"[mock:{stage}] completed", flush=True)
"""


def resolve_cli_command(cli_name: str, module_name: str) -> list[str]:
    """Resolve a sibling console script next to ``sys.executable``, falling back to ``-m``."""
    scripts_dir = Path(sys.executable).parent
    exe_name = f"{cli_name}.exe" if os.name == "nt" else cli_name
    candidate = scripts_dir / exe_name
    if candidate.is_file():
        return [str(candidate)]
    return [sys.executable, "-m", module_name]


def kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a worker subprocess and all of its child processes cleanly."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass
    else:
        try:
            # The stage runs in a session of its own, so this also reaches the engine it started.
            if os.getpgid(proc.pid) == proc.pid:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass


def remove_folder(folder: Path, tries: int = 10) -> bool:
    """Windows may hold the files of a program for a moment after it was stopped, so try again for a few seconds."""
    for attempt in range(tries):
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            return True
        if attempt < tries - 1:
            time.sleep(0.5)
    return False


def _compute_progress(stages: list[StageCheckpoint]) -> float:
    if not stages:
        return 100.0
    done = sum(1 for st in stages if st.status in {"completed", "skipped"})
    return round((done / len(stages)) * 100.0, 1)


def _find_stage(job: JobRecord, stage_name: StageName) -> StageCheckpoint:
    for st in job.stages:
        if st.name == stage_name:
            return st
    raise KeyError(f"Stage '{stage_name}' missing from job '{job.job_id}'")


class JobOrchestrator:
    """Single-GPU mutex FIFO orchestrator executing M1->M6 stages in isolated subprocesses."""

    def __init__(
        self,
        store: JobStore,
        settings: APISettings,
        *,
        before_gpu_acquire: Callable[[], None] | None = None,
        on_gpu_owner_change: Callable[[str | None], None] | None = None,
        mock_stage_delay_s: float = 0.05,
    ) -> None:
        self.store = store
        self.settings = settings
        self._before_gpu_acquire = before_gpu_acquire
        self._on_gpu_owner_change = on_gpu_owner_change
        self.mock_stage_delay_s = float(mock_stage_delay_s)

        self._gpu_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._cancel_requested: set[str] = set()
        self._dataset_paths: dict[str, Path] = {}
        self._active_job_id: str | None = None
        self._active_proc: subprocess.Popen[str] | None = None
        self._active_gpu_owner: str | None = None
        self._thread: threading.Thread | None = None
        self._stopping = False

    @property
    def active_gpu_owner(self) -> str | None:
        with self._state_lock:
            return self._active_gpu_owner

    def _set_gpu_owner(self, owner: str | None) -> None:
        with self._state_lock:
            self._active_gpu_owner = owner
        if self._on_gpu_owner_change is not None:
            self._on_gpu_owner_change(owner)

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stopping = False
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="d2m-job-orchestrator",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._state_lock:
            self._stopping = True
            active_id = self._active_job_id
            active_proc = self._active_proc
            if active_id is not None:
                self._cancel_requested.add(active_id)
            thread = self._thread
        if active_proc is not None:
            kill_process_tree(active_proc)
        self._queue.put(None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._state_lock:
            self._thread = None

    def enqueue(
        self,
        request: JobCreateRequest,
        *,
        dataset_path: Path | None = None,
    ) -> JobRecord:
        job_id = f"job-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        now = time.time()
        stages = [StageCheckpoint(name=name) for name in PIPELINE_STAGES]
        record = JobRecord(
            job_id=job_id,
            dataset_name=request.dataset_name,
            status="queued",
            current_stage=None,
            progress_pct=0.0,
            created_ts=now,
            updated_ts=now,
            mock_mode=request.mock_mode,
            request=request,
            stages=stages,
        )
        saved = self.store.save(record)
        if dataset_path is not None:
            with self._state_lock:
                self._dataset_paths[job_id] = Path(dataset_path)
        self.store.append_log(job_id, f"[queue] Enqueued job {job_id} for {request.dataset_name}")
        self._queue.put(job_id)
        return saved

    def cancel(self, job_id: str) -> JobRecord:
        rec = self.store.get(job_id)
        if rec is None:
            raise KeyError(f"Unknown job_id: '{job_id}'")
        if rec.read_only:
            raise ValueError(f"Imported run '{job_id}' is read-only and cannot be cancelled.")

        proc_to_kill: subprocess.Popen[str] | None = None
        with self._state_lock:
            self._cancel_requested.add(job_id)
            if self._active_job_id == job_id:
                proc_to_kill = self._active_proc

        if proc_to_kill is not None:
            self.store.append_log(job_id, f"[cancel] Terminating active process tree (pid={proc_to_kill.pid})")
            kill_process_tree(proc_to_kill)
            return self.store.get(job_id) or rec

        if rec.status == "queued":
            now = time.time()

            def _mark_cancelled(job: JobRecord) -> None:
                if job.status == "queued":
                    job.status = "cancelled"
                    job.current_stage = None
                    job.finished_ts = now
                    job.error = "Cancelled while queued."

            updated = self.store.update(job_id, _mark_cancelled)
            self.store.append_log(job_id, "[cancel] Cancelled queued job before execution.")
            return updated

        return rec

    def resume(self, job_id: str) -> JobRecord:
        rec = self.store.get(job_id)
        if rec is None:
            raise KeyError(f"Unknown job_id: '{job_id}'")
        if rec.read_only:
            raise ValueError(f"Imported run '{job_id}' is read-only and cannot be resumed.")
        if rec.status in {"queued", "running", "completed"}:
            raise ValueError(f"Job '{job_id}' in status '{rec.status}' cannot be resumed.")

        with self._state_lock:
            self._cancel_requested.discard(job_id)

        def _reset_incomplete(job: JobRecord) -> None:
            job.status = "queued"
            job.current_stage = None
            job.error = None
            job.finished_ts = None
            for stage in job.stages:
                if stage.status != "completed":
                    stage.status = "pending"
                    stage.started_ts = None
                    stage.finished_ts = None
                    stage.elapsed_s = None
                    stage.exit_code = None
                    stage.error = None
            job.progress_pct = _compute_progress(job.stages)

        updated = self.store.update(job_id, _reset_incomplete)
        self.store.append_log(job_id, f"[resume] Re-enqueued job {job_id}; completed stages will be skipped.")
        self._queue.put(job_id)
        return updated

    def wait_for_job(self, job_id: str, timeout: float = 30.0) -> JobRecord:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rec = self.store.get(job_id)
            if rec is None:
                raise KeyError(f"Unknown job_id: '{job_id}'")
            if rec.status in TERMINAL_STATUSES and self.active_gpu_owner != f"job:{job_id}":
                return rec
            time.sleep(0.02)
        raise TimeoutError(f"Timed out waiting for job '{job_id}' after {timeout:.1f}s.")

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                with self._state_lock:
                    if self._stopping:
                        return
                self._run_job(item)
            finally:
                self._queue.task_done()

    def _should_cancel(self, job_id: str) -> bool:
        with self._state_lock:
            return self._stopping or (job_id in self._cancel_requested)

    def _read_bench_psnr(self, bench_path: Path) -> float | None:
        if not bench_path.is_file():
            return None
        try:
            data = json.loads(bench_path.read_text(encoding="utf-8"))
            q = data.get("quality") if isinstance(data, dict) else None
            val = q.get("psnr_onpath_db") if isinstance(q, dict) else None
            return float(val) if val is not None else None
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return None

    def _active_scene_dir(self, job: JobRecord) -> Path:
        train_dir = self.store.stage_dir(job.job_id, "train")
        blindspots_dir = self.store.stage_dir(job.job_id, "blindspots")
        bs_ready = (blindspots_dir / "splat.ply").is_file() and (blindspots_dir / "path.json").is_file()
        tr_ready = (train_dir / "splat.ply").is_file() and (train_dir / "path.json").is_file()
        if not bs_ready:
            return train_dir
        if job.mock_mode or not tr_ready:
            return blindspots_dir
        # Non-degrading guard: never let legacy fisheye M5 overwrite a sharper M4 scene.
        tr_psnr = self._read_bench_psnr(train_dir / "train_benchmark.json")
        bs_psnr = self._read_bench_psnr(blindspots_dir / "m5_benchmark.json")
        if tr_psnr is not None and (bs_psnr is None or bs_psnr < tr_psnr):
            return train_dir
        return blindspots_dir

    def _build_stage_command(
        self,
        job: JobRecord,
        stage_name: StageName,
        stage_dir: Path,
        dataset_path: Path | None,
    ) -> list[str]:
        assert job.request is not None
        req = job.request
        if job.mock_mode:
            ref_dir = self._active_scene_dir(job)
            return [
                sys.executable,
                "-u",
                "-c",
                _MOCK_STAGE_SCRIPT,
                stage_name,
                str(stage_dir),
                job.dataset_name,
                job.job_id,
                str(self.mock_stage_delay_s),
                str(ref_dir),
            ]

        extract_dir = self.store.stage_dir(job.job_id, "extract")
        depth_dir = self.store.stage_dir(job.job_id, "depth")
        pose_dir = self.store.stage_dir(job.job_id, "pose")
        train_dir = self.store.stage_dir(job.job_id, "train")
        blindspots_dir = self.store.stage_dir(job.job_id, "blindspots")
        render_dir = self.store.stage_dir(job.job_id, "render_bench")

        native = req.engine_version in ("native", "spirula")  # both start from the same photos and poses

        if stage_name == "extract":
            if dataset_path is None:
                raise FileNotFoundError(f"Dataset path missing for '{job.dataset_name}'.")
            tier = resolve_job_tier(req)
            cmd = resolve_cli_command("osv-extract", "d2m.cli.osv_extract") + [
                "extract",
                str(dataset_path),
                "--out",
                str(extract_dir),
                "--start",
                str(req.slice_start_s),
                "--end",
                str(req.slice_end_s),
                "--resize",
                "3840" if native else str(tier.m1_resize),
                "--no-plots",
            ]
            if native or str(getattr(req, "engine_version", "v2")).lower() == "v2":
                cmd += ["--hwaccel", "auto"]
            if native and req.indoor:
                cmd += ["--min-baseline", "0.25", "--min-angle", "8", "--max-gap", "0.5"]
            return cmd
        if stage_name == "depth":
            tier = resolve_job_tier(req)
            return resolve_cli_command("d2m-warp", "d2m.cli.warp_demo") + [
                "depth",
                str(extract_dir / "manifest.json"),
                "--out",
                str(depth_dir),
                "--work-res",
                str(tier.m3_work_res if req.tier is not None else req.work_res),
            ]
        if stage_name == "pose" and native:
            return resolve_cli_command("d2m-pose", "d2m.cli.pose_solve") + [
                "solve",
                str(extract_dir / "manifest.json"),
                "--out",
                str(pose_dir),
            ]
        if stage_name == "pose":
            tier = resolve_job_tier(req)
            depth_manifest = depth_dir / "depth_manifest.json"
            pose_res = tier.m3_work_res if req.tier is not None else min(int(req.work_res), 1024)
            cmd = resolve_cli_command("d2m-pose", "d2m.cli.pose_solve") + [
                "solve",
                str(extract_dir / "manifest.json"),
                "--out",
                str(pose_dir),
                "--work-res",
                str(pose_res),
            ]
            if str(getattr(req, "engine_version", "v2")).lower() == "v2":
                cmd += ["--max-features", "4000", "--dense-landmarks-cap", "120000"]
            if depth_manifest.is_file():
                cmd += ["--depth", str(depth_manifest)]
            return cmd
        if stage_name == "train" and req.engine_version == "spirula":
            cmd = resolve_cli_command("d2m-spirula", "d2m.cli.spirula") + [
                "train",
                str(extract_dir / "manifest.json"),
                "--poses",
                str(pose_dir / "poses.json"),
                "--out",
                str(train_dir),
                "--quality",
                req.spirula_quality,
            ]
            drone_mask_path = pose_dir / "drone_mask.npz"
            if drone_mask_path.is_file():
                cmd += ["--drone-mask-path", str(drone_mask_path)]
            return cmd
        if stage_name == "train" and native:
            cmd = resolve_cli_command("d2m-train", "d2m.cli.train_gs") + [
                "run",
                str(extract_dir / "manifest.json"),
                "--poses",
                str(pose_dir / "poses.json"),
                "--out",
                str(train_dir),
                "--camera-mode",
                "single_lens",
                "--engine",
                "native",
                "--work-res",
                str(req.work_res),
                "--iters",
                str(req.iters),
                "--max-gaussians",
                str(req.max_gaussians),
            ]
            drone_mask_path = pose_dir / "drone_mask.npz"
            if drone_mask_path.is_file():
                cmd += ["--drone-mask-path", str(drone_mask_path)]
            return cmd
        if stage_name == "train":
            tier = resolve_job_tier(req)
            depth_manifest = depth_dir / "depth_manifest.json"
            dur_s = max(1.0, float(req.slice_end_s - req.slice_start_s))
            cam_mode = req.camera_mode
            is_up = tier.id == "ultra_plus"
            up = resolve_ultra_plus_params(dur_s) if is_up else None
            use_chunked = (
                bool(req.chunked) if req.chunked is not None else is_up
            ) and cam_mode == "single_lens"
            use_imp = (
                bool(req.importance_sampling) if req.importance_sampling is not None else is_up
            )

            eff_work_res = (
                int(up["work_res"])
                if (is_up and up is not None)
                else (tier.m4_work_res if req.tier is not None else int(req.work_res))
            )
            eff_max_gs = (
                int(up["max_total_gaussians"])
                if (is_up and up is not None)
                else (tier.max_gaussians if req.tier is not None else int(req.max_gaussians))
            )
            eff_iters = int(req.iters) if req.iters is not None else tier.iters
            eff_grow = float(req.grow_grad2d) if req.grow_grad2d is not None else tier.grow_grad2d
            eff_refine_every = int(req.refine_every) if req.refine_every is not None else tier.refine_every
            eff_reset_every = int(req.reset_every) if req.reset_every is not None else tier.reset_every
            eff_kfs = estimate_max_train_kfs(tier, dur_s)
            if cam_mode == "single_lens":
                cache_items = max(1024, eff_kfs * 10 + 64)
            elif cam_mode == "cubemap":
                cache_items = max(1536, eff_kfs * 6 + 64)
            else:
                cache_items = max(512, eff_kfs * 2 + 32)
            cmd = resolve_cli_command("d2m-train", "d2m.cli.train_gs") + [
                "run",
                str(extract_dir / "manifest.json"),
                "--poses",
                str(pose_dir / "poses.json"),
                "--out",
                str(train_dir),
                "--camera-mode",
                cam_mode,
                "--work-res",
                str(eff_work_res),
                "--iters",
                str(eff_iters),
                "--max-gaussians",
                str(eff_max_gs),
                "--grow-grad2d",
                str(eff_grow),
                "--refine-every",
                str(eff_refine_every),
                "--reset-every",
                str(eff_reset_every),
                "--max-train-kfs",
                str(eff_kfs),
                "--cache-items",
                str(cache_items),
                "--preload-cache",
            ]
            if use_chunked:
                cl_m = (
                    float(req.chunk_length_m)
                    if req.chunk_length_m is not None
                    else float(up["chunk_length_m"] if up is not None else 22.0)
                )
                ov_kfs = (
                    int(req.chunk_overlap_kfs)
                    if req.chunk_overlap_kfs is not None
                    else int(up["overlap_kfs"] if up is not None else 4)
                )
                c_max_gs = int(up["chunk_max_gaussians"] if up is not None else 1_100_000)
                c_iters = (
                    int(req.iters)
                    if req.iters is not None
                    else int(up["chunk_iters"] if up is not None else 7_500)
                )
                p_iters = int(up["polish_iters"] if up is not None else 1_000)
                cmd += [
                    "--chunked",
                    "--chunk-length-m",
                    str(cl_m),
                    "--chunk-overlap-kfs",
                    str(ov_kfs),
                    "--chunk-max-gaussians",
                    str(c_max_gs),
                    "--chunk-iters",
                    str(c_iters),
                    "--post-prune-polish",
                    str(p_iters),
                ]
                if str(getattr(req, "engine_version", "v2")).lower() == "v2":
                    cmd += ["--save-chunks-dir", str(train_dir / "chunks")]
            if use_imp:
                cmd += ["--importance-sampling"]
            from d2m.api.tiers import resolve_v2_cli_flags

            cmd += resolve_v2_cli_flags(
                tier.id,
                engine_version=str(getattr(req, "engine_version", "v2")),
                skybox=getattr(req, "skybox", None),
                appearance_mode=getattr(req, "appearance_mode", None),
                merge_mode=getattr(req, "merge_mode", None),
                use_chunked=use_chunked,
            )
            drone_mask_path = pose_dir / "drone_mask.npz"
            if cam_mode == "single_lens" and drone_mask_path.is_file():
                cmd += ["--drone-mask-path", str(drone_mask_path)]
            if depth_manifest.is_file():
                cmd += ["--depth", str(depth_manifest)]
            if cam_mode == "single_lens":
                if req.nvme_fallback is not None:
                    use_nvme = bool(req.nvme_fallback)
                else:
                    _ram_tot, ram_avail = detect_host_ram_mb()
                    est_ram = estimate_ram_mb(tier, dur_s, work_res=eff_work_res)
                    use_nvme = should_use_nvme_cache(est_ram, ram_avail)
                if use_nvme:
                    cmd += ["--nvme-cache-dir", str(train_dir / "crop_cache")]
            return cmd
        if stage_name == "blindspots":
            depth_manifest = depth_dir / "depth_manifest.json"
            drone_mask_path = pose_dir / "drone_mask.npz"
            cmd = resolve_cli_command("d2m-blindspots", "d2m.cli.blindspots") + [
                "refine",
                str(extract_dir / "manifest.json"),
                "--poses",
                str(pose_dir / "poses.json"),
                "--out",
                str(blindspots_dir),
                "--base-run",
                str(train_dir),
                "--camera-mode",
                req.camera_mode,
                "--work-res",
                str(resolve_job_tier(req).m4_work_res if req.tier is not None else req.work_res),
                "--max-gaussians",
                str(resolve_job_tier(req).max_gaussians if req.tier is not None else req.max_gaussians),
                "--hole-trigger",
                "0.015",
                "--repair-blindspots",
                "--repair-backend",
                req.repair_backend,
            ]
            if req.camera_mode == "single_lens" and drone_mask_path.is_file():
                cmd += ["--drone-mask-path", str(drone_mask_path)]
            if depth_manifest.is_file():
                cmd += ["--depth", str(depth_manifest)]
            return cmd
        if stage_name == "render_bench":
            active_scene = self._active_scene_dir(job)
            return resolve_cli_command("d2m-render", "d2m.cli.render_foveated") + [
                "bench",
                "--ply",
                str(active_scene / "splat.ply"),
                "--path",
                str(active_scene / "path.json"),
                "--out",
                str(render_dir),
                "--frames",
                "60",
            ]
        raise ValueError(f"Unsupported stage: {stage_name}")

    def _finalize_metrics(self, job: JobRecord) -> dict[str, Any]:
        metrics = dict(job.metrics)
        active_scene = self._active_scene_dir(job)
        ply_path = active_scene / "splat.ply"
        splat_path = active_scene / "scene.splat"
        path_json = active_scene / "path.json"
        if ply_path.is_file():
            metrics["scene_path"] = str(ply_path.resolve())
        if splat_path.is_file():
            metrics["splat_path"] = str(splat_path.resolve())
        if path_json.is_file():
            metrics["path_json"] = str(path_json.resolve())

        if job.request is not None:
            metrics["camera_mode"] = job.request.camera_mode
            metrics["tier"] = resolve_job_tier(job.request).id

        poses_json = self.store.stage_dir(job.job_id, "pose") / "poses.json"
        if poses_json.is_file():
            try:
                p_data = json.loads(poses_json.read_text(encoding="utf-8"))
                p_stats = p_data.get("stats") if isinstance(p_data, dict) else None
                if isinstance(p_stats, dict):
                    for key in ("sampson_median_px", "sampson_p90_px", "cross_lens_overlap_px"):
                        val = p_stats.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            metrics[key] = float(val)
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                pass

        train_summary = self.store.stage_dir(job.job_id, "train") / "train_summary.json"
        if train_summary.is_file():
            try:
                t_data = json.loads(train_summary.read_text(encoding="utf-8"))
                if isinstance(t_data, dict):
                    if isinstance(t_data.get("camera_mode"), str):
                        metrics["camera_mode"] = t_data["camera_mode"]
                    for key in ("exp_matched_psnr_db", "exp_matched_ssim", "sampson_median_px", "cross_lens_overlap_px"):
                        val = t_data.get(key)
                        if isinstance(val, (int, float)) and not isinstance(val, bool):
                            metrics[key] = float(val)
                    ev = t_data.get("eval_summary")
                    if isinstance(ev, dict):
                        if metrics.get("exp_matched_psnr_db") is None and ev.get("mean_psnr_exp_matched_db") is not None:
                            metrics["exp_matched_psnr_db"] = float(ev["mean_psnr_exp_matched_db"])
                        if metrics.get("exp_matched_ssim") is None and ev.get("mean_ssim_exp_matched") is not None:
                            metrics["exp_matched_ssim"] = float(ev["mean_ssim_exp_matched"])
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                pass

        render_bench = self.store.stage_dir(job.job_id, "render_bench") / "m6_benchmark.json"
        bs_bench = self.store.stage_dir(job.job_id, "blindspots") / "m5_benchmark.json"
        tr_bench = self.store.stage_dir(job.job_id, "train") / "train_benchmark.json"
        for cand in (render_bench, bs_bench, tr_bench):
            if cand.is_file():
                metrics["benchmark_json"] = str(cand.resolve())
                try:
                    data = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        gc = data.get("gaussian_count")
                        if isinstance(gc, int) and not isinstance(gc, bool):
                            metrics["gaussian_count"] = gc
                        quality = data.get("quality")
                        if isinstance(quality, dict) and quality.get("psnr_onpath_db") is not None:
                            metrics["psnr_onpath_db"] = float(quality["psnr_onpath_db"])
                        render = data.get("render")
                        if isinstance(render, dict) and render.get("fps_median") is not None:
                            metrics["fps_median"] = float(render["fps_median"])
                except (OSError, json.JSONDecodeError, ValueError):
                    pass
                break
        return metrics

    def _run_job(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job is None or job.read_only or job.status != "queued":
            return
        if self._should_cancel(job_id):
            now = time.time()
            self.store.update(
                job_id,
                lambda j: (
                    setattr(j, "status", "cancelled"),
                    setattr(j, "finished_ts", now),
                    setattr(j, "current_stage", None),
                ),
            )
            return

        if self._before_gpu_acquire is not None:
            try:
                self._before_gpu_acquire()
            except Exception as exc:
                self.store.append_log(job_id, f"[warn] before_gpu_acquire hook failed: {exc}")

        with self._gpu_lock:
            self._set_gpu_owner(f"job:{job_id}")
            with self._state_lock:
                self._active_job_id = job_id
                self._active_proc = None
            try:
                self._execute_job_locked(job_id)
            finally:
                with self._state_lock:
                    self._active_job_id = None
                    self._active_proc = None
                self._set_gpu_owner(None)

    def _execute_job_locked(self, job_id: str) -> None:
        job = self.store.update(
            job_id,
            lambda j: (
                setattr(j, "status", "running"),
                setattr(j, "started_ts", j.started_ts or time.time()),
                setattr(j, "error", None),
            ),
        )
        assert job.request is not None

        dataset_path: Path | None = None
        with self._state_lock:
            dataset_path = self._dataset_paths.get(job_id)
        if not job.mock_mode and dataset_path is None:
            try:
                from d2m.api.app import resolve_dataset_path

                _src, dataset_path = resolve_dataset_path(self.settings, job.dataset_name)
                with self._state_lock:
                    self._dataset_paths[job_id] = dataset_path
            except Exception as exc:
                now = time.time()
                self.store.append_log(job_id, f"[error] Could not resolve dataset: {exc}")
                self.store.update(
                    job_id,
                    lambda j: (
                        setattr(j, "status", "failed"),
                        setattr(j, "error", str(exc)),
                        setattr(j, "finished_ts", now),
                        setattr(j, "current_stage", None),
                    ),
                )
                return

        if not job.mock_mode:
            disk_ok, _free_gb, disk_msg = check_disk_preflight(self.settings.cache_dir)
            if not disk_ok:
                now = time.time()
                self.store.append_log(job_id, f"[error] {disk_msg}")
                self.store.update(
                    job_id,
                    lambda j: (
                        setattr(j, "status", "failed"),
                        setattr(j, "error", disk_msg),
                        setattr(j, "finished_ts", now),
                        setattr(j, "current_stage", None),
                    ),
                )
                return
            if disk_msg:
                self.store.append_log(job_id, f"[warn] {disk_msg}")

        for stage_name in PIPELINE_STAGES:
            current_job = self.store.get(job_id)
            if current_job is None:
                return
            stage_cp = _find_stage(current_job, stage_name)

            if self._should_cancel(job_id):
                now = time.time()
                self.store.append_log(job_id, "[cancel] Job cancelled between stages.")
                self.store.update(
                    job_id,
                    lambda j: (
                        setattr(j, "status", "cancelled"),
                        setattr(j, "current_stage", None),
                        setattr(j, "finished_ts", now),
                    ),
                )
                return

            if stage_cp.status == "completed":
                self.store.append_log(job_id, f"[resume] Skipping completed stage '{stage_name}'")
                continue

            if stage_name == "depth" and not current_job.mock_mode and (
                current_job.request.camera_mode in ("single_lens", "cubemap")
                or not current_job.request.repair_blindspots
                or current_job.request.repair_backend == "none"
            ):
                now = time.time()

                def _skip_depth(j: JobRecord, sn: StageName = stage_name) -> None:
                    st = _find_stage(j, sn)
                    st.status = "skipped"
                    st.started_ts = now
                    st.finished_ts = now
                    st.elapsed_s = 0.0
                    st.exit_code = 0
                    j.progress_pct = _compute_progress(j.stages)

                self.store.update(job_id, _skip_depth)
                self.store.append_log(
                    job_id,
                    "[stage] Skipping 'depth' (unused by M9/M10 single_lens & cubemap training).",
                )
                continue

            if stage_name == "blindspots" and (
                not current_job.request.repair_blindspots
                or current_job.request.repair_backend == "none"
            ):
                now = time.time()

                def _skip_stage(j: JobRecord, sn: StageName = stage_name) -> None:
                    st = _find_stage(j, sn)
                    st.status = "skipped"
                    st.started_ts = now
                    st.finished_ts = now
                    st.elapsed_s = 0.0
                    st.exit_code = 0
                    j.progress_pct = _compute_progress(j.stages)

                self.store.update(job_id, _skip_stage)
                self.store.append_log(job_id, "[stage] Skipping 'blindspots' (disabled by request).")
                continue

            stage_dir = self.store.stage_dir(job_id, stage_name)
            stage_dir.mkdir(parents=True, exist_ok=True)
            cmd = self._build_stage_command(current_job, stage_name, stage_dir, dataset_path)
            stage_start = time.time()

            def _mark_stage_running(
                j: JobRecord,
                sn: StageName = stage_name,
                sd: Path = stage_dir,
            ) -> None:
                st = _find_stage(j, sn)
                st.status = "running"
                st.started_ts = stage_start
                st.finished_ts = None
                st.error = None
                st.output_dir = str(sd.resolve())
                j.current_stage = sn

            self.store.update(job_id, _mark_stage_running)
            self.store.append_log(job_id, f"[stage:{stage_name}] START cmd={cmd}")

            try:
                exit_code = self._run_subprocess(job_id, cmd)
            finally:
                if stage_name == "train":
                    # Several GB, left behind when the stage was cancelled or crashed.
                    for temporary in (stage_dir / "crop_cache", stage_dir / "spirula_work"):
                        if temporary.exists():
                            result = "Removed" if remove_folder(temporary) else "[warn] Could not remove all"
                            self.store.append_log(job_id, f"[stage:train] {result} temporary files at {temporary}")
            stage_end = time.time()
            elapsed_s = round(stage_end - stage_start, 3)

            if self._should_cancel(job_id):
                def _mark_cancelled(j: JobRecord, sn: StageName = stage_name) -> None:
                    st = _find_stage(j, sn)
                    st.status = "failed"
                    st.finished_ts = stage_end
                    st.elapsed_s = elapsed_s
                    st.exit_code = exit_code
                    st.error = "Cancelled by user."
                    j.status = "cancelled"
                    j.current_stage = None
                    j.finished_ts = stage_end
                    j.error = "Cancelled by user."

                self.store.update(job_id, _mark_cancelled)
                self.store.append_log(job_id, f"[cancel] Job cancelled during stage '{stage_name}'.")
                return

            if exit_code != 0:
                err_msg = f"Stage '{stage_name}' exited with code {exit_code}."

                def _mark_failed(j: JobRecord, sn: StageName = stage_name) -> None:
                    st = _find_stage(j, sn)
                    st.status = "failed"
                    st.finished_ts = stage_end
                    st.elapsed_s = elapsed_s
                    st.exit_code = exit_code
                    st.error = err_msg
                    j.status = "failed"
                    j.current_stage = None
                    j.finished_ts = stage_end
                    j.error = err_msg

                self.store.update(job_id, _mark_failed)
                self.store.append_log(job_id, f"[stage:{stage_name}] FAILED exit_code={exit_code}")
                return

            def _mark_completed(
                j: JobRecord,
                sn: StageName = stage_name,
            ) -> None:
                st = _find_stage(j, sn)
                st.status = "completed"
                st.finished_ts = stage_end
                st.elapsed_s = elapsed_s
                st.exit_code = 0
                j.progress_pct = _compute_progress(j.stages)

            self.store.update(job_id, _mark_completed)
            self.store.append_log(job_id, f"[stage:{stage_name}] COMPLETED in {elapsed_s:.2f}s")

        done_job = self.store.get(job_id)
        if done_job is None:
            return
        if not done_job.mock_mode:
            self._add_extras(done_job)
        final_metrics = self._finalize_metrics(done_job)
        finished = time.time()

        def _mark_job_done(j: JobRecord) -> None:
            j.status = "completed"
            j.current_stage = None
            j.progress_pct = 100.0
            j.finished_ts = finished
            j.metrics = final_metrics
            j.error = None

        self.store.update(job_id, _mark_job_done)
        self.store.append_log(job_id, f"[done] Job {job_id} completed successfully.")

    def _add_extras(self, job: JobRecord) -> None:
        """What a trained model gets on top. Cancelling now skips the rest and keeps the model."""
        steps = (
            self._remove_haze,  # first: the other steps read the cleaned model
            self._build_collision_grid,
            self._build_reliability_map,
            self._build_floor_plan,
            self._plan_reflight,  # uses the grid, the reliability map and the floor plan
            self._make_video,
        )
        if not server_draws():
            steps = (self._build_collision_grid,)
            self.store.append_log(
                job.job_id,
                "[extras] Building CPU TSDF/ESDF collisions, hallway-safe hitboxes, and 3D Hologram points. "
                "Reliability map, floor plan, re-flight plan and video need an NVIDIA card; skipped.",
            )
        for step in steps:
            if self._should_cancel(job.job_id):
                self.store.append_log(job.job_id, "[cancel] The model is finished and kept; the remaining extras were skipped.")
                return
            step(job)

    def _remove_haze(self, job: JobRecord) -> None:
        """Take out faint splats that hang in the air. Without it the model is only hazier."""
        if job.request is None or job.request.camera_mode != "single_lens":
            return
        if job.request.engine_version == "spirula":  # its result stays exactly as Spirula made it
            return
        poses = self.store.stage_dir(job.job_id, "pose") / "poses.json"
        cmd = resolve_cli_command("d2m-train", "d2m.cli.train_gs") + ["defog", str(self._active_scene_dir(job)), "--poses", str(poses)]
        code = self._run_subprocess(job.job_id, cmd)
        if code != 0:
            self.store.append_log(job.job_id, f"[warn] Haze was not removed (exit code {code}).")

    def _build_collision_grid(self, job: JobRecord) -> None:
        """Build TSDF/ESDF collision physics, hallway-safe OBB hitboxes, and D2MP hologram points.

        Uses GPU when available and falls back automatically to pure CPU on macOS / Linux / AMD / Intel.
        Leaves Spirula's ``splat.ply`` completely unmodified.
        """
        scene = self._active_scene_dir(job)
        base_cmd = resolve_cli_command("d2m-collision", "d2m.collision.cli")
        code = self._run_subprocess(job.job_id, base_cmd + ["build", str(scene), "--extract-objects"])
        if code != 0:
            self.store.append_log(job.job_id, f"[warn] No collision grid (exit code {code}): the simulator will fly through walls.")
        if self._should_cancel(job.job_id):
            return
        holo_code = self._run_subprocess(job.job_id, base_cmd + ["hologram", str(scene)])
        if holo_code != 0:
            self.store.append_log(job.job_id, f"[warn] No hologram point cloud (exit code {holo_code}).")
        if self._should_cancel(job.job_id):
            return
        tac_code = self._run_subprocess(job.job_id, base_cmd + ["tactical-map", str(scene)])
        if tac_code != 0:
            self.store.append_log(job.job_id, f"[warn] No tactical minimap (exit code {tac_code}).")
        if self._should_cancel(job.job_id):
            return
        dio_code = self._run_subprocess(job.job_id, base_cmd + ["diorama", str(scene)])
        if dio_code != 0:
            self.store.append_log(job.job_id, f"[warn] No 3DGS diorama splat (exit code {dio_code}).")

    def _build_reliability_map(self, job: JobRecord) -> None:
        """Let the viewer show which parts match the photos. Without it only that view is missing."""
        if job.request is None or job.request.camera_mode != "single_lens":
            return
        poses = self.store.stage_dir(job.job_id, "pose") / "poses.json"
        cmd = resolve_cli_command("d2m-train", "d2m.cli.train_gs") + ["reliability", str(self._active_scene_dir(job)), "--poses", str(poses)]
        code = self._run_subprocess(job.job_id, cmd)
        if code != 0:
            self.store.append_log(job.job_id, f"[warn] No reliability map (exit code {code}).")

    def _build_floor_plan(self, job: JobRecord) -> None:
        """A picture from above, without the ceiling. A scene with no floor under the drone has none."""
        cmd = resolve_cli_command("d2m-train", "d2m.cli.train_gs") + ["floor-plan", str(self._active_scene_dir(job))]
        code = self._run_subprocess(job.job_id, cmd)
        if code != 0:
            self.store.append_log(job.job_id, f"[warn] No floor plan (exit code {code}).")

    def _plan_reflight(self, job: JobRecord) -> None:
        """Suggest where to film again. Models without a reliability map have no suggestions."""
        if job.request is None or job.request.camera_mode != "single_lens":
            return
        cmd = resolve_cli_command("d2m-train", "d2m.cli.train_gs") + ["reflight", str(self._active_scene_dir(job))]
        code = self._run_subprocess(job.job_id, cmd)
        if code != 0:
            self.store.append_log(job.job_id, f"[warn] No re-flight suggestions (exit code {code}).")

    def _make_video(self, job: JobRecord) -> None:
        """A flight through the finished scene. The scene is complete without it."""
        cmd = resolve_cli_command("d2m-render", "d2m.cli.render_foveated") + ["video", str(self._active_scene_dir(job))]
        code = self._run_subprocess(job.job_id, cmd)
        if code != 0:
            self.store.append_log(job.job_id, f"[warn] No fly-through video (exit code {code}).")

    def _run_subprocess(self, job_id: str, cmd: list[str]) -> int:
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["D2M_CACHE_DIR"] = str(self.settings.cache_dir)
        env.setdefault("HF_HOME", str(self.settings.cache_dir / "hf_cache"))

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
            start_new_session=os.name != "nt",
            env=env,
        )
        with self._state_lock:
            self._active_proc = proc

        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self.store.append_log(job_id, line.rstrip("\r\n"))
            return int(proc.wait())
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            with self._state_lock:
                if self._active_proc is proc:
                    self._active_proc = None
