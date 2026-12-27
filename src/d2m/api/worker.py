"""Single-GPU VRAM-locked FIFO subprocess job orchestrator (M7.P2.2)."""
from __future__ import annotations

import json
import os
import queue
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

        if stage_name == "extract":
            if dataset_path is None:
                raise FileNotFoundError(f"Dataset path missing for '{job.dataset_name}'.")
            return resolve_cli_command("osv-extract", "d2m.cli.osv_extract") + [
                "extract",
                str(dataset_path),
                "--out",
                str(extract_dir),
                "--start",
                str(req.slice_start_s),
                "--end",
                str(req.slice_end_s),
                "--resize",
                "2560",
                "--no-plots",
            ]
        if stage_name == "depth":
            return resolve_cli_command("d2m-warp", "d2m.cli.warp_demo") + [
                "depth",
                str(extract_dir / "manifest.json"),
                "--out",
                str(depth_dir),
                "--work-res",
                str(req.work_res),
            ]
        if stage_name == "pose":
            depth_manifest = depth_dir / "depth_manifest.json"
            cmd = resolve_cli_command("d2m-pose", "d2m.cli.pose_solve") + [
                "solve",
                str(extract_dir / "manifest.json"),
                "--out",
                str(pose_dir),
                "--work-res",
                str(min(int(req.work_res), 1024)),
            ]
            if depth_manifest.is_file():
                cmd += ["--depth", str(depth_manifest)]
            return cmd
        if stage_name == "train":
            depth_manifest = depth_dir / "depth_manifest.json"
            dur_s = max(1.0, float(req.slice_end_s - req.slice_start_s))
            max_train_kfs = max(45, min(180, int(round(dur_s / 0.9))))
            cache_items = max(1536, max_train_kfs * 6 + 64)
            cmd = resolve_cli_command("d2m-train", "d2m.cli.train_gs") + [
                "run",
                str(extract_dir / "manifest.json"),
                "--poses",
                str(pose_dir / "poses.json"),
                "--out",
                str(train_dir),
                "--work-res",
                str(req.work_res),
                "--max-gaussians",
                str(req.max_gaussians),
                "--max-train-kfs",
                str(max_train_kfs),
                "--cache-items",
                str(cache_items),
                "--preload-cache",
            ]
            if depth_manifest.is_file():
                cmd += ["--depth", str(depth_manifest)]
            return cmd
        if stage_name == "blindspots":
            return resolve_cli_command("d2m-blindspots", "d2m.cli.blindspots") + [
                "refine",
                str(extract_dir / "manifest.json"),
                "--depth",
                str(depth_dir / "depth_manifest.json"),
                "--poses",
                str(pose_dir / "poses.json"),
                "--out",
                str(blindspots_dir),
                "--base-run",
                str(train_dir),
                "--work-res",
                str(req.work_res),
                "--max-gaussians",
                str(req.max_gaussians),
                "--repair-blindspots",
                "--repair-backend",
                req.repair_backend,
            ]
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
                not current_job.request.repair_blindspots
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
                    "[stage] Skipping 'depth' (unused by landmark-init pinhole/cubemap training).",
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

            exit_code = self._run_subprocess(job_id, cmd)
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
