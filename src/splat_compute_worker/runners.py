"""Job execution backends: MockRunner (for tests/UI dev) and LocalCUDARunner (Linux NVIDIA)."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tarfile
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

from .preview import (
    export_compact_gsplat_preview_ply,
    write_sh0_preview_ply,
    write_sparse_points_as_splat_ply,
)
from .protocol import PROTOCOL_VERSION, TERMINAL_STATES, redact_secrets, utc_now_iso
from .refine import (
    ENHANCER_REGISTRY,
    REFINE_MODEL_REGISTRY,
    build_fill_angles_trajectories,
    build_repair_candidate_cameras,
    camera_center_from_w2c,
    clear_cuda_cache,
    compute_surface_obb_plane_loss,
    create_enhancer,
    descriptors_for_models,
    execute_sequential_refine_rounds,
    get_cuda_vram_stats,
    is_cuda_enhancer_installed,
    load_ply_to_gsplat_params,
    parse_env_refine_models,
    parse_ply_header,
    reconcile_matched_holdout_eval,
    reset_cuda_peak_memory_stats,
    run_with_oom_resolution_backoff,
    save_gsplat_params_to_ply,
    select_distill_view_step,
    should_use_real_view,
    split_holdout_indices,
    tag_ply_copy,
)
from .store import JobRecord, JobStore

_STAGE_INITIAL_PHASE = {
    "reconstruct": "reconstructing",
    "train": "training",
    "refine": "refining",
}


def query_nvidia_gpu() -> dict[str, Any] | None:
    """Query local NVIDIA GPU telemetry via nvidia-smi if available."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "deviceName": parts[0],
            "driverVersion": parts[1],
            "utilizationPercent": float(parts[2]),
            "vramUsedBytes": int(float(parts[3]) * 1024 * 1024),
            "vramTotalBytes": int(float(parts[4]) * 1024 * 1024),
        }
    except Exception:
        return None


def _tiny_ppm_or_jpeg(path: Path, r: int, g: int, b: int) -> str:
    """Write a valid small preview image (JPEG if Pillow available, else minimal PNG)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        img = Image.new("RGB", (160, 90), (r, g, b))
        img.save(path, format="JPEG", quality=85)
        return "image/jpeg"
    except Exception:
        # Valid minimal 1x1 PNG fallback so tests work with zero third-party deps.
        import struct
        import zlib

        def _chunk(tag: bytes, payload: bytes) -> bytes:
            return (
                struct.pack("!I", len(payload))
                + tag
                + payload
                + struct.pack("!I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
            )

        raw = b"\x00" + bytes([r & 255, g & 255, b & 255])
        ihdr = struct.pack("!IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw))
            + _chunk(b"IEND", b"")
        )
        path.write_bytes(png)
        return "image/png"


class JobRunner(ABC):
    """Abstract executor started by the HTTP server on POST /v1/jobs/{id}/start."""

    provider_name: str = "generic"

    def __init__(self, store: JobStore, *, max_concurrent_jobs: int = 1) -> None:
        self.store = store
        self._cancel_events: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        self._concurrency_sem = threading.Semaphore(max(1, int(max_concurrent_jobs)))
        self.log_event: Any = None

    def _log_job_event(self, event: str, job_id: str, **extra: Any) -> None:
        cb = self.log_event
        if callable(cb):
            try:
                cb({"event": event, "jobId": job_id, **extra})
            except Exception:
                pass

    def _protected_job_ids(self) -> set[str]:
        return set()

    def enabled_refine_models(self) -> list[str]:
        """Return enabled/installed refine model IDs advertised in GET /v1/health."""
        return []

    def refine_model_descriptors(self) -> list[dict[str, Any]]:
        return descriptors_for_models(self.enabled_refine_models())

    def health_metadata(self) -> dict[str, Any]:
        refine_models = self.enabled_refine_models()
        return {
            "ok": True,
            "provider": self.provider_name,
            "gpu": query_nvidia_gpu(),
            "capabilities": {
                "reconstruct": True,
                "glomap": True,
                "train": True,
                "refine": refine_models,
                "previewSplat": True,
                "previewRenders": True,
                "resumableUpload": True,
                "rangeDownload": True,
                "sseEvents": True,
            },
            "refineModels": descriptors_for_models(refine_models),
        }

    def status_metadata(self, *, force_refresh: bool = False) -> dict[str, Any]:
        return {
            "ok": True,
            "authValid": True,
            "protocolVersion": PROTOCOL_VERSION,
            "provider": self.provider_name,
        }

    def start(self, job_id: str) -> None:
        with self._lock:
            rec = self.store.get_job(job_id)
            if rec is None or rec.state in TERMINAL_STATES:
                return
            existing = self._threads.get(job_id)
            if existing is not None and existing.is_alive():
                return
            cancel_ev = threading.Event()
            self._cancel_events[job_id] = cancel_ev
            thread = threading.Thread(
                target=self._run_wrapper,
                args=(job_id, cancel_ev),
                name=f"splat-job-{job_id[:8]}",
                daemon=True,
            )
            self._threads[job_id] = thread
            self.store.mark_state(job_id, "queued", message="Queued for execution")
            self._log_job_event("job_queued", job_id, stage=rec.submission["stage"])
            thread.start()

    def cancel(self, job_id: str) -> None:
        with self._lock:
            cancel_ev = self._cancel_events.get(job_id)
            if cancel_ev is not None:
                cancel_ev.set()
        self.on_cancel_requested(job_id)

    def on_cancel_requested(self, job_id: str) -> None:
        """Hook for subclasses to interrupt subprocesses or stop remote VMs."""

    def shutdown(self, *, join_timeout: float = 5.0) -> None:
        """Cancel active jobs cleanly on server exit and wait briefly for cleanup."""
        with self._lock:
            ids = list(self._cancel_events.keys())
            threads = list(self._threads.values())
        for jid in ids:
            self.cancel(jid)
        deadline = time.monotonic() + max(0.0, join_timeout)
        for thread in threads:
            if thread is threading.current_thread():
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)

    def _run_wrapper(self, job_id: str, cancel_ev: threading.Event) -> None:
        acquired = False
        try:
            rec = self.store.get_job(job_id)
            if rec is None:
                return

            while not cancel_ev.is_set():
                if self._concurrency_sem.acquire(timeout=0.1):
                    acquired = True
                    break
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, "Job cancelled while queued")
                return

            stage = rec.submission["stage"]
            initial_phase = _STAGE_INITIAL_PHASE.get(stage)
            if initial_phase is None:
                raise ValueError(f"Unsupported job stage: {stage!r}")
            self.store.mark_state(job_id, "running", message="Starting remote job")
            self._log_job_event("job_started", job_id, stage=stage)
            self.store.append_event(
                job_id,
                {
                    "kind": "started",
                    "phase": initial_phase,
                    "detail": f"Started {stage} on {self.provider_name}",
                },
            )
            self.execute(rec, cancel_ev)
        except Exception as exc:
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, "Job cancelled")
            else:
                msg = redact_secrets(str(exc))
                self.store.finish_job(
                    job_id,
                    "failed",
                    message=msg,
                    result={"status": "failed", "message": msg, "artifacts": []},
                    event_payload={
                        "kind": "failed",
                        "phase": "failed",
                        "detail": msg,
                    },
                )
        finally:
            if acquired:
                self._concurrency_sem.release()
            with self._lock:
                self._threads.pop(job_id, None)
                self._cancel_events.pop(job_id, None)
            rec_final = self.store.get_job(job_id)
            if rec_final is not None:
                self._log_job_event(
                    "job_finished",
                    job_id,
                    stage=rec_final.submission["stage"],
                    state=rec_final.state,
                )
            try:
                self.store.garbage_collect(protected_job_ids=self._protected_job_ids())
            except Exception:
                pass

    def _emit_cancelled(self, job_id: str, message: str) -> None:
        self.store.finish_job(
            job_id,
            "cancelled",
            message=message,
            result={"status": "cancelled", "message": message, "artifacts": []},
            event_payload={
                "kind": "cancelled",
                "phase": "cancelled",
                "detail": message,
            },
        )

    @abstractmethod
    def execute(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        """Execute one job synchronously inside its worker thread."""


class MockRunner(JobRunner):
    """Deterministic runner for CI, protocol tests, and Splats Lab live-preview UI prototyping."""

    provider_name = "mock"

    def __init__(
        self,
        store: JobStore,
        step_delay_seconds: float = 0.05,
        *,
        enabled_refine_models: Sequence[str] | None = ("mock",),
    ) -> None:
        super().__init__(store)
        self.step_delay_seconds = step_delay_seconds
        self._enabled_refine_models = [
            m for m in (enabled_refine_models or ()) if m in REFINE_MODEL_REGISTRY
        ]

    def enabled_refine_models(self) -> list[str]:
        return list(self._enabled_refine_models)

    def health_metadata(self) -> dict[str, Any]:
        meta = super().health_metadata()
        meta["gpu"] = {
            "deviceName": "Mock NVIDIA L4",
            "vramTotalBytes": 24 * 1024**3,
            "driverVersion": "580.82.07-mock",
        }
        return meta

    def execute(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        stage = rec.submission["stage"]
        if stage == "reconstruct":
            self._execute_reconstruct(rec, cancel_ev)
        elif stage == "train":
            self._execute_train(rec, cancel_ev)
        elif stage == "refine":
            self._execute_refine(rec, cancel_ev)
        else:
            raise ValueError(f"Unsupported job stage: {stage!r}")

    def _execute_reconstruct(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        job_id = rec.job_id
        solver = rec.submission["reconstructionConfig"].get("solver", "glomap")
        capture_files = [
            f for f in rec.submission["files"] if f["role"] == "capture"
        ]
        total_images = max(len(capture_files), 4)
        art_dir = self.store.artifacts_dir(job_id)

        for block in range(1, 5):
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, "Reconstruction cancelled by client")
                return
            time.sleep(self.step_delay_seconds)
            self.store.append_event(
                job_id,
                {
                    "kind": "progress",
                    "phase": "reconstructing",
                    "subphase": f"{solver}:matching",
                    "detail": f"CUDA SIFT matching block {block} / 4",
                    "current": block,
                    "total": 4,
                    "reconstruction": {
                        "solver": solver,
                        "stageName": "matching",
                        "currentBlock": block,
                        "totalBlocks": 4,
                        "secondsPerBlock": 0.45,
                        "registeredImages": int(total_images * block / 4),
                        "totalImages": total_images,
                        "sparsePointCount": block * 250,
                        "meanReprojectionError": 0.58,
                    },
                    "gpu": {
                        "providerName": "Mock GPU",
                        "deviceName": "Mock NVIDIA L4",
                        "utilizationPercent": 92.0,
                        "vramUsedBytes": 3_400_000_000,
                        "vramTotalBytes": 24 * 1024**3,
                        "computeUnitsUsed": round(0.01 * block, 3),
                        "computeUnitRatePerHour": 2.73,
                        "estimatedRemainingSeconds": max(0.0, (4 - block) * 0.5),
                    },
                },
            )

        # Generate a real sparse snapshot PLY + COLMAP sparse bundle tar.
        pts = [
            (
                math.cos(i * 0.25) * 1.5,
                math.sin(i * 0.17) * 0.8,
                math.sin(i * 0.25) * 1.5,
                int(128 + 100 * math.cos(i * 0.1)),
                int(128 + 100 * math.sin(i * 0.1)),
                200,
            )
            for i in range(240)
        ]
        sparse_ply = art_dir / "sparse_preview.ply"
        write_sparse_points_as_splat_ply(sparse_ply, pts)
        sparse_art = self.store.register_artifact(
            job_id,
            kind="sparse-snapshot",
            label="sparse_preview.ply",
            file_path=sparse_ply,
            content_type="application/octet-stream",
        )
        self.store.append_event(
            job_id,
            {
                "kind": "artifact",
                "phase": "reconstructing",
                "detail": "Sparse point preview ready",
                "artifact": sparse_art,
            },
        )

        # Write minimal COLMAP sparse text files inside a bundle archive.
        sparse_dir = art_dir / "sparse_0"
        sparse_dir.mkdir(parents=True, exist_ok=True)
        (sparse_dir / "cameras.txt").write_text(
            "# Camera list\n1 SIMPLE_RADIAL 1920 1080 1800.0 960.0 540.0 0.0\n",
            encoding="utf-8",
        )
        (sparse_dir / "images.txt").write_text(
            "# Image list\n1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 selected_00001.jpg\n\n",
            encoding="utf-8",
        )
        point_lines = ["# 3D point list"]
        for idx, (x, y, z, r, g, b) in enumerate(pts, start=1):
            point_lines.append(f"{idx} {x:.4f} {y:.4f} {z:.4f} {r} {g} {b} 0.52 1 0")
        (sparse_dir / "points3D.txt").write_text(
            "\n".join(point_lines) + "\n", encoding="utf-8"
        )
        bundle_tar = art_dir / "reconstruction-bundle.tar"
        with tarfile.open(bundle_tar, "w") as tar:
            tar.add(sparse_dir, arcname="sparse/0")
        bundle_art = self.store.register_artifact(
            job_id,
            kind="reconstruction-bundle",
            label="reconstruction-bundle.tar",
            file_path=bundle_tar,
            content_type="application/x-tar",
        )
        self.store.append_event(
            job_id,
            {
                "kind": "artifact",
                "phase": "exporting",
                "detail": "Reconstruction bundle exported",
                "artifact": bundle_art,
            },
        )
        result = {
            "status": "succeeded",
            "message": f"{solver.upper()} registered {total_images}/{total_images} images",
            "artifacts": [sparse_art, bundle_art],
        }
        self.store.finish_job(
            job_id,
            "succeeded",
            message=result["message"],
            result=result,
            event_payload={
                "kind": "finished",
                "phase": "completed",
                "detail": result["message"],
                "result": result,
            },
        )

    def _execute_train(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        job_id = rec.job_id
        cfg = rec.submission["trainingConfig"]
        total_steps = max(int(cfg.get("iterations", 1000)), 100)
        max_splats = int(cfg.get("maxSplats", 1_000_000))
        art_dir = self.store.artifacts_dir(job_id)

        milestones = [
            int(total_steps * 0.25),
            int(total_steps * 0.50),
            int(total_steps * 0.75),
            total_steps,
        ]
        exported: list[dict[str, Any]] = []
        t0 = time.monotonic()

        for idx, step in enumerate(milestones, start=1):
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, "Training cancelled by client")
                return
            time.sleep(self.step_delay_seconds)
            elapsed = max(0.05, time.monotonic() - t0)
            frac = step / total_steps
            active_splats = int(min(max_splats, 50_000 + frac * (max_splats - 50_000)))
            loss = round(0.32 * (1.0 - 0.72 * frac), 4)
            psnr = round(16.5 + 8.5 * frac, 2)

            self.store.append_event(
                job_id,
                {
                    "kind": "progress",
                    "phase": "training",
                    "subphase": "gsplat",
                    "detail": f"Step {step} / {total_steps} · loss {loss:.4f}",
                    "current": step,
                    "total": total_steps,
                    "training": {
                        "backendName": "gsplat-cuda-mock",
                        "deviceName": "Mock NVIDIA L4",
                        "currentStep": step,
                        "totalSteps": total_steps,
                        "activeSplatCount": active_splats,
                        "maxSplatCount": max_splats,
                        "stepsPerSecond": round(step / elapsed, 2),
                        "elapsedSeconds": round(elapsed, 2),
                        "loss": loss,
                        "psnr": psnr,
                    },
                    "gpu": {
                        "providerName": "Mock GPU",
                        "deviceName": "Mock NVIDIA L4",
                        "utilizationPercent": 97.0,
                        "vramUsedBytes": int(4.5 * 1024**3 + frac * 1.5 * 1024**3),
                        "vramTotalBytes": 24 * 1024**3,
                        "computeUnitsUsed": round(0.05 * idx, 3),
                        "computeUnitRatePerHour": 2.73,
                        "estimatedRemainingSeconds": round(
                            max(0.0, (total_steps - step) / max(1.0, step / elapsed)), 1
                        ),
                    },
                },
            )

            # Emit compact SH0 preview PLY + tiny camera render at intermediate checkpoints.
            if idx in (2, 3):
                pts = [
                    (
                        math.cos(k * 0.2) * (1.0 + 0.1 * idx),
                        math.sin(k * 0.13) * 0.7,
                        math.sin(k * 0.2) * (1.0 + 0.1 * idx),
                        min(255, 80 + idx * 55),
                        160,
                        210,
                    )
                    for k in range(180 * idx)
                ]
                preview_path = art_dir / f"preview_step_{step:06d}.ply"
                write_sparse_points_as_splat_ply(preview_path, pts)
                prev_art = self.store.register_artifact(
                    job_id,
                    kind="preview-splat",
                    label=preview_path.name,
                    file_path=preview_path,
                    content_type="application/octet-stream",
                    step=step,
                    psnr=psnr,
                )
                exported.append(prev_art)
                self.store.append_event(
                    job_id,
                    {
                        "kind": "artifact",
                        "phase": "training",
                        "detail": f"3D preview ready at step {step}",
                        "artifact": prev_art,
                    },
                )

                render_path = art_dir / f"render_step_{step:06d}_cam0.jpg"
                ctype = _tiny_ppm_or_jpeg(render_path, 40 * idx, 140, 210)
                render_art = self.store.register_artifact(
                    job_id,
                    kind="preview-render",
                    label=render_path.name,
                    file_path=render_path,
                    content_type=ctype,
                    step=step,
                    camera_name="selected_00001.jpg",
                    psnr=psnr,
                )
                exported.append(render_art)
                self.store.append_event(
                    job_id,
                    {
                        "kind": "artifact",
                        "phase": "training",
                        "detail": f"Camera render ready at step {step}",
                        "artifact": render_art,
                    },
                )

        # Final PLY output.
        final_rows = [
            (
                math.cos(k * 0.15) * 1.4,
                math.sin(k * 0.11) * 0.8,
                math.sin(k * 0.15) * 1.4,
                0.2,
                0.4,
                0.6,
                2.5,
                -4.2,
                -4.2,
                -4.2,
                1.0,
                0.0,
                0.0,
                0.0,
            )
            for k in range(512)
        ]
        final_ply = art_dir / f"splat_final_{total_steps}.ply"
        write_sh0_preview_ply(final_ply, final_rows)
        final_art = self.store.register_artifact(
            job_id,
            kind="splat-ply",
            label=final_ply.name,
            file_path=final_ply,
            content_type="application/octet-stream",
            step=total_steps,
            psnr=25.0,
        )
        exported.append(final_art)
        self.store.append_event(
            job_id,
            {
                "kind": "artifact",
                "phase": "exporting",
                "detail": "Final trained splat exported",
                "artifact": final_art,
            },
        )
        result = {
            "status": "succeeded",
            "message": f"Trained {total_steps} steps ({final_art['byteCount']} bytes)",
            "artifacts": exported,
        }
        self.store.finish_job(
            job_id,
            "succeeded",
            message=result["message"],
            result=result,
            event_payload={
                "kind": "finished",
                "phase": "completed",
                "detail": result["message"],
                "result": result,
            },
        )

    def _execute_refine(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        job_id = rec.job_id
        cfg = rec.submission["refineConfig"]
        mode = str(cfg["mode"])
        model = str(cfg["model"])
        strength = str(cfg["strength"])
        distill_steps = int(cfg["distillSteps"])
        art_dir = self.store.artifacts_dir(job_id)

        splat_entry = next((f for f in rec.submission["files"] if f["role"] == "splat"), None)
        if splat_entry is None:
            raise FileNotFoundError("Missing declared splat .ply input for refine job")
        input_ply = self.store.input_dir(job_id, "splat") / splat_entry["relativePath"]
        if not input_ply.is_file():
            raise FileNotFoundError(f"Uploaded splat input not found: {splat_entry['relativePath']!r}")
        ply_info = parse_ply_header(input_ply)

        exported: list[dict[str, Any]] = []
        t0 = time.monotonic()

        # Phase A: Render candidate views + alpha maps.
        if cancel_ev.is_set():
            self._emit_cancelled(job_id, "Refine cancelled before render phase")
            return
        time.sleep(self.step_delay_seconds)
        num_candidates = max(len(cfg.get("targetCameras") or []), 4)
        self.store.append_event(
            job_id,
            {
                "kind": "progress",
                "phase": "refining",
                "subphase": "refine:render",
                "detail": f"Phase A: rendered {num_candidates} candidate views + alpha maps",
                "current": 1,
                "total": 3,
                "gpu": {
                    "providerName": "Mock GPU",
                    "deviceName": "Mock NVIDIA L4",
                    "utilizationPercent": 88.0,
                    "vramUsedBytes": int(6.0 * 1024**3),
                    "vramTotalBytes": 24 * 1024**3,
                    "computeUnitsUsed": 0.02,
                    "computeUnitRatePerHour": 2.73,
                },
            },
        )

        # Phase B: Enhance rendered candidates with selected model.
        if cancel_ev.is_set():
            self._emit_cancelled(job_id, "Refine cancelled during enhance phase")
            return
        time.sleep(self.step_delay_seconds)
        self.store.append_event(
            job_id,
            {
                "kind": "progress",
                "phase": "refining",
                "subphase": "refine:enhance",
                "detail": f"Phase B: enhanced {num_candidates} views with {model} ({strength})",
                "current": 2,
                "total": 3,
                "gpu": {
                    "providerName": "Mock GPU",
                    "deviceName": "Mock NVIDIA L4",
                    "utilizationPercent": 94.0,
                    "vramUsedBytes": int(11.5 * 1024**3),
                    "vramTotalBytes": 24 * 1024**3,
                    "computeUnitsUsed": 0.05,
                    "computeUnitRatePerHour": 2.73,
                },
            },
        )

        # Phase C: Anchored gsplat distillation with periodic preview-splat & eval.
        milestones = sorted({max(1, distill_steps // 2), distill_steps})
        for idx, step in enumerate(milestones, start=1):
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, f"Refine cancelled at distill step {step}")
                return
            time.sleep(self.step_delay_seconds)
            elapsed = max(0.05, time.monotonic() - t0)
            frac = step / max(1, distill_steps)
            loss = round(0.14 * (1.0 - 0.55 * frac), 4)
            psnr = round(24.8 + 1.4 * frac, 2)
            self.store.append_event(
                job_id,
                {
                    "kind": "progress",
                    "phase": "refining",
                    "subphase": "refine:distill",
                    "detail": f"Phase C: distill step {step} / {distill_steps} · loss {loss:.4f}",
                    "current": step,
                    "total": distill_steps,
                    "training": {
                        "backendName": f"gsplat-refine-mock:{model}",
                        "deviceName": "Mock NVIDIA L4",
                        "currentStep": step,
                        "totalSteps": distill_steps,
                        "activeSplatCount": ply_info.vertex_count,
                        "maxSplatCount": ply_info.vertex_count,
                        "stepsPerSecond": round(step / elapsed, 2),
                        "elapsedSeconds": round(elapsed, 2),
                        "loss": loss,
                        "psnr": psnr,
                    },
                    "gpu": {
                        "providerName": "Mock GPU",
                        "deviceName": "Mock NVIDIA L4",
                        "utilizationPercent": 96.0,
                        "vramUsedBytes": int(8.2 * 1024**3),
                        "vramTotalBytes": 24 * 1024**3,
                        "computeUnitsUsed": round(0.06 + 0.03 * idx, 3),
                        "computeUnitRatePerHour": 2.73,
                    },
                },
            )

            if idx == 1:
                pts = [
                    (
                        math.cos(k * 0.2) * 1.1,
                        math.sin(k * 0.13) * 0.6,
                        math.sin(k * 0.2) * 1.1,
                        130,
                        180,
                        220,
                    )
                    for k in range(180)
                ]
                preview_path = art_dir / f"refine_preview_step_{step:06d}.ply"
                write_sparse_points_as_splat_ply(preview_path, pts)
                prev_art = self.store.register_artifact(
                    job_id,
                    kind="preview-splat",
                    label=preview_path.name,
                    file_path=preview_path,
                    content_type="application/octet-stream",
                    step=step,
                    psnr=psnr,
                )
                exported.append(prev_art)
                self.store.append_event(
                    job_id,
                    {
                        "kind": "artifact",
                        "phase": "refining",
                        "detail": f"Refine 3D preview ready at step {step}",
                        "artifact": prev_art,
                    },
                )

                render_path = art_dir / f"refine_render_step_{step:06d}.jpg"
                ctype = _tiny_ppm_or_jpeg(render_path, 90, 155, 215)
                render_art = self.store.register_artifact(
                    job_id,
                    kind="preview-render",
                    label=render_path.name,
                    file_path=render_path,
                    content_type=ctype,
                    step=step,
                    camera_name="candidate_0000",
                    psnr=psnr,
                )
                exported.append(render_art)
                self.store.append_event(
                    job_id,
                    {
                        "kind": "artifact",
                        "phase": "refining",
                        "detail": f"Refine render preview ready at step {step}",
                        "artifact": render_art,
                    },
                )

        # Emit holdout eval summary event.
        self.store.append_event(
            job_id,
            {
                "kind": "eval",
                "phase": "refining",
                "subphase": "refine:eval",
                "detail": f"Holdout eval: 26.20 dB (+0.12 dB vs baseline, mode={mode})",
                "eval": {
                    "mode": mode,
                    "model": model,
                    "baselineHoldoutPsnr": 26.08,
                    "refinedHoldoutPsnr": 26.20,
                    "psnrDeltaDb": 0.12,
                    "meanVoidFraction": 0.04,
                },
            },
        )

        # Copy & cleanly tag the parent PLY without corrupting vertex layout or coordinate space.
        final_ply = art_dir / f"refined_{mode}_{distill_steps}.ply"
        tag_ply_copy(
            input_ply,
            final_ply,
            comments=[
                f"splat_refine mode={mode} model={model} strength={strength} steps={distill_steps} space={cfg['coordinateSpace']}"
            ],
        )
        final_art = self.store.register_artifact(
            job_id,
            kind="splat-ply",
            label=final_ply.name,
            file_path=final_ply,
            content_type="application/octet-stream",
            step=distill_steps,
            psnr=26.2,
        )
        exported.append(final_art)
        self.store.append_event(
            job_id,
            {
                "kind": "artifact",
                "phase": "exporting",
                "detail": "Final refined splat exported",
                "artifact": final_art,
            },
        )
        result = {
            "status": "succeeded",
            "message": f"Refined {ply_info.vertex_count} splats ({mode} via {model}, {distill_steps} steps)",
            "artifacts": exported,
        }
        self.store.finish_job(
            job_id,
            "succeeded",
            message=result["message"],
            result=result,
            event_payload={
                "kind": "finished",
                "phase": "completed",
                "detail": result["message"],
                "result": result,
            },
        )


class LocalCUDARunner(JobRunner):
    """Linux/NVIDIA CUDA executor using pycolmap (COLMAP/GLOMAP) and gsplat."""

    provider_name = "linux-cuda"

    def __init__(
        self,
        store: JobStore,
        *,
        max_concurrent_jobs: int = 1,
        enabled_refine_models: Sequence[str] | None = None,
    ) -> None:
        super().__init__(store, max_concurrent_jobs=max_concurrent_jobs)
        self._explicit_refine_models = (
            [m for m in enabled_refine_models if m in REFINE_MODEL_REGISTRY and m != "mock"]
            if enabled_refine_models is not None
            else None
        )

    def enabled_refine_models(self) -> list[str]:
        candidates = (
            self._explicit_refine_models
            if self._explicit_refine_models is not None
            else parse_env_refine_models()
        )
        return [
            m
            for m in candidates
            if m in REFINE_MODEL_REGISTRY
            and m in ENHANCER_REGISTRY
            and m != "mock"
            and is_cuda_enhancer_installed(m)
        ]

    def execute(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        stage = rec.submission["stage"]
        if stage == "reconstruct":
            self._run_reconstruct(rec, cancel_ev)
        elif stage == "train":
            self._run_train(rec, cancel_ev)
        elif stage == "refine":
            self._run_refine(rec, cancel_ev)
        else:
            raise ValueError(f"Unsupported job stage: {stage!r}")

    def _run_reconstruct(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        import pycolmap

        job_id = rec.job_id
        cfg = rec.submission["reconstructionConfig"]
        solver = str(cfg.get("solver", "glomap")).lower()
        matcher = str(cfg.get("matcher", "exhaustive")).lower()
        camera_model = str(cfg.get("cameraModel", "SIMPLE_RADIAL"))
        single_camera = bool(cfg.get("singleCamera", True))

        images_dir = self.store.input_dir(job_id, "capture")
        work_dir = self.store.job_dir(job_id) / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        db_path = work_dir / "database.db"
        sparse_root = work_dir / "sparse"
        sparse_root.mkdir(parents=True, exist_ok=True)
        art_dir = self.store.artifacts_dir(job_id)

        total_images = len(
            [p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        t0 = time.monotonic()

        self.store.append_event(
            job_id,
            {
                "kind": "progress",
                "phase": "reconstructing",
                "subphase": "extract",
                "detail": f"Extracting features for {total_images} images",
                "current": 0,
                "total": 3,
                "reconstruction": {
                    "solver": solver,
                    "stageName": "feature_extraction",
                    "registeredImages": 0,
                    "totalImages": total_images,
                },
                "gpu": query_nvidia_gpu(),
            },
        )
        if cancel_ev.is_set():
            self._emit_cancelled(job_id, "Cancelled before feature extraction")
            return

        extract_features_compat(
            pycolmap,
            db_path,
            images_dir,
            camera_mode=pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO,
            camera_model=camera_model,
        )
        if cancel_ev.is_set():
            self._emit_cancelled(job_id, "Cancelled after feature extraction")
            return

        self.store.append_event(
            job_id,
            {
                "kind": "progress",
                "phase": "reconstructing",
                "subphase": f"match:{matcher}",
                "detail": f"Running {matcher} feature matching",
                "current": 1,
                "total": 3,
                "reconstruction": {
                    "solver": solver,
                    "stageName": "matching",
                    "registeredImages": 0,
                    "totalImages": total_images,
                },
                "gpu": query_nvidia_gpu(),
            },
        )

        if matcher == "sequential":
            pycolmap.match_sequential(str(db_path))
        else:
            _run_two_stage_exhaustive_matching(pycolmap, db_path, use_gpu=bool(cfg.get("useGpu", True)))

        if cancel_ev.is_set():
            self._emit_cancelled(job_id, "Cancelled after matching")
            return

        self.store.append_event(
            job_id,
            {
                "kind": "progress",
                "phase": "reconstructing",
                "subphase": f"map:{solver}",
                "detail": f"Running {solver.upper()} mapper",
                "current": 2,
                "total": 3,
                "reconstruction": {
                    "solver": solver,
                    "stageName": "mapping",
                    "registeredImages": 0,
                    "totalImages": total_images,
                },
                "gpu": query_nvidia_gpu(),
            },
        )

        if solver == "glomap" and hasattr(pycolmap, "global_mapping"):
            maps = pycolmap.global_mapping(str(db_path), str(images_dir), str(sparse_root))
        else:
            maps = pycolmap.incremental_mapping(str(db_path), str(images_dir), str(sparse_root))

        if not maps:
            raise RuntimeError("Reconstruction produced 0 sparse models")

        best_id, best_rec = max(maps.items(), key=lambda kv: kv[1].num_reg_images())
        best_out = art_dir / "sparse_best"
        best_out.mkdir(parents=True, exist_ok=True)
        best_rec.write_binary(str(best_out))
        best_rec.write_text(str(best_out))

        pts = [
            (
                float(p.xyz[0]),
                float(p.xyz[1]),
                float(p.xyz[2]),
                int(p.color[0]),
                int(p.color[1]),
                int(p.color[2]),
            )
            for p in best_rec.points3D.values()
        ]
        sparse_ply = art_dir / "sparse_preview.ply"
        write_sparse_points_as_splat_ply(sparse_ply, pts)
        sparse_art = self.store.register_artifact(
            job_id,
            kind="sparse-snapshot",
            label="sparse_preview.ply",
            file_path=sparse_ply,
        )
        self.store.append_event(
            job_id,
            {"kind": "artifact", "phase": "reconstructing", "artifact": sparse_art},
        )

        bundle_tar = art_dir / "reconstruction-bundle.tar"
        with tarfile.open(bundle_tar, "w") as tar:
            tar.add(best_out, arcname=f"sparse/{best_id}")
        bundle_art = self.store.register_artifact(
            job_id,
            kind="reconstruction-bundle",
            label="reconstruction-bundle.tar",
            file_path=bundle_tar,
            content_type="application/x-tar",
        )
        self.store.append_event(
            job_id,
            {"kind": "artifact", "phase": "exporting", "artifact": bundle_art},
        )

        elapsed = round(time.monotonic() - t0, 1)
        msg = (
            f"{solver.upper()} registered {best_rec.num_reg_images()}/{total_images} images "
            f"({best_rec.num_points3D()} points) in {elapsed}s"
        )
        result = {"status": "succeeded", "message": msg, "artifacts": [sparse_art, bundle_art]}
        self.store.finish_job(
            job_id,
            "succeeded",
            message=msg,
            result=result,
            event_payload={"kind": "finished", "phase": "completed", "detail": msg, "result": result},
        )

    def _run_train(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        import numpy as np
        import pycolmap
        import torch
        import torch.nn.functional as F
        from gsplat import MCMCStrategy, export_splats, rasterization
        from PIL import Image
        from pytorch_msssim import ssim

        job_id = rec.job_id
        cfg = rec.submission["trainingConfig"]
        iters = int(cfg.get("iterations", 10_000))
        cap = int(cfg.get("maxSplats", 3_000_000))
        preview_interval = max(100, int(cfg.get("previewIntervalSteps", 1000)))
        preview_max_splats = int(cfg.get("previewMaxSplats", 100_000))
        render_interval = max(100, int(cfg.get("previewRenderIntervalSteps", 500)))

        images_dir = self.store.input_dir(job_id, "capture")
        recon_dir = self.store.input_dir(job_id, "reconstruction")
        art_dir = self.store.artifacts_dir(job_id)

        # Locate sparse model inside reconstruction inputs (either extracted or tarred).
        sparse_dir = _locate_sparse_model(recon_dir)
        model = pycolmap.Reconstruction(str(sparse_dir))

        frames = []
        images_root = images_dir.resolve()
        for img in sorted(model.images.values(), key=lambda x: x.name):
            img_path = (images_root / img.name).resolve()
            if img_path == images_root or images_root not in img_path.parents:
                raise ValueError(f"COLMAP image path escapes capture root: {img.name!r}")
            if not img_path.is_file():
                continue
            cam = model.cameras[img.camera_id]
            pil = Image.open(img_path).convert("RGB")
            w, h = pil.size
            arr = torch.from_numpy(np.array(pil, dtype=np.uint8)).cuda()
            fx, fy, cx, cy = _camera_intrinsics(cam, w, h)
            K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda")
            pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
            w2c = torch.eye(4, dtype=torch.float32, device="cuda")
            w2c[:3, :3] = torch.from_numpy(pose.rotation.matrix()).float()
            w2c[:3, 3] = torch.from_numpy(pose.translation).float()
            frames.append({"name": img.name, "img": arr, "K": K, "w2c": w2c, "w": w, "h": h})

        if not frames:
            raise RuntimeError("No training images matched the reconstruction model")

        # Normalize world coordinates so MCMC position noise is scale-invariant.
        centers = torch.stack([-(f["w2c"][:3, :3].T @ f["w2c"][:3, 3]) for f in frames])
        norm_scale = 1.0 / max(1e-4, float((centers - centers.mean(0)).norm(dim=1).median()))
        for fr in frames:
            fr["w2c"] = fr["w2c"].clone()
            fr["w2c"][:3, 3] *= norm_scale
        centers = centers * norm_scale
        scene_scale = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1

        pts_xyz = np.array([p.xyz for p in model.points3D.values()], dtype=np.float32) * norm_scale
        pts_rgb = np.array([p.color for p in model.points3D.values()], dtype=np.float32) / 255.0
        n_pts = pts_xyz.shape[0]

        sh_c0 = 0.28209479177387814
        means = torch.nn.Parameter(torch.from_numpy(pts_xyz).cuda())
        scales = torch.nn.Parameter(torch.full((n_pts, 3), math.log(max(1e-3, scene_scale * 0.005)), device="cuda"))
        quats = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").repeat(n_pts, 1))
        opacities = torch.nn.Parameter(torch.full((n_pts,), 0.0, device="cuda"))
        sh0 = torch.nn.Parameter(torch.from_numpy((pts_rgb - 0.5) / sh_c0).unsqueeze(1).cuda())
        shN = torch.nn.Parameter(torch.zeros((n_pts, 15, 3), device="cuda"))

        params = torch.nn.ParameterDict(
            {"means": means, "scales": scales, "quats": quats, "opacities": opacities, "sh0": sh0, "shN": shN}
        )
        optimizers = {
            "means": torch.optim.Adam([params["means"]], lr=1.6e-4 * scene_scale),
            "scales": torch.optim.Adam([params["scales"]], lr=5e-3),
            "quats": torch.optim.Adam([params["quats"]], lr=1e-3),
            "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2),
            "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3),
            "shN": torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0),
        }
        strategy = MCMCStrategy(cap_max=cap, refine_start_iter=500, refine_stop_iter=min(25_000, iters))
        state = strategy.initialize_state()
        exported: list[dict[str, Any]] = []
        t0 = time.monotonic()

        for step in range(iters):
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, f"Training cancelled at step {step}")
                return

            fr = frames[step % len(frames)]
            gt = fr["img"].float()[None] / 255.0
            sh_deg = min(3, step // 1000)
            colors = torch.cat([params["sh0"], params["shN"]], dim=1)
            renders, _, info = rasterization(
                means=params["means"],
                quats=F.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=colors,
                viewmats=fr["w2c"][None],
                Ks=fr["K"][None],
                width=fr["w"],
                height=fr["h"],
                sh_degree=sh_deg,
                packed=False,
            )
            strategy.step_pre_backward(params, optimizers, state, step, info)
            l1 = F.l1_loss(renders, gt)
            ssim_loss = 1.0 - ssim(renders.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), data_range=1.0)
            loss = 0.8 * l1 + 0.2 * ssim_loss
            loss.backward()
            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)
            lr_means = optimizers["means"].param_groups[0]["lr"]
            strategy.step_post_backward(params, optimizers, state, step, info, lr=lr_means)

            if step % 250 == 0 or step == iters - 1:
                elapsed = max(0.01, time.monotonic() - t0)
                its = (step + 1) / elapsed
                gpu_info = query_nvidia_gpu() or {}
                gpu_info["providerName"] = self.provider_name
                gpu_info["estimatedRemainingSeconds"] = round(max(0.0, (iters - step - 1) / max(0.01, its)), 1)
                self.store.append_event(
                    job_id,
                    {
                        "kind": "progress",
                        "phase": "training",
                        "subphase": "gsplat",
                        "detail": f"Step {step + 1} / {iters} · loss {float(loss):.4f}",
                        "current": step + 1,
                        "total": iters,
                        "training": {
                            "backendName": "gsplat-cuda",
                            "deviceName": gpu_info.get("deviceName"),
                            "currentStep": step + 1,
                            "totalSteps": iters,
                            "activeSplatCount": int(params["means"].shape[0]),
                            "maxSplatCount": cap,
                            "stepsPerSecond": round(its, 2),
                            "elapsedSeconds": round(elapsed, 1),
                            "loss": round(float(loss), 4),
                        },
                        "gpu": gpu_info,
                    },
                )

            if (step + 1) % render_interval == 0 and (step + 1) < iters:
                with torch.no_grad():
                    ref = frames[0]
                    gt0 = ref["img"].float()[None] / 255.0
                    img_out = renders[0].clamp(0, 1) if fr is ref else rasterization(
                        means=params["means"],
                        quats=F.normalize(params["quats"], dim=-1),
                        scales=torch.exp(params["scales"]),
                        opacities=torch.sigmoid(params["opacities"]),
                        colors=torch.cat([params["sh0"], params["shN"]], dim=1),
                        viewmats=ref["w2c"][None],
                        Ks=ref["K"][None],
                        width=ref["w"],
                        height=ref["h"],
                        sh_degree=sh_deg,
                        packed=False,
                    )[0][0].clamp(0, 1)
                    psnr = float(-10.0 * torch.log10(((img_out[None] - gt0) ** 2).mean().clamp(min=1e-8)))
                    render_path = art_dir / f"render_step_{step + 1:06d}.jpg"
                    arr_u8 = (img_out * 255).byte().cpu().numpy()
                    pil_out = Image.fromarray(arr_u8)
                    pil_out.thumbnail((960, 960))
                    pil_out.save(render_path, quality=85)
                    r_art = self.store.register_artifact(
                        job_id,
                        kind="preview-render",
                        label=render_path.name,
                        file_path=render_path,
                        content_type="image/jpeg",
                        step=step + 1,
                        camera_name=ref["name"],
                        psnr=round(psnr, 2),
                    )
                    exported.append(r_art)
                    self.store.append_event(
                        job_id,
                        {"kind": "artifact", "phase": "training", "artifact": r_art},
                    )

            if (step + 1) % preview_interval == 0 and (step + 1) < iters:
                preview_path = art_dir / f"preview_step_{step + 1:06d}.ply"
                export_compact_gsplat_preview_ply(
                    preview_path,
                    means=params["means"] / norm_scale,
                    scales=params["scales"] - math.log(norm_scale),
                    quats=params["quats"],
                    opacities=params["opacities"],
                    sh0=params["sh0"],
                    max_splats=preview_max_splats,
                )
                p_art = self.store.register_artifact(
                    job_id,
                    kind="preview-splat",
                    label=preview_path.name,
                    file_path=preview_path,
                    step=step + 1,
                )
                exported.append(p_art)
                self.store.append_event(
                    job_id,
                    {"kind": "artifact", "phase": "training", "artifact": p_art},
                )

        # Un-normalize back to original COLMAP coordinates and export final PLY.
        final_ply = art_dir / f"splat_gsplat_{iters}.ply"
        export_splats(
            params["means"].detach() / norm_scale,
            params["scales"].detach() - math.log(norm_scale),
            F.normalize(params["quats"].detach(), dim=-1),
            params["opacities"].detach(),
            params["sh0"].detach(),
            params["shN"].detach(),
            format="ply",
            save_to=str(final_ply),
        )
        final_art = self.store.register_artifact(
            job_id,
            kind="splat-ply",
            label=final_ply.name,
            file_path=final_ply,
            step=iters,
        )
        exported.append(final_art)
        self.store.append_event(
            job_id,
            {"kind": "artifact", "phase": "exporting", "artifact": final_art},
        )
        msg = f"Trained {iters} steps ({int(params['means'].shape[0])} splats)"
        result = {"status": "succeeded", "message": msg, "artifacts": exported}
        self.store.finish_job(
            job_id,
            "succeeded",
            message=msg,
            result=result,
            event_payload={"kind": "finished", "phase": "completed", "detail": msg, "result": result},
        )

    def _run_refine(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        """24 GB L4 VRAM-safe sequential CUDA refine pipeline (Phase A Render -> Phase B Enhance -> Phase C Distill)."""
        job_id = rec.job_id
        cfg = rec.submission["refineConfig"]
        mode = str(cfg["mode"])
        model_id = str(cfg["model"])
        strength = str(cfg["strength"])
        total_distill_steps = int(cfg["distillSteps"])
        anchor_weight = float(cfg["anchorRealViewWeight"])
        preview_interval = max(1, int(cfg["previewIntervalSteps"]))
        surface_constraints = list(cfg.get("surfaceConstraints") or [])
        meters_per_unit = cfg.get("metersPerSourceUnit")
        target_cameras = list(cfg.get("targetCameras") or [])

        # Revalidate runtime enhancer availability at job start before loading inputs or allocating GPU memory.
        available_models = self.enabled_refine_models()
        if model_id not in available_models:
            raise RuntimeError(
                f"Refine model {model_id!r} is not available on this CUDA worker "
                f"(available: {available_models})"
            )

        import pycolmap
        from PIL import Image

        splat_entry = next((f for f in rec.submission["files"] if f["role"] == "splat"), None)
        if splat_entry is None:
            raise FileNotFoundError("Missing declared splat .ply input for refine job")
        input_ply = self.store.safe_input_path(job_id, "splat", splat_entry["relativePath"])
        if not input_ply.is_file():
            raise FileNotFoundError(f"Splat input file missing: {splat_entry['relativePath']!r}")

        images_dir = self.store.input_dir(job_id, "capture")
        recon_dir = self.store.input_dir(job_id, "reconstruction")
        work_dir = self.store.job_dir(job_id) / "work" / "refine"
        work_dir.mkdir(parents=True, exist_ok=True)
        art_dir = self.store.artifacts_dir(job_id)
        exported: list[dict[str, Any]] = []
        t0 = time.monotonic()

        def _emit_vram_checkpoint(phase_label: str) -> dict[str, int]:
            peak_bytes = get_cuda_vram_stats()["peakAllocatedBytes"]
            clear_cuda_cache()
            post_stats = get_cuda_vram_stats()
            post_bytes = post_stats["allocatedBytes"]
            self._log_job_event(
                "refine_phase_vram",
                job_id,
                phase=phase_label,
                peakAllocatedBytes=peak_bytes,
                postPhaseAllocatedBytes=post_bytes,
            )
            self.store.append_event(
                job_id,
                {
                    "kind": "log",
                    "phase": "refining",
                    "subphase": f"refine:vram:{phase_label}",
                    "detail": (
                        f"VRAM after {phase_label}: peak={peak_bytes / (1024 ** 2):.1f} MiB, "
                        f"post={post_bytes / (1024 ** 2):.1f} MiB"
                    ),
                },
            )
            return {"peakAllocatedBytes": peak_bytes, "postPhaseAllocatedBytes": post_bytes}

        # 1. Load parent PLY directly into gsplat tensors on CPU (preserving exact world transform & SH degree).
        self.store.append_event(
            job_id,
            {
                "kind": "loading",
                "phase": "refining",
                "subphase": "refine:load",
                "detail": f"Loading parent splat {splat_entry['relativePath']} directly into gsplat tensors",
            },
        )
        cpu_params, sh_degree = load_ply_to_gsplat_params(input_ply, device="cpu")
        initial_splat_count = int(cpu_params["means"].shape[0])

        # Load COLMAP cameras, undistorting radial/opencv models to PINHOLE (or failing clearly).
        sparse_dir = _locate_sparse_model(recon_dir)
        colmap_model, effective_images_dir = _undistort_colmap_to_pinhole(
            pycolmap,
            sparse_dir,
            images_dir,
            work_dir / "undistorted",
            on_progress=lambda detail: self.store.append_event(
                job_id,
                {
                    "kind": "progress",
                    "phase": "refining",
                    "subphase": "refine:undistort",
                    "detail": detail,
                },
            ),
        )
        images_root = effective_images_dir.resolve()
        frame_records: list[dict[str, Any]] = []
        for img in sorted(colmap_model.images.values(), key=lambda x: x.name):
            img_path = (images_root / img.name).resolve()
            if img_path == images_root or images_root not in img_path.parents:
                raise ValueError(f"COLMAP image path escapes capture root: {img.name!r}")
            if not img_path.is_file():
                continue
            cam = colmap_model.cameras[img.camera_id]
            with Image.open(img_path) as pil_hdr:
                w, h = pil_hdr.size
            fx, fy, cx, cy = _camera_intrinsics(cam, w, h, strict_pinhole=True)
            pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
            rot = pose.rotation.matrix()
            trans = pose.translation
            w2c = [
                [float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]), float(trans[0])],
                [float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]), float(trans[1])],
                [float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]), float(trans[2])],
                [0.0, 0.0, 0.0, 1.0],
            ]
            frame_records.append(
                {
                    "name": img.name,
                    "path": img_path,
                    "width": int(w),
                    "height": int(h),
                    "fx": float(fx),
                    "fy": float(fy),
                    "cx": float(cx),
                    "cy": float(cy),
                    "worldToCamera": w2c,
                }
            )
        if not frame_records:
            raise RuntimeError("No capture reference frames matched the reconstruction model")

        train_indices, holdout_indices = split_holdout_indices(len(frame_records), holdout_stride=8)
        train_frames = [frame_records[i] for i in train_indices]
        holdout_frames = [frame_records[i] for i in holdout_indices]

        # 2. Build candidate camera trajectories (strictly from train_frames; holdouts stay outside).
        if mode == "fill_angles":
            rounds_candidates = build_fill_angles_trajectories(
                train_frames, target_cameras, rounds=(1.0 / 3.0, 2.0 / 3.0, 1.0)
            )
        else:
            rounds_candidates = [
                build_repair_candidate_cameras(
                    train_frames, surface_constraints=surface_constraints, max_candidates=24
                )
            ]

        working_res = 1600

        def _warn_backoff(phase_name: str, old_r: int, new_r: int) -> None:
            self.store.append_event(
                job_id,
                {
                    "kind": "warning",
                    "phase": "refining",
                    "detail": f"CUDA OOM in {phase_name} at {old_r}px; backing off to {new_r}px",
                },
            )

        def _warn_fallback(phase_name: str, res: int) -> None:
            self.store.append_event(
                job_id,
                {
                    "kind": "warning",
                    "phase": "refining",
                    "detail": (
                        f"CUDA OOM in {phase_name} at {res}px; falling back to "
                        "chunked-camera / smaller-active-region mode"
                    ),
                },
            )

        # Evaluate baseline holdout PSNR inside OOM backoff + standalone helper (zero GPU residency leaked).
        def _eval_holdout_with_config(
            eval_params: dict[str, Any],
            phase_label: str,
            start_res: int,
            force_chunked: bool,
        ) -> tuple[float | None, tuple[int, bool]]:
            used_chunked = bool(force_chunked)

            def _mark_fallback(res: int) -> None:
                nonlocal used_chunked
                used_chunked = True
                _warn_fallback(phase_label, res)

            if force_chunked:
                val, final_res = run_with_oom_resolution_backoff(
                    lambda res: _cuda_eval_holdout_helper(
                        eval_params, holdout_frames, sh_degree, res, chunked_camera=True
                    ),
                    initial_resolution=start_res,
                    min_resolution=512,
                    on_backoff=lambda old_r, new_r: _warn_backoff(phase_label, old_r, new_r),
                )
                return val, (final_res, True)

            val, final_res = run_with_oom_resolution_backoff(
                lambda res: _cuda_eval_holdout_helper(
                    eval_params, holdout_frames, sh_degree, res, chunked_camera=False
                ),
                initial_resolution=start_res,
                min_resolution=512,
                on_backoff=lambda old_r, new_r: _warn_backoff(phase_label, old_r, new_r),
                fallback_fn=lambda res: _cuda_eval_holdout_helper(
                    eval_params, holdout_frames, sh_degree, res, chunked_camera=True
                ),
                on_fallback=_mark_fallback,
            )
            return val, (final_res, used_chunked)

        reset_cuda_peak_memory_stats()
        baseline_psnr, baseline_eval_cfg = _eval_holdout_with_config(
            cpu_params, "baseline eval", working_res, False
        )
        working_res = baseline_eval_cfg[0]
        _emit_vram_checkpoint("baseline_eval")

        num_rounds = max(1, len(rounds_candidates))
        steps_per_round = max(1, total_distill_steps // num_rounds)
        strength_plane_weight = {"conservative": 0.05, "balanced": 0.15, "aggressive": 0.30}.get(strength, 0.15)
        global_step = 0
        real_step_cursor = 0
        enhanced_step_cursor = 0
        void_fractions: list[float] = []

        def _phase_a_render(round_idx: int, candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
            nonlocal working_res
            round_dir = work_dir / f"round_{round_idx}" / "render"
            round_dir.mkdir(parents=True, exist_ok=True)
            self.store.append_event(
                job_id,
                {
                    "kind": "progress",
                    "phase": "refining",
                    "subphase": "refine:render",
                    "detail": f"Round {round_idx + 1}/{num_rounds} Phase A: rendering {len(candidates)} views",
                    "current": round_idx,
                    "total": num_rounds,
                    "gpu": query_nvidia_gpu(),
                },
            )
            reset_cuda_peak_memory_stats()
            (rendered, round_voids), working_res = run_with_oom_resolution_backoff(
                lambda res: _cuda_phase_a_render_helper(
                    cpu_params, candidates, sh_degree, round_dir, res, cancel_ev, chunked_camera=False
                ),
                initial_resolution=working_res,
                min_resolution=512,
                on_backoff=lambda old_r, new_r: _warn_backoff("render phase", old_r, new_r),
                fallback_fn=lambda res: _cuda_phase_a_render_helper(
                    cpu_params, candidates, sh_degree, round_dir, res, cancel_ev, chunked_camera=True
                ),
                on_fallback=lambda res: _warn_fallback("render phase", res),
            )
            void_fractions.extend(round_voids)
            _emit_vram_checkpoint(f"round_{round_idx}_render")
            return rendered

        def _phase_b_enhance(round_idx: int, rendered_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
            nonlocal working_res
            enh_dir = work_dir / f"round_{round_idx}" / "enhanced"
            enh_dir.mkdir(parents=True, exist_ok=True)
            self.store.append_event(
                job_id,
                {
                    "kind": "progress",
                    "phase": "refining",
                    "subphase": "refine:enhance",
                    "detail": f"Round {round_idx + 1}/{num_rounds} Phase B: enhancing {len(rendered_records)} views with {model_id} (bf16)",
                    "current": round_idx,
                    "total": num_rounds,
                    "gpu": query_nvidia_gpu(),
                },
            )
            reset_cuda_peak_memory_stats()
            enhanced, working_res = run_with_oom_resolution_backoff(
                lambda res: _cuda_phase_b_enhance_helper(
                    model_id,
                    rendered_records,
                    train_frames,
                    enh_dir,
                    mode=mode,
                    strength=strength,
                    max_res=res,
                    cancel_ev=cancel_ev,
                    low_vram=False,
                ),
                initial_resolution=working_res,
                min_resolution=512,
                on_backoff=lambda old_r, new_r: _warn_backoff("enhance phase", old_r, new_r),
                fallback_fn=lambda res: _cuda_phase_b_enhance_helper(
                    model_id,
                    rendered_records,
                    train_frames,
                    enh_dir,
                    mode=mode,
                    strength=strength,
                    max_res=res,
                    cancel_ev=cancel_ev,
                    low_vram=True,
                ),
                on_fallback=lambda res: _warn_fallback("enhance phase", res),
            )
            _emit_vram_checkpoint(f"round_{round_idx}_enhance")
            return enhanced

        def _phase_c_distill(round_idx: int, enhanced_records: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal cpu_params, working_res, global_step, real_step_cursor, enhanced_step_cursor
            round_steps = (
                total_distill_steps - global_step
                if round_idx == num_rounds - 1
                else steps_per_round
            )
            if round_steps <= 0:
                return {"round": round_idx, "steps": 0}

            reset_cuda_peak_memory_stats()
            (updated_cpu, summary, round_arts), working_res = run_with_oom_resolution_backoff(
                lambda res: _cuda_phase_c_distill_helper(
                    runner=self,
                    job_id=job_id,
                    art_dir=art_dir,
                    cpu_params=cpu_params,
                    sh_degree=sh_degree,
                    initial_splat_count=initial_splat_count,
                    train_frames=train_frames,
                    enhanced_records=enhanced_records,
                    round_idx=round_idx,
                    num_rounds=num_rounds,
                    round_steps=round_steps,
                    global_step_start=global_step,
                    total_distill_steps=total_distill_steps,
                    anchor_weight=anchor_weight,
                    preview_interval=preview_interval,
                    surface_constraints=surface_constraints,
                    meters_per_unit=meters_per_unit,
                    strength_plane_weight=strength_plane_weight,
                    model_id=model_id,
                    max_res=res,
                    t0=t0,
                    cancel_ev=cancel_ev,
                    active_region_fallback=False,
                    real_step_start=real_step_cursor,
                    enhanced_step_start=enhanced_step_cursor,
                ),
                initial_resolution=working_res,
                min_resolution=512,
                on_backoff=lambda old_r, new_r: _warn_backoff("distill phase", old_r, new_r),
                fallback_fn=lambda res: _cuda_phase_c_distill_helper(
                    runner=self,
                    job_id=job_id,
                    art_dir=art_dir,
                    cpu_params=cpu_params,
                    sh_degree=sh_degree,
                    initial_splat_count=initial_splat_count,
                    train_frames=train_frames,
                    enhanced_records=enhanced_records,
                    round_idx=round_idx,
                    num_rounds=num_rounds,
                    round_steps=round_steps,
                    global_step_start=global_step,
                    total_distill_steps=total_distill_steps,
                    anchor_weight=anchor_weight,
                    preview_interval=preview_interval,
                    surface_constraints=surface_constraints,
                    meters_per_unit=meters_per_unit,
                    strength_plane_weight=strength_plane_weight,
                    model_id=model_id,
                    max_res=res,
                    t0=t0,
                    cancel_ev=cancel_ev,
                    active_region_fallback=True,
                    real_step_start=real_step_cursor,
                    enhanced_step_start=enhanced_step_cursor,
                ),
                on_fallback=lambda res: _warn_fallback("distill phase", res),
            )
            cpu_params = updated_cpu
            global_step += int(summary.get("steps", 0))
            real_step_cursor += int(summary.get("realSteps", 0))
            enhanced_step_cursor += int(summary.get("enhancedSteps", 0))
            exported.extend(round_arts)
            _emit_vram_checkpoint(f"round_{round_idx}_distill")
            return summary

        execute_sequential_refine_rounds(
            rounds_candidates=rounds_candidates,
            render_phase=_phase_a_render,
            enhance_phase=_phase_b_enhance,
            distill_phase=_phase_c_distill,
            clear_cache=clear_cuda_cache,
            is_cancelled=cancel_ev.is_set,
        )
        if cancel_ev.is_set():
            self._emit_cancelled(job_id, f"Refine cancelled at step {global_step}")
            return

        # Evaluate post-refine holdout PSNR and re-evaluate baseline at identical config if backoff occurred.
        def _eval_post_at(target_res: int, target_chunked: bool) -> tuple[float | None, tuple[int, bool]]:
            start_r = min(working_res, target_res) if not target_chunked else target_res
            return _eval_holdout_with_config(cpu_params, "post-refine eval", start_r, target_chunked)

        def _reeval_baseline_at(target_res: int, target_chunked: bool) -> tuple[float | None, tuple[int, bool]]:
            base_params, base_sh = load_ply_to_gsplat_params(input_ply, device="cpu")
            try:
                if base_sh != sh_degree:
                    base_sh = sh_degree
                return _eval_holdout_with_config(
                    base_params, "baseline re-eval", target_res, target_chunked
                )
            finally:
                del base_params
                clear_cuda_cache()

        reset_cuda_peak_memory_stats()
        baseline_psnr, refined_psnr, final_eval_cfg = reconcile_matched_holdout_eval(
            baseline_psnr=baseline_psnr,
            baseline_config=baseline_eval_cfg,
            eval_post=_eval_post_at,
            eval_baseline_at=_reeval_baseline_at,
            on_reeval_baseline=lambda old_cfg, new_cfg: self.store.append_event(
                job_id,
                {
                    "kind": "log",
                    "phase": "refining",
                    "subphase": "refine:eval_reconcile",
                    "detail": (
                        f"Re-evaluating baseline holdout PSNR at {new_cfg[0]}px "
                        f"(chunked={new_cfg[1]}) to match post-refine eval (was {old_cfg[0]}px, chunked={old_cfg[1]})"
                    ),
                },
            ),
        )
        working_res = final_eval_cfg[0]
        _emit_vram_checkpoint("post_eval")

        psnr_delta = (
            round(refined_psnr - baseline_psnr, 2)
            if (refined_psnr is not None and baseline_psnr is not None)
            else None
        )
        mean_void = round(sum(void_fractions) / len(void_fractions), 4) if void_fractions else 0.0
        self.store.append_event(
            job_id,
            {
                "kind": "eval",
                "phase": "refining",
                "subphase": "refine:eval",
                "detail": (
                    f"Holdout eval: {refined_psnr} dB (delta {psnr_delta:+.2f} dB)"
                    if psnr_delta is not None
                    else f"Refine completed ({mode}, mean alpha-void {mean_void:.3f})"
                ),
                "eval": {
                    "mode": mode,
                    "model": model_id,
                    "baselineHoldoutPsnr": baseline_psnr,
                    "refinedHoldoutPsnr": refined_psnr,
                    "psnrDeltaDb": psnr_delta,
                    "meanVoidFraction": mean_void,
                },
            },
        )

        # Export refined full-SH PLY in exact original parent coordinate space.
        final_ply = art_dir / f"splat_refined_{mode}_{global_step}.ply"
        final_count = save_gsplat_params_to_ply(final_ply, cpu_params, sh_degree)
        final_art = self.store.register_artifact(
            job_id,
            kind="splat-ply",
            label=final_ply.name,
            file_path=final_ply,
            step=global_step,
            psnr=refined_psnr,
        )
        exported.append(final_art)
        self.store.append_event(
            job_id,
            {"kind": "artifact", "phase": "exporting", "artifact": final_art},
        )
        msg = f"Refined {final_count} splats ({mode} via {model_id}, {global_step} steps)"
        result = {"status": "succeeded", "message": msg, "artifacts": exported}
        self.store.finish_job(
            job_id,
            "succeeded",
            message=msg,
            result=result,
            event_payload={"kind": "finished", "phase": "completed", "detail": msg, "result": result},
        )


def _scaled_refine_dims(w: int, h: int, max_res: int) -> tuple[int, int, float]:
    if max(w, h) <= max_res:
        return w, h, 1.0
    scale = max_res / float(max(w, h))
    return max(16, int(round(w * scale))), max(16, int(round(h * scale))), scale


def _load_frame_tensor_cuda(path: Path, target_w: int, target_h: int) -> Any:
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as pil:
        rgb = pil.convert("RGB")
        if rgb.size != (target_w, target_h):
            rgb = rgb.resize((target_w, target_h), Image.BILINEAR)
        arr = np.array(rgb, dtype=np.uint8)
    return torch.from_numpy(arr).to(device="cuda", dtype=torch.float32)[None] / 255.0


def _make_gsplat_colors(params: dict[str, Any]) -> Any:
    import torch

    if params["shN"].shape[1] > 0:
        return torch.cat([params["sh0"], params["shN"]], dim=1)
    return params["sh0"]


def _select_active_region_indices(
    cpu_params: dict[str, Any],
    enhanced_records: Sequence[dict[str, Any]],
    surface_constraints: Sequence[dict[str, Any]],
    *,
    max_fraction: float = 0.5,
) -> Any:
    """Select an active spatial subset of splats on CPU around target views / surface OBBs."""
    import torch

    means = cpu_params["means"]
    n = int(means.shape[0])
    target_k = max(1, min(n, int(round(n * max_fraction))))
    if target_k >= n:
        return torch.arange(n, dtype=torch.long)

    focus_points: list[list[float]] = []
    for c in surface_constraints:
        focus_points.append([float(v) for v in c["center"]])
    for rec in enhanced_records:
        cx, cy, cz = camera_center_from_w2c(rec["worldToCamera"])
        focus_points.append([float(cx), float(cy), float(cz)])

    if not focus_points:
        return torch.arange(target_k, dtype=torch.long)

    anchors = torch.tensor(focus_points, dtype=means.dtype)
    min_dist_sq = torch.full((n,), float("inf"), dtype=means.dtype)
    for a in anchors:
        d2 = ((means - a[None, :]) ** 2).sum(dim=1)
        min_dist_sq = torch.minimum(min_dist_sq, d2)
    _, indices = torch.topk(min_dist_sq, k=target_k, largest=False, sorted=True)
    return indices


def _rasterize_camera_chunked_splats(
    cpu_params: dict[str, Any],
    w2c: Sequence[Sequence[float]],
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    rw: int,
    rh: int,
    sh_degree: int,
    max_splats_per_chunk: int | None = None,
    device: str = "cuda",
) -> tuple[Any, Any]:
    """Frustum-cull on CPU, depth-sort front-to-back, and alpha-composite chunked GPU splat uploads.

    Never uploads the full scene to GPU at once when `n > 1`, preventing OOM loops during render/eval fallback.
    """
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization

    means = cpu_params["means"]
    n = int(means.shape[0])
    if n <= 0:
        return (
            torch.zeros((rh, rw, 3), dtype=torch.float32),
            torch.zeros((rh, rw, 1), dtype=torch.float32),
        )

    w2c_cpu = torch.tensor(w2c, dtype=means.dtype)
    p_cam = means @ w2c_cpu[:3, :3].T + w2c_cpu[:3, 3]
    z = p_cam[:, 2]
    safe_z = z.clamp(min=1e-4)
    u = fx * (p_cam[:, 0] / safe_z) + cx
    v = fy * (p_cam[:, 1] / safe_z) + cy
    in_frustum = (
        (z > 0.05)
        & (u >= -0.25 * rw)
        & (u <= 1.25 * rw)
        & (v >= -0.25 * rh)
        & (v <= 1.25 * rh)
    )
    vis_idx = torch.nonzero(in_frustum, as_tuple=False).reshape(-1)
    if vis_idx.numel() == 0:
        return (
            torch.zeros((rh, rw, 3), dtype=torch.float32),
            torch.zeros((rh, rw, 1), dtype=torch.float32),
        )

    order = torch.argsort(z[vis_idx], descending=False)
    sorted_idx = vis_idx[order]
    default_cap = max(1, min(500_000, (n + 1) // 2)) if n > 1 else 1
    chunk_cap = max(1, int(max_splats_per_chunk)) if max_splats_per_chunk is not None else default_cap

    accum_rgb = torch.zeros((rh, rw, 3), dtype=torch.float32)
    accum_alpha = torch.zeros((rh, rw, 1), dtype=torch.float32)
    transmittance = torch.ones((rh, rw, 1), dtype=torch.float32)

    k_mat = torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    w2c_t = torch.tensor(w2c, dtype=torch.float32, device=device)

    with torch.no_grad():
        total_vis = int(sorted_idx.numel())
        for start in range(0, total_vis, chunk_cap):
            c_idx = sorted_idx[start : start + chunk_cap]
            c_gpu = {k: v[c_idx].to(device) for k, v in cpu_params.items()}
            c_colors = _make_gsplat_colors(c_gpu)
            c_quats = F.normalize(c_gpu["quats"], dim=-1)
            c_scales = torch.exp(c_gpu["scales"])
            c_opacs = torch.sigmoid(c_gpu["opacities"])
            renders, alphas, _ = rasterization(
                means=c_gpu["means"],
                quats=c_quats,
                scales=c_scales,
                opacities=c_opacs,
                colors=c_colors,
                viewmats=w2c_t[None],
                Ks=k_mat[None],
                width=rw,
                height=rh,
                sh_degree=sh_degree,
                packed=True,
                radius_clip=3.0,
            )
            c_rgb = renders[0].detach().cpu().to(torch.float32)
            c_alp = alphas[0].detach().cpu().to(torch.float32).clamp(0.0, 1.0)
            if c_alp.ndim == 2:
                c_alp = c_alp.unsqueeze(-1)
            accum_rgb = accum_rgb + transmittance * c_rgb
            accum_alpha = accum_alpha + transmittance * c_alp
            transmittance = transmittance * (1.0 - c_alp).clamp(0.0, 1.0)
            del renders, alphas, c_gpu, c_colors, c_quats, c_scales, c_opacs
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    del k_mat, w2c_t
    return accum_rgb.clamp(0.0, 1.0), accum_alpha.clamp(0.0, 1.0)


def _cuda_eval_holdout_helper(
    cpu_params: dict[str, Any],
    holdout_frames: Sequence[dict[str, Any]],
    sh_degree: int,
    max_res: int,
    *,
    chunked_camera: bool = False,
    device: str = "cuda",
    max_splats_per_chunk: int | None = None,
) -> float | None:
    """Standalone GPU helper for holdout PSNR evaluation; zero GPU tensors survive return."""
    if not holdout_frames:
        return None
    import numpy as np
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from PIL import Image

    psnrs: list[float] = []
    frames_subset = holdout_frames[:4] if chunked_camera else holdout_frames[:8]
    if chunked_camera:
        effective_res = max(256, int(max_res) // 2)
        for hf in frames_subset:
            rw, rh, sc = _scaled_refine_dims(hf["width"], hf["height"], effective_res)
            rgb_cpu, _ = _rasterize_camera_chunked_splats(
                cpu_params,
                hf["worldToCamera"],
                fx=hf["fx"] * sc,
                fy=hf["fy"] * sc,
                cx=hf["cx"] * sc,
                cy=hf["cy"] * sc,
                rw=rw,
                rh=rh,
                sh_degree=sh_degree,
                max_splats_per_chunk=max_splats_per_chunk,
                device=device,
            )
            with Image.open(hf["path"]) as pil:
                rgb_gt = pil.convert("RGB")
                if rgb_gt.size != (rw, rh):
                    rgb_gt = rgb_gt.resize((rw, rh), Image.BILINEAR)
                gt_cpu = torch.from_numpy(np.array(rgb_gt, dtype=np.uint8)).to(torch.float32) / 255.0
            mse = float(((rgb_cpu.clamp(0, 1) - gt_cpu) ** 2).mean().item())
            psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
        return round(sum(psnrs) / len(psnrs), 2) if psnrs else None

    gpu_p = {k: v.to(device) for k, v in cpu_params.items()}
    with torch.no_grad():
        colors = _make_gsplat_colors(gpu_p)
        quats_n = F.normalize(gpu_p["quats"], dim=-1)
        scales_e = torch.exp(gpu_p["scales"])
        opacs_s = torch.sigmoid(gpu_p["opacities"])
        for hf in frames_subset:
            rw, rh, sc = _scaled_refine_dims(hf["width"], hf["height"], max_res)
            k_mat = torch.tensor(
                [[hf["fx"] * sc, 0.0, hf["cx"] * sc], [0.0, hf["fy"] * sc, hf["cy"] * sc], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=device,
            )
            w2c_t = torch.tensor(hf["worldToCamera"], dtype=torch.float32, device=device)
            gt = _load_frame_tensor_cuda(hf["path"], rw, rh) if device == "cuda" else (
                torch.from_numpy(
                    np.array(Image.open(hf["path"]).convert("RGB").resize((rw, rh), Image.BILINEAR), dtype=np.uint8)
                ).to(device=device, dtype=torch.float32)[None] / 255.0
            )
            renders, _, _ = rasterization(
                means=gpu_p["means"],
                quats=quats_n,
                scales=scales_e,
                opacities=opacs_s,
                colors=colors,
                viewmats=w2c_t[None],
                Ks=k_mat[None],
                width=rw,
                height=rh,
                sh_degree=sh_degree,
                packed=True,
            )
            mse = float(((renders[0].clamp(0, 1) - gt[0]) ** 2).mean().item())
            psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
            del renders, gt, k_mat, w2c_t
    return round(sum(psnrs) / len(psnrs), 2) if psnrs else None


def _cuda_phase_a_render_helper(
    cpu_params: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    sh_degree: int,
    round_dir: Path,
    max_res: int,
    cancel_ev: threading.Event,
    *,
    chunked_camera: bool = False,
    device: str = "cuda",
    max_splats_per_chunk: int | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Standalone Phase A render helper; writes sequential integer-indexed files and leaks zero GPU tensors.

    In `chunked_camera=True` fallback mode, reduces render resolution (`max(256, max_res // 2)`) and
    streams depth-sorted frustum-culled splat chunks to GPU with front-to-back alpha compositing
    instead of uploading the full scene identically on every retry.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from PIL import Image

    records: list[dict[str, Any]] = []
    voids: list[float] = []
    if chunked_camera:
        effective_res = max(256, int(max_res) // 2)
        for cand_idx, cand in enumerate(candidates):
            if cancel_ev.is_set():
                break
            rw, rh, sc = _scaled_refine_dims(cand["width"], cand["height"], effective_res)
            rgb_cpu, alp_cpu = _rasterize_camera_chunked_splats(
                cpu_params,
                cand["worldToCamera"],
                fx=cand["fx"] * sc,
                fy=cand["fy"] * sc,
                cx=cand["cx"] * sc,
                cy=cand["cy"] * sc,
                rw=rw,
                rh=rh,
                sh_degree=sh_degree,
                max_splats_per_chunk=max_splats_per_chunk,
                device=device,
            )
            rgb_u8 = (rgb_cpu.clamp(0, 1) * 255.0).to(torch.uint8).numpy()
            alpha_np = alp_cpu.squeeze(-1).clamp(0, 1).numpy().astype(np.float32)

            void_frac = float((alpha_np < 0.5).mean())
            voids.append(void_frac)
            img_path = round_dir / f"render_{cand_idx:04d}.png"
            alpha_path = round_dir / f"render_{cand_idx:04d}_alpha.npy"
            Image.fromarray(rgb_u8).save(img_path)
            np.save(alpha_path, alpha_np)
            records.append(
                {
                    **cand,
                    "candidateIndex": cand_idx,
                    "renderPath": img_path,
                    "alphaPath": alpha_path,
                    "renderWidth": rw,
                    "renderHeight": rh,
                    "renderScale": sc,
                    "voidFraction": void_frac,
                }
            )
        return records, voids

    gpu_p = {k: v.to(device) for k, v in cpu_params.items()}
    with torch.no_grad():
        colors = _make_gsplat_colors(gpu_p)
        quats_n = F.normalize(gpu_p["quats"], dim=-1)
        scales_e = torch.exp(gpu_p["scales"])
        opacs_s = torch.sigmoid(gpu_p["opacities"])
        for cand_idx, cand in enumerate(candidates):
            if cancel_ev.is_set():
                break
            rw, rh, sc = _scaled_refine_dims(cand["width"], cand["height"], max_res)
            k_mat = torch.tensor(
                [
                    [cand["fx"] * sc, 0.0, cand["cx"] * sc],
                    [0.0, cand["fy"] * sc, cand["cy"] * sc],
                    [0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
                device=device,
            )
            w2c_t = torch.tensor(cand["worldToCamera"], dtype=torch.float32, device=device)
            renders, alphas, _ = rasterization(
                means=gpu_p["means"],
                quats=quats_n,
                scales=scales_e,
                opacities=opacs_s,
                colors=colors,
                viewmats=w2c_t[None],
                Ks=k_mat[None],
                width=rw,
                height=rh,
                sh_degree=sh_degree,
                packed=True,
            )
            rgb_u8 = (renders[0].clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
            alpha_np = alphas[0].squeeze(-1).clamp(0, 1).cpu().numpy().astype(np.float32)
            del renders, alphas, k_mat, w2c_t

            void_frac = float((alpha_np < 0.5).mean())
            voids.append(void_frac)
            # Strictly sequential integer-indexed filenames (NEVER derived from client-supplied camera["id"]).
            img_path = round_dir / f"render_{cand_idx:04d}.png"
            alpha_path = round_dir / f"render_{cand_idx:04d}_alpha.npy"
            Image.fromarray(rgb_u8).save(img_path)
            np.save(alpha_path, alpha_np)
            records.append(
                {
                    **cand,
                    "candidateIndex": cand_idx,
                    "renderPath": img_path,
                    "alphaPath": alpha_path,
                    "renderWidth": rw,
                    "renderHeight": rh,
                    "renderScale": sc,
                    "voidFraction": void_frac,
                }
            )
    return records, voids


def _cuda_phase_b_enhance_helper(
    model_id: str,
    rendered_records: Sequence[dict[str, Any]],
    train_frames: Sequence[dict[str, Any]],
    enh_dir: Path,
    *,
    mode: str,
    strength: str,
    max_res: int,
    cancel_ev: threading.Event,
    low_vram: bool = False,
) -> list[dict[str, Any]]:
    """Standalone Phase B enhance helper; loads/unloads enhancer cleanly and writes sequential integer filenames."""
    import numpy as np
    from PIL import Image

    enhancer = create_enhancer(model_id)
    try:
        try:
            enhancer.load(device="cuda", dtype="bfloat16", low_vram=low_vram)
        except TypeError:
            enhancer.load(device="cuda", dtype="bfloat16")
        enhanced: list[dict[str, Any]] = []
        for item_idx, item in enumerate(rendered_records):
            if cancel_ev.is_set():
                break
            cand_idx = int(item.get("candidateIndex", item_idx))
            ref_idx = int(item.get("nearestRefIndex", 0))
            ref_frame = train_frames[min(max(0, ref_idx), len(train_frames) - 1)]
            with Image.open(item["renderPath"]) as r_pil, Image.open(ref_frame["path"]) as ref_pil:
                r_rgb = r_pil.convert("RGB")
                ew, eh, _ = _scaled_refine_dims(r_rgb.width, r_rgb.height, max_res)
                if r_rgb.size != (ew, eh):
                    r_rgb = r_rgb.resize((ew, eh), Image.BILINEAR)
                ref_rgb = ref_pil.convert("RGB").resize(r_rgb.size, Image.BILINEAR)
                alpha_np = np.load(item["alphaPath"])
                out_img = enhancer.enhance_view(
                    r_rgb,
                    reference_image=ref_rgb,
                    alpha_map=alpha_np,
                    mode=mode,
                    strength=strength,
                )
            # Strictly sequential integer-indexed filenames (NEVER derived from client-supplied camera["id"]).
            out_path = enh_dir / f"enhanced_{cand_idx:04d}.png"
            out_img.save(out_path)
            enhanced.append({**item, "candidateIndex": cand_idx, "enhancedPath": out_path})
            if low_vram:
                clear_cuda_cache()
        return enhanced
    finally:
        enhancer.unload()


def _cuda_phase_c_distill_helper(
    *,
    runner: LocalCUDARunner,
    job_id: str,
    art_dir: Path,
    cpu_params: dict[str, Any],
    sh_degree: int,
    initial_splat_count: int,
    train_frames: Sequence[dict[str, Any]],
    enhanced_records: Sequence[dict[str, Any]],
    round_idx: int,
    num_rounds: int,
    round_steps: int,
    global_step_start: int,
    total_distill_steps: int,
    anchor_weight: float,
    preview_interval: int,
    surface_constraints: Sequence[dict[str, Any]],
    meters_per_unit: float | None,
    strength_plane_weight: float,
    model_id: str,
    max_res: int,
    t0: float,
    cancel_ev: threading.Event,
    active_region_fallback: bool = False,
    real_step_start: int = 0,
    enhanced_step_start: int = 0,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Standalone Phase C distill helper; returns only CPU tensors + plain metadata (zero GPU tensors survive)."""
    import torch
    import torch.nn.functional as F
    from gsplat import MCMCStrategy, rasterization
    from PIL import Image
    from pytorch_msssim import ssim

    active_indices = None
    if active_region_fallback:
        active_indices = _select_active_region_indices(
            cpu_params, enhanced_records, surface_constraints, max_fraction=0.5
        )
        source_cpu = {k: v[active_indices].clone() for k, v in cpu_params.items()}
    else:
        source_cpu = cpu_params

    params = torch.nn.ParameterDict(
        {k: torch.nn.Parameter(v.clone().to("cuda")) for k, v in source_cpu.items()}
    )
    cap_max = max(initial_splat_count, min(int(initial_splat_count * 1.15), initial_splat_count + 250_000))
    optimizers = {
        "means": torch.optim.Adam([params["means"]], lr=6e-5),
        "scales": torch.optim.Adam([params["scales"]], lr=2e-3),
        "quats": torch.optim.Adam([params["quats"]], lr=5e-4),
        "opacities": torch.optim.Adam([params["opacities"]], lr=2e-2),
        "sh0": torch.optim.Adam([params["sh0"]], lr=1.5e-3),
        "shN": torch.optim.Adam([params["shN"]], lr=1.5e-3 / 20.0),
    }
    strategy = None
    strat_state = None
    if not active_region_fallback:
        strategy = MCMCStrategy(
            cap_max=cap_max,
            refine_start_iter=max(50, round_steps // 6),
            refine_stop_iter=max(100, int(round_steps * 0.8)),
        )
        strat_state = strategy.initialize_state()

    last_loss = 0.0
    steps_completed = 0
    real_step_idx = max(0, int(real_step_start))
    enhanced_step_idx = max(0, int(enhanced_step_start))
    round_arts: list[dict[str, Any]] = []

    for local_step in range(round_steps):
        if cancel_ev.is_set():
            break
        global_idx = global_step_start + local_step
        use_real, view_idx, real_step_idx, enhanced_step_idx = select_distill_view_step(
            global_idx,
            real_step_idx,
            enhanced_step_idx,
            num_real_views=len(train_frames),
            num_enhanced_views=len(enhanced_records),
            anchor_real_view_weight=anchor_weight,
        )
        if use_real:
            fr = train_frames[view_idx]
            rw, rh, sc = _scaled_refine_dims(fr["width"], fr["height"], max_res)
            gt = _load_frame_tensor_cuda(fr["path"], rw, rh)
            fx, fy, cx, cy = fr["fx"] * sc, fr["fy"] * sc, fr["cx"] * sc, fr["cy"] * sc
            w2c_t = torch.tensor(fr["worldToCamera"], dtype=torch.float32, device="cuda")
            cam_label = fr["name"]
        else:
            cand = enhanced_records[view_idx]
            rw, rh, sc = _scaled_refine_dims(cand["width"], cand["height"], max_res)
            gt = _load_frame_tensor_cuda(cand["enhancedPath"], rw, rh)
            fx, fy, cx, cy = cand["fx"] * sc, cand["fy"] * sc, cand["cx"] * sc, cand["cy"] * sc
            w2c_t = torch.tensor(cand["worldToCamera"], dtype=torch.float32, device="cuda")
            cam_label = f"cam_{int(cand.get('candidateIndex', 0)):04d}"

        k_mat = torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device="cuda",
        )
        extra_kw = {"radius_clip": 3.0} if active_region_fallback else {}
        renders, _, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=_make_gsplat_colors(params),
            viewmats=w2c_t[None],
            Ks=k_mat[None],
            width=rw,
            height=rh,
            sh_degree=sh_degree,
            packed=True,
            **extra_kw,
        )
        if strategy is not None and strat_state is not None:
            strategy.step_pre_backward(params, optimizers, strat_state, local_step, info)
        l1 = F.l1_loss(renders, gt)
        ssim_loss = 1.0 - ssim(
            renders.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), data_range=1.0
        )
        loss = 0.8 * l1 + 0.2 * ssim_loss
        if surface_constraints and meters_per_unit:
            plane_loss = compute_surface_obb_plane_loss(
                params["means"], params["opacities"], surface_constraints, meters_per_unit
            )
            loss = loss + strength_plane_weight * plane_loss
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if strategy is not None and strat_state is not None:
            strategy.step_post_backward(
                params,
                optimizers,
                strat_state,
                local_step,
                info,
                lr=optimizers["means"].param_groups[0]["lr"],
            )
        last_loss = float(loss.item())
        steps_completed += 1
        cur_global = global_step_start + steps_completed

        if cur_global % 100 == 0 or local_step == round_steps - 1:
            elapsed = max(0.01, time.monotonic() - t0)
            its = cur_global / elapsed
            gpu_info = query_nvidia_gpu() or {}
            gpu_info["providerName"] = runner.provider_name
            runner.store.append_event(
                job_id,
                {
                    "kind": "progress",
                    "phase": "refining",
                    "subphase": "refine:distill",
                    "detail": f"Round {round_idx + 1}/{num_rounds} step {cur_global}/{total_distill_steps} · loss {last_loss:.4f}",
                    "current": cur_global,
                    "total": total_distill_steps,
                    "training": {
                        "backendName": f"gsplat-refine:{model_id}",
                        "deviceName": gpu_info.get("deviceName"),
                        "currentStep": cur_global,
                        "totalSteps": total_distill_steps,
                        "activeSplatCount": int(params["means"].shape[0]),
                        "maxSplatCount": cap_max,
                        "stepsPerSecond": round(its, 2),
                        "elapsedSeconds": round(elapsed, 1),
                        "loss": round(last_loss, 4),
                    },
                    "gpu": gpu_info,
                },
            )

        if cur_global % preview_interval == 0 and cur_global < total_distill_steps:
            prev_path = art_dir / f"refine_preview_step_{cur_global:06d}.ply"
            export_compact_gsplat_preview_ply(
                prev_path,
                means=params["means"],
                scales=params["scales"],
                quats=params["quats"],
                opacities=params["opacities"],
                sh0=params["sh0"],
                max_splats=100_000,
            )
            p_art = runner.store.register_artifact(
                job_id,
                kind="preview-splat",
                label=prev_path.name,
                file_path=prev_path,
                step=cur_global,
            )
            round_arts.append(p_art)
            runner.store.append_event(
                job_id,
                {"kind": "artifact", "phase": "refining", "artifact": p_art},
            )

            render_path = art_dir / f"refine_render_step_{cur_global:06d}.jpg"
            pil_out = Image.fromarray(
                (renders[0].detach().clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
            )
            pil_out.thumbnail((960, 960))
            pil_out.save(render_path, quality=85)
            r_art = runner.store.register_artifact(
                job_id,
                kind="preview-render",
                label=render_path.name,
                file_path=render_path,
                content_type="image/jpeg",
                step=cur_global,
                camera_name=cam_label,
            )
            round_arts.append(r_art)
            runner.store.append_event(
                job_id,
                {"kind": "artifact", "phase": "refining", "artifact": r_art},
            )

        if active_region_fallback and (local_step % 10 == 0) and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if active_region_fallback and active_indices is not None:
        updated_cpu = {k: v.detach().cpu().clone() for k, v in cpu_params.items()}
        for k in updated_cpu:
            updated_cpu[k][active_indices] = params[k].detach().cpu()
    else:
        updated_cpu = {k: v.detach().cpu().clone() for k, v in params.items()}

    return (
        updated_cpu,
        {
            "round": round_idx,
            "steps": steps_completed,
            "realSteps": real_step_idx - max(0, int(real_step_start)),
            "enhancedSteps": enhanced_step_idx - max(0, int(enhanced_step_start)),
            "loss": last_loss,
            "activeRegionFallback": active_region_fallback,
        },
        round_arts,
    )


def _run_two_stage_exhaustive_matching(
    pycolmap: Any,
    db_path: Path,
    *,
    use_gpu: bool = True,
    min_raw_matches: int = 30,
    max_ransac_trials: int = 2000,
) -> None:
    """Split GPU SIFT matching from CPU RANSAC verification to prevent CPU starvation.

    Measured on 800 farmhouse frames on NVIDIA L4 + 12 Xeon vCPUs: default
    `match_exhaustive` spends ~88% of CPU time running 10k-trial RANSAC on noisy
    foliage pairs (~164 min projected). Separating GPU-only matching from filtered
    `verify_matches` keeps the GPU at ~95% util and cuts total matching to 40.8 min.
    """
    import sqlite3

    has_cuda = bool(getattr(pycolmap, "has_cuda", False)) and use_gpu
    device = pycolmap.Device.cuda if has_cuda and hasattr(pycolmap, "Device") else None

    if has_cuda and hasattr(pycolmap, "verify_matches") and hasattr(pycolmap, "FeatureMatchingOptions"):
        match_opts = pycolmap.FeatureMatchingOptions()
        if hasattr(match_opts, "skip_geometric_verification"):
            match_opts.skip_geometric_verification = True
        kwargs: dict[str, Any] = {"matching_options": match_opts}
        if device is not None:
            kwargs["device"] = device
        pycolmap.match_exhaustive(str(db_path), **kwargs)

        # Export candidate pairs with >= min_raw_matches for fast geometric verification.
        pairs_path = db_path.parent / "verified_candidate_pairs.txt"
        con = sqlite3.connect(str(db_path))
        try:
            id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
            rows = con.execute("SELECT pair_id, rows FROM matches WHERE rows >= ?", (min_raw_matches,)).fetchall()
        finally:
            con.close()

        lines: list[str] = []
        for pair_id, _ in rows:
            img2 = pair_id % 2147483647
            img1 = (pair_id - img2) // 2147483647
            n1 = id_to_name.get(img1)
            n2 = id_to_name.get(img2)
            if n1 and n2:
                lines.append(f"{n1} {n2}\n")
        pairs_path.write_text("".join(lines), encoding="utf-8")

        ver_opts = pycolmap.TwoViewGeometryOptions()
        if hasattr(ver_opts, "ransac") and hasattr(ver_opts.ransac, "max_num_trials"):
            ver_opts.ransac.max_num_trials = max_ransac_trials
        pycolmap.verify_matches(str(db_path), str(pairs_path), options=ver_opts)
        return

    if device is not None:
        pycolmap.match_exhaustive(str(db_path), device=device)
    else:
        pycolmap.match_exhaustive(str(db_path))


def _locate_sparse_model(recon_dir: Path) -> Path:
    for tar_path in recon_dir.rglob("*.tar"):
        extract_dir = (recon_dir / "_extracted").resolve()
        extract_dir.mkdir(exist_ok=True)
        with tarfile.open(tar_path, "r:*") as tar:
            members = tar.getmembers()
            if len(members) > 50_000:
                raise ValueError("Reconstruction archive exceeds maximum member count")
            for member in members:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsupported tar entry type: {member.name!r}")
                target = (extract_dir / member.name).resolve()
                if target != extract_dir and extract_dir not in target.parents:
                    raise ValueError(f"Unsafe tar path escapes destination: {member.name!r}")
            if hasattr(tarfile, "data_filter"):
                tar.extractall(extract_dir, filter="data")
            else:
                tar.extractall(extract_dir, members=members)
    for marker in ("cameras.bin", "cameras.txt"):
        found = next(recon_dir.rglob(marker), None)
        if found is not None:
            return found.parent
    raise FileNotFoundError(f"No COLMAP sparse model found under {recon_dir}")


def _is_pinhole_camera(cam: Any) -> bool:
    model_name = str(cam.model).split(".")[-1].upper()
    return model_name in ("PINHOLE", "SIMPLE_PINHOLE")


def _undistort_colmap_to_pinhole(
    pycolmap: Any,
    sparse_dir: Path,
    images_dir: Path,
    undistort_dir: Path,
    *,
    on_progress: Any = None,
) -> tuple[Any, Path]:
    """Load COLMAP sparse model and undistort radial/opencv cameras to PINHOLE, failing clearly if impossible."""
    model = pycolmap.Reconstruction(str(sparse_dir))
    images_root = images_dir.resolve()
    for img in model.images.values():
        img_path = (images_root / img.name).resolve()
        if img_path == images_root or images_root not in img_path.parents:
            raise ValueError(f"COLMAP image path escapes capture root: {img.name!r}")

    distorted = sorted({str(c.model) for c in model.cameras.values() if not _is_pinhole_camera(c)})
    if not distorted:
        return model, images_dir

    if not hasattr(pycolmap, "undistort_images"):
        raise RuntimeError(
            f"Refine requires PINHOLE cameras, but reconstruction uses distorted model(s) {distorted} "
            "and pycolmap.undistort_images is unavailable"
        )

    undistort_dir.mkdir(parents=True, exist_ok=True)
    try:
        pycolmap.undistort_images(str(undistort_dir), str(sparse_dir), str(images_dir))
    except Exception as exc:
        raise RuntimeError(
            f"Camera undistortion failed for distorted model(s) {distorted}: {redact_secrets(str(exc))}"
        ) from exc

    und_cam = next(undistort_dir.rglob("cameras.bin"), None) or next(
        undistort_dir.rglob("cameras.txt"), None
    )
    und_images_dir = undistort_dir / "images"
    if und_cam is None or not und_images_dir.is_dir():
        raise RuntimeError(
            f"Camera undistortion for {distorted} did not produce a PINHOLE reconstruction and undistorted images"
        )
    und_model = pycolmap.Reconstruction(str(und_cam.parent))
    if und_model.num_reg_images() <= 0:
        raise RuntimeError(f"Camera undistortion for {distorted} produced 0 registered images")
    remaining = sorted(
        {str(c.model) for c in und_model.cameras.values() if not _is_pinhole_camera(c)}
    )
    if remaining:
        raise RuntimeError(
            f"Camera undistortion left non-pinhole camera model(s): {remaining}"
        )
    if callable(on_progress):
        on_progress(f"Undistorted cameras ({', '.join(distorted)}) to PINHOLE for refine")
    return und_model, und_images_dir


def _camera_intrinsics(
    cam: Any, width: int, height: int, *, strict_pinhole: bool = False
) -> tuple[float, float, float, float]:
    p = list(cam.params)
    model_name = str(cam.model).split(".")[-1].upper()
    if strict_pinhole and model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(
            f"Distorted camera model {cam.model!r} must be undistorted to PINHOLE before rasterization"
        )
    if model_name == "SIMPLE_PINHOLE" or (
        not strict_pinhole and ("SIMPLE_RADIAL" in model_name or "RADIAL" in model_name)
    ):
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    if len(p) >= 4:
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    return float(max(width, height)), float(max(width, height)), width / 2.0, height / 2.0


def extract_features_compat(pycolmap: Any, db_path: Any, image_path: Any, *, camera_mode: Any, camera_model: str) -> Any:
    """Call pycolmap.extract_features across 4.x versions.

    pycolmap 4.2.x removed the direct `camera_model` kwarg; the camera model must go
    through `ImageReaderOptions`, which older 4.x releases also accept.
    """
    normalized_model = str(camera_model or "OPENCV").strip().upper().replace("-", "_")
    return pycolmap.extract_features(
        str(db_path),
        str(image_path),
        camera_mode=camera_mode,
        reader_options=pycolmap.ImageReaderOptions(camera_model=normalized_model),
    )
