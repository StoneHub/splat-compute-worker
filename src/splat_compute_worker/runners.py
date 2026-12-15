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
from typing import Any

from .preview import (
    export_compact_gsplat_preview_ply,
    write_sh0_preview_ply,
    write_sparse_points_as_splat_ply,
)
from .protocol import PROTOCOL_VERSION, TERMINAL_STATES, utc_now_iso
from .store import JobRecord, JobStore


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

    def health_metadata(self) -> dict[str, Any]:
        return {
            "ok": True,
            "provider": self.provider_name,
            "gpu": query_nvidia_gpu(),
            "capabilities": {
                "reconstruct": True,
                "glomap": True,
                "train": True,
                "previewSplat": True,
                "previewRenders": True,
                "resumableUpload": True,
                "rangeDownload": True,
                "sseEvents": True,
            },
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

            self.store.mark_state(job_id, "running", message="Starting remote job")
            self._log_job_event("job_started", job_id, stage=rec.submission["stage"])
            self.store.append_event(
                job_id,
                {
                    "kind": "started",
                    "phase": "reconstructing"
                    if rec.submission["stage"] == "reconstruct"
                    else "training",
                    "detail": f"Started {rec.submission['stage']} on {self.provider_name}",
                },
            )
            self.execute(rec, cancel_ev)
        except Exception as exc:
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, "Job cancelled")
            else:
                msg = str(exc)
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

    def __init__(self, store: JobStore, step_delay_seconds: float = 0.05) -> None:
        super().__init__(store)
        self.step_delay_seconds = step_delay_seconds

    def health_metadata(self) -> dict[str, Any]:
        meta = super().health_metadata()
        meta["gpu"] = {
            "deviceName": "Mock NVIDIA L4",
            "vramTotalBytes": 24 * 1024**3,
            "driverVersion": "580.82.07-mock",
        }
        return meta

    def execute(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        if rec.submission["stage"] == "reconstruct":
            self._execute_reconstruct(rec, cancel_ev)
        else:
            self._execute_train(rec, cancel_ev)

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


class LocalCUDARunner(JobRunner):
    """Linux/NVIDIA CUDA executor using pycolmap (COLMAP/GLOMAP) and gsplat."""

    provider_name = "linux-cuda"

    def execute(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        if rec.submission["stage"] == "reconstruct":
            self._run_reconstruct(rec, cancel_ev)
        else:
            self._run_train(rec, cancel_ev)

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


def _camera_intrinsics(cam: Any, width: int, height: int) -> tuple[float, float, float, float]:
    p = list(cam.params)
    model_name = str(cam.model).upper()
    if "SIMPLE_PINHOLE" in model_name or "SIMPLE_RADIAL" in model_name or "RADIAL" in model_name:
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
