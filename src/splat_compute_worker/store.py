"""Durable job store, capture SHA-256 deduplication cache, and sequenced event log."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .protocol import (
    DEFAULT_CHUNK_SIZE_BYTES,
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    TERMINAL_STATES,
    safe_resolve_under,
    sha256_file,
    utc_now_iso,
    validate_job_submission,
    validate_relative_path,
    validate_sha256_hex,
)

DEFAULT_GC_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_GC_MAX_AGE_DAYS = 7.0
_STAGING_FILENAMES = (
    "_colab_mkdir_upload.py",
    "_colab_start_trigger.py",
    "_colab_poll.py",
    "remote_worker_payload.py",
)


class JobConflictError(RuntimeError):
    """Raised when an existing jobId is resubmitted with a different payload."""


def _parse_iso_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except ValueError:
        return None


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


@dataclass
class JobRecord:
    job_id: str
    submission: dict[str, Any]
    state: str = "uploading"
    last_event_sequence: int = 0
    message: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    heartbeat_at: str | None = None
    accepted_files: dict[str, dict[str, Any]] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "jobId": self.job_id,
            "submission": self.submission,
            "state": self.state,
            "lastEventSequence": self.last_event_sequence,
            "message": self.message,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "heartbeatAt": self.heartbeat_at,
            "acceptedFiles": list(self.accepted_files.values()),
            "artifacts": self.artifacts,
            "telemetry": self.telemetry,
            "result": self.result,
        }

    @classmethod
    def from_metadata_dict(cls, data: dict[str, Any]) -> "JobRecord":
        accepted = {
            f"{item['role']}:{item['relativePath']}": item
            for item in data.get("acceptedFiles", [])
        }
        return cls(
            job_id=data["jobId"],
            submission=data["submission"],
            state=data["state"],
            last_event_sequence=int(data.get("lastEventSequence", 0)),
            message=data.get("message"),
            created_at=data.get("createdAt", utc_now_iso()),
            updated_at=data.get("updatedAt", utc_now_iso()),
            heartbeat_at=data.get("heartbeatAt"),
            accepted_files=accepted,
            artifacts=list(data.get("artifacts", [])),
            telemetry=dict(data.get("telemetry", {})),
            result=data.get("result"),
        )


class JobStore:
    """Thread-safe, disk-backed job store supporting resumable uploads and SSE replay."""

    def __init__(self, data_dir: Path, *, recover_interrupted: bool = True) -> None:
        self.data_dir = data_dir.resolve()
        self.jobs_dir = self.data_dir / "jobs"
        self.cache_dir = self.data_dir / "capture-cache"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conditions: dict[str, threading.Condition] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._load_existing(recover_interrupted=recover_interrupted)

    def _load_existing(self, *, recover_interrupted: bool = True) -> None:
        for meta_path in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                rec = JobRecord.from_metadata_dict(raw)
                self._jobs[rec.job_id] = rec
                self._conditions[rec.job_id] = threading.Condition(self._lock)
                if recover_interrupted and rec.state in ("running", "queued"):
                    msg = "Job interrupted by worker restart"
                    res = {
                        "status": "interrupted",
                        "message": msg,
                        "artifacts": list(rec.artifacts),
                    }
                    self.finish_job(
                        rec.job_id,
                        "interrupted",
                        event_payload={
                            "kind": "failed",
                            "phase": "failed",
                            "detail": msg,
                            "result": res,
                        },
                        message=msg,
                        result=res,
                    )
            except Exception:
                continue

    def job_dir(self, job_id: str) -> Path:
        return safe_resolve_under(self.jobs_dir, job_id)

    def input_dir(self, job_id: str, role: str) -> Path:
        folder = "capture" if role == "capture" else "reconstruction"
        return self.job_dir(job_id) / "inputs" / folder

    def artifacts_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "artifacts"

    def events_log_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "events.jsonl"

    def _cache_file_path(self, source_capture_id: str, relative_path: str) -> Path:
        safe_capture = validate_relative_path(source_capture_id.replace("/", "_"))
        return safe_resolve_under(self.cache_dir / safe_capture, relative_path)

    def _persist(self, rec: JobRecord) -> None:
        jdir = self.job_dir(rec.job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        meta_path = jdir / "job.json"
        tmp_path = jdir / "job.json.tmp"
        tmp_path.write_text(
            json.dumps(rec.to_metadata_dict(), indent=2, sort_keys=False),
            encoding="utf-8",
        )
        tmp_path.replace(meta_path)

    def _condition_for(self, job_id: str) -> threading.Condition:
        cond = self._conditions.get(job_id)
        if cond is None:
            cond = threading.Condition(self._lock)
            self._conditions[job_id] = cond
        return cond

    def create_or_get_job(self, raw_payload: dict[str, Any]) -> tuple[JobRecord, bool]:
        """Create a job or idempotently return an existing one. Returns (record, created)."""
        submission = validate_job_submission(raw_payload)
        job_id = submission["jobId"] or str(uuid.uuid4())
        submission["jobId"] = job_id

        with self._lock:
            existing = self._jobs.get(job_id)
            if existing is not None:
                if existing.submission != submission:
                    raise JobConflictError(
                        f"Job {job_id!r} already exists with a different submission payload"
                    )
                return existing, False

            rec = JobRecord(job_id=job_id, submission=submission, state="uploading")
            jdir = self.job_dir(job_id)
            (jdir / "inputs" / "capture").mkdir(parents=True, exist_ok=True)
            (jdir / "inputs" / "reconstruction").mkdir(parents=True, exist_ok=True)
            self.artifacts_dir(job_id).mkdir(parents=True, exist_ok=True)
            self.events_log_path(job_id).touch(exist_ok=True)

            # Reuse capture files already cached under sourceCaptureId with matching SHA-256.
            if submission.get("reuseCachedCapture", True):
                src_id = submission["sourceCaptureId"]
                for entry in submission["files"]:
                    if entry["role"] != "capture":
                        continue
                    cached_path = self._cache_file_path(src_id, entry["relativePath"])
                    if not cached_path.is_file():
                        continue
                    if cached_path.stat().st_size != entry["byteCount"]:
                        continue
                    if sha256_file(cached_path) != entry["sha256"]:
                        continue
                    dest = safe_resolve_under(
                        self.input_dir(job_id, "capture"), entry["relativePath"]
                    )
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        dest.hardlink_to(cached_path)
                    except OSError:
                        shutil.copy2(cached_path, dest)
                    key = f"{entry['role']}:{entry['relativePath']}"
                    rec.accepted_files[key] = dict(entry)

            self._jobs[job_id] = rec
            self._condition_for(job_id)
            self._persist(rec)
            return rec, True

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def missing_files(self, rec: JobRecord) -> list[dict[str, Any]]:
        missing: list[dict[str, Any]] = []
        for entry in rec.submission["files"]:
            key = f"{entry['role']}:{entry['relativePath']}"
            if key not in rec.accepted_files:
                missing.append(entry)
        return missing

    def creation_response(self, rec: JobRecord) -> dict[str, Any]:
        with self._lock:
            return {
                "jobId": rec.job_id,
                "stage": rec.submission["stage"],
                "state": rec.state,
                "lastEventSequence": rec.last_event_sequence,
                "acceptedFiles": list(rec.accepted_files.values()),
                "missingFiles": self.missing_files(rec),
                "chunkSizeBytes": DEFAULT_CHUNK_SIZE_BYTES,
                "heartbeatIntervalSeconds": DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
            }

    def receive_file_chunk(
        self,
        job_id: str,
        role: str,
        relative_path: str,
        offset: int,
        total_bytes: int,
        expected_sha256: str,
        is_final: bool,
        data: bytes,
    ) -> dict[str, Any]:
        rel = validate_relative_path(relative_path)
        expected_digest = validate_sha256_hex(expected_sha256)
        if offset < 0 or total_bytes < 0:
            raise ValueError("offset and totalBytes must be non-negative")
        if offset + len(data) > total_bytes:
            raise ValueError("Chunk exceeds declared totalBytes")

        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError(f"Unknown job {job_id}")
            if rec.state not in ("uploading", "queued"):
                raise RuntimeError(f"Job {job_id} is not accepting uploads (state={rec.state})")

            key = f"{role}:{rel}"
            declared = next(
                (
                    item
                    for item in rec.submission["files"]
                    if item["role"] == role and item["relativePath"] == rel
                ),
                None,
            )
            if declared is None:
                raise ValueError(f"Undeclared file {key!r} for job {job_id}")
            if declared["byteCount"] != total_bytes or declared["sha256"] != expected_digest:
                raise ValueError(f"File metadata mismatch for {key!r}")

            dest = safe_resolve_under(self.input_dir(job_id, role), rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            part_path = dest.with_name(dest.name + ".part")

        # Write chunk outside the global lock for concurrent chunked uploads.
        if offset == 0 and part_path.exists():
            part_path.unlink()
        mode = "r+b" if part_path.exists() else "wb"
        with part_path.open(mode) as handle:
            handle.seek(offset)
            handle.write(data)
        received_bytes = part_path.stat().st_size

        sha_verified = False
        complete = False
        if is_final or (total_bytes == 0 and offset == 0):
            if received_bytes != total_bytes:
                raise ValueError(
                    f"Incomplete file {rel!r}: expected {total_bytes} bytes, received {received_bytes}"
                )
            actual_digest = sha256_file(part_path)
            if actual_digest != expected_digest:
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {rel!r}: expected {expected_digest}, got {actual_digest}"
                )
            part_path.replace(dest)
            sha_verified = True
            complete = True

            # Populate capture cache so subsequent stages (e.g. train after reconstruct) skip re-upload.
            if role == "capture":
                src_id = rec.submission["sourceCaptureId"]
                cached_path = self._cache_file_path(src_id, rel)
                cached_path.parent.mkdir(parents=True, exist_ok=True)
                if not cached_path.exists():
                    try:
                        cached_path.hardlink_to(dest)
                    except OSError:
                        shutil.copy2(dest, cached_path)

            with self._lock:
                rec.accepted_files[key] = dict(declared)
                rec.updated_at = utc_now_iso()
                self._persist(rec)

        return {
            "role": role,
            "relativePath": rel,
            "receivedBytes": received_bytes,
            "complete": complete,
            "sha256Verified": sha_verified,
        }

    def mark_state(
        self,
        job_id: str,
        state: str,
        message: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> JobRecord:
        with self._lock:
            rec = self._jobs[job_id]
            rec.state = state
            if message is not None:
                rec.message = message
            if result is not None:
                rec.result = result
            rec.updated_at = utc_now_iso()
            self._persist(rec)
            self._condition_for(job_id).notify_all()
            return rec

    def touch_heartbeat(
        self, job_id: str, gpu_telemetry: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            now = utc_now_iso()
            rec.heartbeat_at = now
            rec.updated_at = now
            if gpu_telemetry:
                rec.telemetry.update(gpu_telemetry)
            self._persist(rec)

    def register_artifact(
        self,
        job_id: str,
        *,
        kind: str,
        label: str,
        file_path: Path,
        content_type: str = "application/octet-stream",
        step: int | None = None,
        camera_name: str | None = None,
        psnr: float | None = None,
        artifact_id: str | None = None,
    ) -> dict[str, Any]:
        """Register an output or preview file in the job's artifact registry."""
        art_dir = self.artifacts_dir(job_id).resolve()
        resolved = file_path.resolve()
        try:
            rel_path = resolved.relative_to(art_dir).as_posix()
        except ValueError:
            # Copy external file into job's artifacts dir so Range download serves it safely.
            target = safe_resolve_under(art_dir, resolved.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved, target)
            resolved = target
            rel_path = resolved.relative_to(art_dir).as_posix()

        aid = artifact_id or f"{kind}-{uuid.uuid4().hex[:10]}"
        entry: dict[str, Any] = {
            "id": aid,
            "kind": kind,
            "label": label,
            "relativePath": rel_path,
            "byteCount": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
            "contentType": content_type,
            "createdAt": utc_now_iso(),
        }
        if step is not None:
            entry["step"] = step
        if camera_name is not None:
            entry["cameraName"] = camera_name
        if psnr is not None:
            entry["psnr"] = psnr

        with self._lock:
            rec = self._jobs[job_id]
            rec.artifacts.append(entry)
            rec.updated_at = utc_now_iso()
            self._persist(rec)
        return entry

    def resolve_artifact_path(self, job_id: str, artifact_id: str) -> tuple[dict[str, Any], Path] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            match = next((a for a in rec.artifacts if a["id"] == artifact_id), None)
            if match is None:
                return None
            path = safe_resolve_under(self.artifacts_dir(job_id), match["relativePath"])
            if not path.is_file():
                return None
            return dict(match), path

    def _append_event_locked(self, rec: JobRecord, event_payload: dict[str, Any]) -> dict[str, Any]:
        seq = rec.last_event_sequence + 1
        now = utc_now_iso()
        event = dict(event_payload)
        event["sequence"] = seq
        event.setdefault("occurredAt", now)
        event.setdefault("stage", rec.submission["stage"])

        line = json.dumps(event, separators=(",", ":")) + "\n"
        with self.events_log_path(rec.job_id).open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()

        rec.last_event_sequence = seq
        rec.updated_at = now
        rec.heartbeat_at = now
        if "gpu" in event and isinstance(event["gpu"], dict):
            rec.telemetry["gpu"] = event["gpu"]
        if "training" in event and isinstance(event["training"], dict):
            rec.telemetry["training"] = event["training"]
        if "reconstruction" in event and isinstance(event["reconstruction"], dict):
            rec.telemetry["reconstruction"] = event["reconstruction"]
        if "detail" in event and event["detail"]:
            rec.message = str(event["detail"])
        return event

    def append_event(self, job_id: str, event_payload: dict[str, Any]) -> dict[str, Any]:
        """Append one durably sequenced event to `events.jsonl` and wake SSE listeners."""
        with self._lock:
            rec = self._jobs[job_id]
            event = self._append_event_locked(rec, event_payload)
            self._persist(rec)
            self._condition_for(job_id).notify_all()
            return event

    def finish_job(
        self,
        job_id: str,
        state: str,
        *,
        event_payload: dict[str, Any],
        message: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Atomically commit a terminal event and terminal state under one lock."""
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec.state in TERMINAL_STATES:
                return None
            event = self._append_event_locked(rec, event_payload)
            rec.state = state
            if message is not None:
                rec.message = message
            if result is not None:
                rec.result = result
            rec.updated_at = utc_now_iso()
            self._persist(rec)
            self._condition_for(job_id).notify_all()
            return event

    def read_events_after(self, job_id: str, after_sequence: int) -> list[dict[str, Any]]:
        path = self.events_log_path(job_id)
        if not path.is_file():
            return []
        events: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if int(item.get("sequence", 0)) > after_sequence:
                    events.append(item)
        return events

    def wait_for_events(
        self, job_id: str, after_sequence: int, timeout: float
    ) -> tuple[list[dict[str, Any]], str]:
        """Block until new events arrive after `after_sequence`, job becomes terminal, or timeout."""
        cond = self._condition_for(job_id)
        with cond:
            rec = self._jobs.get(job_id)
            if rec is None:
                return [], "unknown"
            if rec.last_event_sequence > after_sequence:
                return self.read_events_after(job_id, after_sequence), rec.state
            if rec.state in TERMINAL_STATES:
                return [], rec.state
            cond.wait(timeout=timeout)
            rec = self._jobs.get(job_id)
            if rec is None:
                return [], "unknown"
            return self.read_events_after(job_id, after_sequence), rec.state

    def query_jobs(
        self,
        *,
        attempt_id: str | None = None,
        source_capture_id: str | None = None,
        capture_session_id: str | None = None,
        runs_product_loop: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Exact-match query mirroring SplatComputeJobQuery."""
        with self._lock:
            results: list[dict[str, Any]] = []
            for rec in self._jobs.values():
                sub = rec.submission
                if attempt_id is not None and sub["attemptId"] != attempt_id:
                    continue
                if source_capture_id is not None and sub["sourceCaptureId"] != source_capture_id:
                    continue
                if capture_session_id is not None and sub.get("captureSessionId") != capture_session_id:
                    continue
                if (
                    runs_product_loop is not None
                    and bool(sub.get("runsProductLoop", False)) != runs_product_loop
                ):
                    continue
                results.append(self.summary_dict(rec))
            results.sort(key=lambda item: item["updatedAt"], reverse=True)
            return results

    def summary_dict(self, rec: JobRecord) -> dict[str, Any]:
        sub = rec.submission
        return {
            "jobId": rec.job_id,
            "stage": sub["stage"],
            "attemptId": sub["attemptId"],
            "sourceCaptureId": sub["sourceCaptureId"],
            "captureSessionId": sub.get("captureSessionId"),
            "state": rec.state,
            "lastEventSequence": rec.last_event_sequence,
            "message": rec.message,
            "updatedAt": rec.updated_at,
            "heartbeatAt": rec.heartbeat_at,
            "telemetry": rec.telemetry,
        }

    def status_dict(self, rec: JobRecord) -> dict[str, Any]:
        with self._lock:
            data = self.summary_dict(rec)
            data["artifacts"] = list(rec.artifacts)
            data["result"] = rec.result
            data["acceptedFiles"] = list(rec.accepted_files.values())
            data["missingFiles"] = self.missing_files(rec)
            return data

    def disk_usage_bytes(self) -> dict[str, int]:
        jobs_bytes = _dir_size_bytes(self.jobs_dir)
        cache_bytes = _dir_size_bytes(self.cache_dir)
        logs_bytes = _dir_size_bytes(self.data_dir / "logs")
        return {
            "jobsBytes": jobs_bytes,
            "cacheBytes": cache_bytes,
            "logsBytes": logs_bytes,
            "totalBytes": jobs_bytes + cache_bytes + logs_bytes,
        }

    def _job_timestamp(self, rec: JobRecord) -> float:
        candidates: list[float] = []
        parsed = _parse_iso_timestamp(rec.updated_at)
        if parsed is not None:
            candidates.append(parsed)
        meta_path = self.job_dir(rec.job_id) / "job.json"
        try:
            candidates.append(meta_path.stat().st_mtime)
        except OSError:
            pass
        return min(candidates) if candidates else time.time()

    def _staging_paths_for_job(self, job_id: str) -> list[Path]:
        jdir = self.job_dir(job_id)
        paths: list[Path] = []
        for sub in ("inputs", "work"):
            candidate = jdir / sub
            if candidate.exists():
                paths.append(candidate)
        for name in _STAGING_FILENAMES:
            candidate = jdir / name
            if candidate.exists():
                paths.append(candidate)
        return paths

    def garbage_collect(
        self,
        *,
        max_bytes: int = DEFAULT_GC_MAX_BYTES,
        max_age_days: float = DEFAULT_GC_MAX_AGE_DAYS,
        dry_run: bool = False,
        protected_job_ids: set[str] | None = None,
        min_artifact_retention_seconds: float = 3600.0,
    ) -> dict[str, Any]:
        """Purge expired or over-budget terminal jobs and capture-cache LRU while protecting active work."""
        now = time.time()
        cutoff = now - max(0.0, float(max_age_days)) * 86400.0
        max_bytes = max(0, int(max_bytes))

        with self._lock:
            protected: set[str] = set(protected_job_ids or ())
            for jid, rec in self._jobs.items():
                if rec.state not in TERMINAL_STATES:
                    protected.add(jid)

            protected_captures: set[str] = set()
            for jid in protected:
                rec = self._jobs.get(jid)
                if rec is not None:
                    src_id = rec.submission.get("sourceCaptureId")
                    if src_id:
                        protected_captures.add(src_id.replace("/", "_"))

            jobs_before = _dir_size_bytes(self.jobs_dir)
            cache_before = _dir_size_bytes(self.cache_dir)
            before_bytes = jobs_before + cache_before
            remaining_bytes = before_bytes

            terminal_jobs: list[tuple[float, str, Path, int]] = []
            for jid, rec in self._jobs.items():
                if jid in protected:
                    continue
                jdir = self.job_dir(jid)
                if not jdir.exists():
                    continue
                terminal_jobs.append((self._job_timestamp(rec), jid, jdir, _dir_size_bytes(jdir)))
            terminal_jobs.sort(key=lambda item: item[0])

            cache_files: list[tuple[float, Path, int]] = []
            if self.cache_dir.exists():
                for entry in self.cache_dir.iterdir():
                    if entry.name in protected_captures:
                        continue
                    if entry.is_dir():
                        for f in entry.rglob("*"):
                            try:
                                if f.is_file() and not f.is_symlink():
                                    st = f.stat()
                                    cache_files.append((st.st_mtime, f, st.st_size))
                            except OSError:
                                continue
                    elif entry.is_file() and not entry.is_symlink():
                        try:
                            st = entry.stat()
                            cache_files.append((st.st_mtime, entry, st.st_size))
                        except OSError:
                            continue
            cache_files.sort(key=lambda item: item[0])

            removed_jobs: list[str] = []
            cleaned_staging_jobs: list[str] = []
            removed_cache_files: list[str] = []
            removed_job_set: set[str] = set()
            removed_cache_set: set[Path] = set()

            def _remove_job(jid: str, jdir: Path, size: int) -> None:
                nonlocal remaining_bytes
                removed_job_set.add(jid)
                removed_jobs.append(jid)
                remaining_bytes = max(0, remaining_bytes - size)
                if not dry_run:
                    shutil.rmtree(jdir, ignore_errors=True)
                    self._jobs.pop(jid, None)
                    self._conditions.pop(jid, None)

            def _remove_cache_file(path: Path, size: int) -> None:
                nonlocal remaining_bytes
                removed_cache_set.add(path)
                try:
                    rel = path.relative_to(self.cache_dir).as_posix()
                except ValueError:
                    rel = path.name
                removed_cache_files.append(rel)
                remaining_bytes = max(0, remaining_bytes - size)
                if not dry_run:
                    path.unlink(missing_ok=True)

            # 1. Age-based eviction of terminal jobs and non-protected capture-cache files.
            for ts, jid, jdir, size in terminal_jobs:
                if ts <= cutoff:
                    _remove_job(jid, jdir, size)

            for mtime, fpath, size in cache_files:
                if mtime <= cutoff:
                    _remove_cache_file(fpath, size)

            # 2a. Size-budget eviction: first strip staging/inputs from surviving terminal jobs.
            stripped_staging_bytes: dict[str, int] = {}
            if remaining_bytes > max_bytes:
                for _ts, jid, _jdir, _size in terminal_jobs:
                    if remaining_bytes <= max_bytes:
                        break
                    if jid in removed_job_set:
                        continue
                    staging_paths = self._staging_paths_for_job(jid)
                    freed_staging = 0
                    for sp in staging_paths:
                        freed_staging += _dir_size_bytes(sp) if sp.is_dir() else (sp.stat().st_size if sp.is_file() else 0)
                        if not dry_run:
                            if sp.is_dir():
                                shutil.rmtree(sp, ignore_errors=True)
                            else:
                                sp.unlink(missing_ok=True)
                    if freed_staging > 0:
                        stripped_staging_bytes[jid] = freed_staging
                        cleaned_staging_jobs.append(jid)
                        remaining_bytes = max(0, remaining_bytes - freed_staging)

            # 2b. Size-budget eviction: capture-cache LRU (oldest first).
            if remaining_bytes > max_bytes:
                for _mtime, fpath, size in cache_files:
                    if remaining_bytes <= max_bytes:
                        break
                    if fpath in removed_cache_set:
                        continue
                    _remove_cache_file(fpath, size)

            # 2c. Size-budget eviction: oldest remaining terminal jobs (protecting freshly finished outputs).
            if remaining_bytes > max_bytes:
                recent_cutoff = now - max(0.0, min_artifact_retention_seconds)
                for ts, jid, jdir, orig_size in terminal_jobs:
                    if remaining_bytes <= max_bytes:
                        break
                    if jid in removed_job_set or ts > recent_cutoff:
                        continue
                    cur_size = (
                        _dir_size_bytes(jdir)
                        if not dry_run
                        else max(0, orig_size - stripped_staging_bytes.get(jid, 0))
                    )
                    _remove_job(jid, jdir, cur_size)

            # Clean up empty capture-cache subdirectories.
            if not dry_run and self.cache_dir.exists():
                for root, dirs, files in os.walk(self.cache_dir, topdown=False):
                    root_path = Path(root)
                    if root_path == self.cache_dir:
                        continue
                    if not dirs and not files:
                        try:
                            root_path.rmdir()
                        except OSError:
                            pass

            after_bytes = (
                (_dir_size_bytes(self.jobs_dir) + _dir_size_bytes(self.cache_dir))
                if not dry_run
                else remaining_bytes
            )
            return {
                "dryRun": dry_run,
                "maxBytes": max_bytes,
                "maxAgeDays": max_age_days,
                "totalBytesBefore": before_bytes,
                "totalBytesAfter": after_bytes,
                "freedBytes": max(0, before_bytes - after_bytes),
                "removedJobs": removed_jobs,
                "cleanedStagingJobs": cleaned_staging_jobs,
                "removedCacheFiles": removed_cache_files,
                "protectedJobs": sorted(protected),
            }
