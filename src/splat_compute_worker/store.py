"""Durable job store, capture SHA-256 deduplication cache, and sequenced event log."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection

from .protocol import (
    DEFAULT_CHUNK_SIZE_BYTES,
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_MAX_SPLAT_FILE_BYTES,
    TERMINAL_STATES,
    safe_resolve_under,
    sha256_file,
    utc_now_iso,
    validate_job_id,
    validate_job_submission,
    validate_relative_path,
    validate_sha256_hex,
)
from .refine import validate_splat_ply_file

DEFAULT_GC_MAX_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
DEFAULT_GC_MAX_AGE_DAYS = 7.0
DEFAULT_MAX_JOB_UPLOAD_BYTES = 16 * 1024 * 1024 * 1024  # 16 GiB aggregate upload quota per job
DEFAULT_MIN_FREE_DISK_BYTES = 64 * 1024 * 1024  # 64 MiB free-space headroom
_ROLE_FOLDERS: dict[str, str] = {
    "capture": "capture",
    "reconstruction": "reconstruction",
    "splat": "splat",
}
_STAGING_FILENAMES = (
    "_colab_mkdir_upload.py",
    "_colab_start_trigger.py",
    "_colab_poll.py",
    "remote_worker_payload.py",
)


def _ensure_no_symlink_dirs(trusted_base: Path, target_dir: Path) -> None:
    """Create directories component-by-component from `trusted_base` to `target_dir`, rejecting symlinks."""
    if trusted_base.is_symlink():
        raise ValueError(f"Symlink root directory not allowed: {trusted_base!r}")
    base_resolved = trusted_base.resolve()
    try:
        rel = target_dir.relative_to(base_resolved)
    except ValueError:
        try:
            rel = target_dir.relative_to(trusted_base)
        except ValueError as exc:
            raise ValueError(f"Directory escapes trusted base: {target_dir!r}") from exc
    cursor = base_resolved
    for segment in rel.parts:
        cursor = cursor / segment
        if cursor.is_symlink():
            raise ValueError(f"Symlink directory component not allowed: {segment!r}")
        if not cursor.exists():
            cursor.mkdir(exist_ok=True)
        if cursor.is_symlink() or not cursor.is_dir():
            raise ValueError(f"Non-directory or symlink path component not allowed: {segment!r}")


def _open_regular_nofollow(path: Path, flags: int, mode: int = 0o644) -> int:
    """Open a regular file with O_NOFOLLOW, rejecting symlinks and non-regular files."""
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags | nofollow, mode)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Symlink target not allowed: {path.name!r}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Target path is not a regular file: {path.name!r}")
    except Exception:
        os.close(fd)
        raise
    return fd


def _sha256_regular_nofollow(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 of a regular file opened with O_NOFOLLOW."""
    digest = hashlib.sha256()
    fd = _open_regular_nofollow(path, os.O_RDONLY)
    with os.fdopen(fd, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _has_duplicate_manifest_entries(files: Any) -> bool:
    if not isinstance(files, list):
        return False
    seen: set[tuple[str, str]] = set()
    for item in files:
        if not isinstance(item, dict):
            continue
        key = (str(item.get("role", "")), str(item.get("relativePath", "")))
        if key in seen:
            return True
        seen.add(key)
    return False


class JobConflictError(RuntimeError):
    """Raised when an existing jobId is resubmitted with a different payload."""


class StorageQuotaError(ValueError):
    """Raised when a job or upload exceeds storage quotas or available disk space."""


def _parse_iso_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except ValueError:
        return None


def disk_usage_at(data_dir: Path) -> dict[str, int]:
    root = data_dir.expanduser().resolve()
    jobs_b, cache_b, logs_b = (
        _dir_size_bytes(root / "jobs"),
        _dir_size_bytes(root / "capture-cache"),
        _dir_size_bytes(root / "logs"),
    )
    return {"jobsBytes": jobs_b, "cacheBytes": cache_b, "logsBytes": logs_b, "totalBytes": jobs_b + cache_b + logs_b}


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

    def __init__(
        self,
        data_dir: Path,
        *,
        recover_interrupted: bool = True,
        max_splat_file_bytes: int = DEFAULT_MAX_SPLAT_FILE_BYTES,
        max_job_upload_bytes: int | None = DEFAULT_MAX_JOB_UPLOAD_BYTES,
        min_free_disk_bytes: int = DEFAULT_MIN_FREE_DISK_BYTES,
    ) -> None:
        self.data_dir = data_dir.resolve()
        self.jobs_dir = self.data_dir / "jobs"
        self.cache_dir = self.data_dir / "capture-cache"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.max_splat_file_bytes = max(1, int(max_splat_file_bytes))
        self.max_job_upload_bytes = (
            max(1, int(max_job_upload_bytes)) if max_job_upload_bytes is not None else None
        )
        self.min_free_disk_bytes = max(0, int(min_free_disk_bytes))

        self._lock = threading.RLock()
        self._conditions: dict[str, threading.Condition] = {}
        self._file_locks: dict[str, threading.Lock] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._load_existing(recover_interrupted=recover_interrupted)

    def _load_existing(self, *, recover_interrupted: bool = True) -> None:
        for meta_path in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                rec = JobRecord.from_metadata_dict(json.loads(meta_path.read_text(encoding="utf-8")))
                if not isinstance(rec.submission, dict) or not rec.submission.get("stage"):
                    continue
                self._jobs[rec.job_id] = rec
                self._conditions[rec.job_id] = threading.Condition(self._lock)
                if recover_interrupted and rec.state in ("running", "queued"):
                    msg = "Job interrupted by worker restart"
                    res = {"status": "interrupted", "message": msg, "artifacts": list(rec.artifacts)}
                    self.finish_job(
                        rec.job_id,
                        "interrupted",
                        event_payload={"kind": "failed", "phase": "failed", "detail": msg, "result": res},
                        message=msg,
                        result=res,
                    )
            except Exception:
                continue

    def job_dir(self, job_id: str) -> Path:
        return safe_resolve_under(self.jobs_dir, job_id)

    def input_dir(self, job_id: str, role: str) -> Path:
        folder = _ROLE_FOLDERS.get(role)
        if folder is None:
            raise ValueError(f"Unsupported file role: {role!r}")
        return safe_resolve_under(self.job_dir(job_id), f"inputs/{folder}")

    def safe_input_path(self, job_id: str, role: str, relative_path: str) -> Path:
        """Resolve an input file path validating every component from job_dir through inputs/<role>."""
        folder = _ROLE_FOLDERS.get(role)
        if folder is None:
            raise ValueError(f"Unsupported file role: {role!r}")
        rel = validate_relative_path(relative_path)
        return safe_resolve_under(self.job_dir(job_id), f"inputs/{folder}/{rel}")

    def artifacts_dir(self, job_id: str) -> Path:
        return safe_resolve_under(self.job_dir(job_id), "artifacts")

    def events_log_path(self, job_id: str) -> Path:
        return safe_resolve_under(self.job_dir(job_id), "events.jsonl")

    def _cache_file_path(self, source_capture_id: str, relative_path: str) -> Path:
        safe_capture = validate_relative_path(source_capture_id.replace("/", "_"))
        rel = validate_relative_path(relative_path)
        return safe_resolve_under(self.cache_dir, f"{safe_capture}/{rel}")

    def _file_lock_for(self, key: str) -> threading.Lock:
        with self._lock:
            lock = self._file_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._file_locks[key] = lock
            return lock

    def _check_storage_capacity(self, required_bytes: int, *, check_job_quota: bool = False) -> None:
        if check_job_quota and self.max_job_upload_bytes is not None and required_bytes > self.max_job_upload_bytes:
            raise StorageQuotaError(
                f"Job declared upload size ({required_bytes} bytes) exceeds aggregate quota ({self.max_job_upload_bytes} bytes)"
            )
        if required_bytes <= 0:
            return
        try:
            free_bytes = shutil.disk_usage(self.data_dir).free
        except OSError:
            return
        if free_bytes < required_bytes + self.min_free_disk_bytes:
            raise StorageQuotaError(
                f"Insufficient free disk space: need {required_bytes} bytes plus {self.min_free_disk_bytes} bytes headroom, "
                f"only {free_bytes} bytes available"
            )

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

    def create_or_get_job(
        self,
        raw_payload: dict[str, Any],
        *,
        allowed_refine_models: Collection[str] | None = None,
    ) -> tuple[JobRecord, bool]:
        """Create a job or idempotently return an existing one. Returns (record, created)."""
        raw_stage = str(raw_payload.get("stage", "")).strip() if isinstance(raw_payload, dict) else ""
        raw_job_id = validate_job_id(raw_payload.get("jobId")) if isinstance(raw_payload, dict) else None

        with self._lock:
            existing = self._jobs.get(raw_job_id) if raw_job_id else None
            # Check persisted job idempotency lookup before rejecting historical duplicate-manifest retries
            # for legacy reconstruct/train jobs (brand-new jobs and stage='refine' always reject duplicates).
            allow_legacy_dups = (
                existing is not None
                and raw_stage in ("reconstruct", "train")
                and existing.submission.get("stage") == raw_stage
                and _has_duplicate_manifest_entries(existing.submission.get("files"))
            )
            submission = validate_job_submission(
                raw_payload,
                allowed_refine_models=allowed_refine_models,
                max_splat_file_bytes=self.max_splat_file_bytes,
                allow_duplicate_manifests=allow_legacy_dups,
            )
            job_id = submission["jobId"] or str(uuid.uuid4())
            submission["jobId"] = job_id

            existing = self._jobs.get(job_id)
            if existing is not None:
                if existing.submission != submission:
                    raise JobConflictError(
                        f"Job {job_id!r} already exists with a different submission payload"
                    )
                return existing, False

            # Identify reusable cached capture files before checking required free space.
            cached_matches: list[tuple[dict[str, Any], Path]] = []
            cached_keys: set[str] = set()
            if submission.get("reuseCachedCapture", True):
                src_id = submission["sourceCaptureId"]
                for entry in submission["files"]:
                    if entry["role"] != "capture":
                        continue
                    cached_path = self._cache_file_path(src_id, entry["relativePath"])
                    if cached_path.is_symlink() or not cached_path.is_file():
                        continue
                    if cached_path.stat().st_size != entry["byteCount"]:
                        continue
                    if sha256_file(cached_path) != entry["sha256"]:
                        continue
                    cached_matches.append((entry, cached_path))
                    cached_keys.add(f"{entry['role']}:{entry['relativePath']}")

            required_bytes = sum(
                entry["byteCount"]
                for entry in submission["files"]
                if f"{entry['role']}:{entry['relativePath']}" not in cached_keys
            )
            self._check_storage_capacity(required_bytes, check_job_quota=True)

            rec = JobRecord(job_id=job_id, submission=submission, state="uploading")
            jdir = self.job_dir(job_id)
            (jdir / "inputs" / "capture").mkdir(parents=True, exist_ok=True)
            (jdir / "inputs" / "reconstruction").mkdir(parents=True, exist_ok=True)
            if submission["stage"] == "refine":
                (jdir / "inputs" / "splat").mkdir(parents=True, exist_ok=True)
            self.artifacts_dir(job_id).mkdir(parents=True, exist_ok=True)
            self.events_log_path(job_id).touch(exist_ok=True)

            for entry, cached_path in cached_matches:
                dest = self.safe_input_path(job_id, "capture", entry["relativePath"])
                _ensure_no_symlink_dirs(jdir, dest.parent)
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
        if role not in _ROLE_FOLDERS:
            raise ValueError(f"Unsupported file role: {role!r}")
        rel = validate_relative_path(relative_path)
        expected_digest = validate_sha256_hex(expected_sha256)
        if offset < 0 or total_bytes < 0:
            raise ValueError("offset and totalBytes must be non-negative")
        if offset + len(data) > total_bytes:
            raise ValueError("Chunk exceeds declared totalBytes")
        if role == "splat" and total_bytes > self.max_splat_file_bytes:
            raise ValueError(
                f"Splat upload {rel!r} ({total_bytes} bytes) exceeds maximum allowed size of {self.max_splat_file_bytes} bytes"
            )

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

            jdir = self.job_dir(job_id)
            dest = self.safe_input_path(job_id, role, rel)
            part_rel = f"{rel}.part"
            part_path = self.safe_input_path(job_id, role, part_rel)
            if dest.is_symlink() or part_path.is_symlink():
                raise ValueError(f"Symlink target not allowed for {rel!r}")
            _ensure_no_symlink_dirs(jdir, dest.parent)
            already_accepted = key in rec.accepted_files
            src_capture_id = rec.submission["sourceCaptureId"]

        file_lock = self._file_lock_for(f"{job_id}:{key}")
        with file_lock:
            dest = self.safe_input_path(job_id, role, rel)
            part_path = self.safe_input_path(job_id, role, part_rel)
            if dest.is_symlink() or part_path.is_symlink():
                raise ValueError(f"Symlink target not allowed for {rel!r}")

            # Handle idempotent retry of an already completed file; reject mismatched bytes.
            if already_accepted and dest.is_file():
                fd = _open_regular_nofollow(dest, os.O_RDONLY)
                with os.fdopen(fd, "rb") as handle:
                    handle.seek(offset)
                    existing_slice = handle.read(len(data))
                if existing_slice != data:
                    raise ValueError(
                        f"Inconsistent retry at offset {offset} for completed file {rel!r}"
                    )
                return {
                    "role": role,
                    "relativePath": rel,
                    "receivedBytes": total_bytes,
                    "complete": True,
                    "sha256Verified": True,
                }

            current_size = os.lstat(part_path).st_size if part_path.exists() else 0
            if offset > current_size:
                raise ValueError(
                    f"Chunk offset {offset} leaves a hole after {current_size} received bytes for {rel!r}"
                )

            if offset < current_size:
                overlap_len = min(len(data), current_size - offset)
                if overlap_len > 0:
                    fd = _open_regular_nofollow(part_path, os.O_RDONLY)
                    with os.fdopen(fd, "rb") as handle:
                        handle.seek(offset)
                        existing = handle.read(overlap_len)
                    if existing != data[:overlap_len]:
                        raise ValueError(
                            f"Inconsistent retry at offset {offset} for {rel!r}: bytes differ from previously uploaded data"
                        )
                tail = data[overlap_len:]
                write_offset = current_size
            else:
                tail = data
                write_offset = offset

            if tail:
                self._check_storage_capacity(len(tail), check_job_quota=False)
                fd = _open_regular_nofollow(part_path, os.O_RDWR | os.O_CREAT, 0o644)
                with os.fdopen(fd, "r+b") as handle:
                    handle.seek(write_offset)
                    handle.write(tail)
            elif total_bytes == 0 and offset == 0 and not part_path.exists():
                fd = _open_regular_nofollow(part_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                os.close(fd)

            received_bytes = os.lstat(part_path).st_size if part_path.exists() else 0

            sha_verified = False
            complete = False
            if is_final or (total_bytes == 0 and offset == 0):
                if received_bytes != total_bytes:
                    raise ValueError(
                        f"Incomplete file {rel!r}: expected {total_bytes} bytes, received {received_bytes}"
                    )
                actual_digest = _sha256_regular_nofollow(part_path)
                if actual_digest != expected_digest:
                    part_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for {rel!r}: expected {expected_digest}, got {actual_digest}"
                    )
                if role == "splat":
                    try:
                        validate_splat_ply_file(part_path)
                    except ValueError:
                        part_path.unlink(missing_ok=True)
                        raise
                dest = self.safe_input_path(job_id, role, rel)
                part_path = self.safe_input_path(job_id, role, part_rel)
                if dest.is_symlink() or part_path.is_symlink():
                    raise ValueError(f"Symlink target not allowed for {rel!r}")
                part_path.replace(dest)
                sha_verified = True
                complete = True

                # Populate capture cache so subsequent stages (e.g. train/refine) skip re-upload.
                if role == "capture":
                    cached_path = self._cache_file_path(src_capture_id, rel)
                    _ensure_no_symlink_dirs(self.cache_dir, cached_path.parent)
                    if not cached_path.exists() and not cached_path.is_symlink():
                        try:
                            cached_path.hardlink_to(dest)
                        except OSError:
                            shutil.copy2(dest, cached_path)

                with self._lock:
                    rec_now = self._jobs[job_id]
                    rec_now.accepted_files[key] = dict(declared)
                    rec_now.updated_at = utc_now_iso()
                    self._persist(rec_now)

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
        event.setdefault("stage", rec.submission.get("stage", "unknown") if isinstance(rec.submission, dict) else "unknown")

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
        if "eval" in event and isinstance(event["eval"], dict):
            rec.telemetry["eval"] = event["eval"]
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
        stage: str | None = None,
        include_refine: bool = False,
    ) -> list[dict[str, Any]]:
        """Exact-match query mirroring SplatComputeJobQuery.

        Hides `stage == "refine"` jobs from legacy unfiltered queries unless
        `stage="refine"` or `include_refine=True` is explicitly passed.
        """
        with self._lock:
            results: list[dict[str, Any]] = []
            for rec in self._jobs.values():
                sub = rec.submission
                if stage is not None:
                    if sub["stage"] != stage:
                        continue
                elif not include_refine and sub["stage"] == "refine":
                    continue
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
        return disk_usage_at(self.data_dir)

    def _job_timestamp(self, rec: JobRecord) -> float:
        ts_vals = [t for t in (_parse_iso_timestamp(rec.updated_at),) if t is not None]
        try:
            ts_vals.append((self.job_dir(rec.job_id) / "job.json").stat().st_mtime)
        except OSError:
            pass
        return min(ts_vals) if ts_vals else time.time()

    def _staging_paths_for_job(self, job_id: str) -> list[Path]:
        jdir = self.job_dir(job_id)
        return [jdir / n for n in ("inputs", "work", *_STAGING_FILENAMES) if (jdir / n).exists()]

    def _iter_unprotected_cache_files(self, protected_captures: set[str]) -> list[tuple[float, Path, int]]:
        files: list[tuple[float, Path, int]] = []
        if not self.cache_dir.exists():
            return files
        for entry in self.cache_dir.iterdir():
            if entry.name in protected_captures:
                continue
            candidates = entry.rglob("*") if entry.is_dir() else (entry,)
            for f in candidates:
                try:
                    if f.is_file() and not f.is_symlink():
                        st = f.stat()
                        files.append((st.st_mtime, f, st.st_size))
                except OSError:
                    continue
        files.sort(key=lambda item: item[0])
        return files

    def garbage_collect(
        self,
        *,
        max_bytes: int = DEFAULT_GC_MAX_BYTES,
        max_age_days: float = DEFAULT_GC_MAX_AGE_DAYS,
        dry_run: bool = False,
        protected_job_ids: set[str] | None = None,
        min_artifact_retention_seconds: float = 3600.0,
    ) -> dict[str, Any]:
        """Plan and optionally apply age + size-budget eviction while protecting active work."""
        now = time.time()
        cutoff = now - max(0.0, float(max_age_days)) * 86400.0
        recent_cutoff = now - max(0.0, float(min_artifact_retention_seconds))
        max_bytes = max(0, int(max_bytes))

        with self._lock:
            protected = set(protected_job_ids or ()) | {
                jid for jid, rec in self._jobs.items() if rec.state not in TERMINAL_STATES
            }
            protected_captures = {
                str(rec.submission["sourceCaptureId"]).replace("/", "_")
                for jid in protected
                if (rec := self._jobs.get(jid)) is not None and rec.submission.get("sourceCaptureId")
            }

            before_bytes = _dir_size_bytes(self.jobs_dir) + _dir_size_bytes(self.cache_dir)
            remaining = before_bytes

            terminal_jobs = sorted(
                (
                    (self._job_timestamp(rec), jid, jdir, _dir_size_bytes(jdir))
                    for jid, rec in self._jobs.items()
                    if jid not in protected and (jdir := self.job_dir(jid)).exists()
                ),
                key=lambda item: item[0],
            )
            cache_files = self._iter_unprotected_cache_files(protected_captures)

            # Plan phase (pure, no filesystem mutations so dry-run == real plan).
            jobs_to_remove: list[tuple[str, Path]] = []
            removed_job_ids: set[str] = set()
            staging_to_strip: list[tuple[str, list[Path]]] = []
            stripped_bytes: dict[str, int] = {}
            cache_to_remove: list[Path] = []
            removed_cache_set: set[Path] = set()

            def _plan_job(jid: str, jdir: Path, size: int) -> None:
                nonlocal remaining
                removed_job_ids.add(jid)
                jobs_to_remove.append((jid, jdir))
                remaining = max(0, remaining - size)

            def _plan_cache(path: Path, size: int) -> None:
                nonlocal remaining
                removed_cache_set.add(path)
                cache_to_remove.append(path)
                remaining = max(0, remaining - size)

            # 1. Expired terminal jobs and cache files.
            for ts, jid, jdir, size in terminal_jobs:
                if ts <= cutoff:
                    _plan_job(jid, jdir, size)
            for mtime, fpath, size in cache_files:
                if mtime <= cutoff:
                    _plan_cache(fpath, size)

            # 2a. Over budget: strip staging/inputs from surviving terminal jobs first.
            if remaining > max_bytes:
                for _ts, jid, _jdir, _size in terminal_jobs:
                    if remaining <= max_bytes:
                        break
                    if jid in removed_job_ids:
                        continue
                    paths = self._staging_paths_for_job(jid)
                    freed = sum(
                        _dir_size_bytes(p) if p.is_dir() else (p.stat().st_size if p.is_file() else 0)
                        for p in paths
                    )
                    if freed > 0:
                        staging_to_strip.append((jid, paths))
                        stripped_bytes[jid] = freed
                        remaining = max(0, remaining - freed)

            # 2b. Over budget: evict oldest unprotected capture-cache files.
            if remaining > max_bytes:
                for _mtime, fpath, size in cache_files:
                    if remaining <= max_bytes:
                        break
                    if fpath not in removed_cache_set:
                        _plan_cache(fpath, size)

            # 2c. Over budget: evict oldest remaining terminal jobs outside retention grace window.
            if remaining > max_bytes:
                for ts, jid, jdir, orig_size in terminal_jobs:
                    if remaining <= max_bytes:
                        break
                    if jid not in removed_job_ids and ts <= recent_cutoff:
                        _plan_job(jid, jdir, max(0, orig_size - stripped_bytes.get(jid, 0)))

            # Execution phase.
            if not dry_run:
                for jid, jdir in jobs_to_remove:
                    shutil.rmtree(jdir, ignore_errors=True)
                    self._jobs.pop(jid, None)
                    self._conditions.pop(jid, None)
                    for fkey in [k for k in self._file_locks if k.startswith(f"{jid}:")]:
                        self._file_locks.pop(fkey, None)
                for jid, paths in staging_to_strip:
                    if jid in removed_job_ids:
                        continue
                    for sp in paths:
                        shutil.rmtree(sp, ignore_errors=True) if sp.is_dir() else sp.unlink(missing_ok=True)
                for fpath in cache_to_remove:
                    fpath.unlink(missing_ok=True)
                if self.cache_dir.exists():
                    for root, dirs, files in os.walk(self.cache_dir, topdown=False):
                        root_path = Path(root)
                        if root_path != self.cache_dir and not dirs and not files:
                            try:
                                root_path.rmdir()
                            except OSError:
                                pass

            after_bytes = (
                (_dir_size_bytes(self.jobs_dir) + _dir_size_bytes(self.cache_dir))
                if not dry_run
                else remaining
            )
            return {
                "dryRun": dry_run,
                "maxBytes": max_bytes,
                "maxAgeDays": max_age_days,
                "totalBytesBefore": before_bytes,
                "totalBytesAfter": after_bytes,
                "freedBytes": max(0, before_bytes - after_bytes),
                "removedJobs": [jid for jid, _ in jobs_to_remove],
                "cleanedStagingJobs": [jid for jid, _ in staging_to_strip],
                "removedCacheFiles": [
                    p.relative_to(self.cache_dir).as_posix() if p.is_relative_to(self.cache_dir) else p.name
                    for p in cache_to_remove
                ],
                "protectedJobs": sorted(protected),
            }
