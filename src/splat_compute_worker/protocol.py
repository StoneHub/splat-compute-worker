"""Protocol constants, path safety, hashing, and payload validation for Splats Compute HTTP v1."""

from __future__ import annotations

import hashlib
import posixpath
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
DEFAULT_CHUNK_SIZE_BYTES = 4 * 1024 * 1024  # 4 MiB
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 15
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_PUT_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

VALID_STAGES = frozenset({"reconstruct", "train"})
VALID_ROLES = frozenset({"capture", "reconstruction"})
VALID_STATES = frozenset(
    {"uploading", "queued", "running", "succeeded", "failed", "cancelled", "interrupted"}
)
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled", "interrupted"})


def is_loopback_host(host: str) -> bool:
    """Return True only for explicit loopback hostnames/addresses."""
    return host.strip().lower() in LOOPBACK_HOSTS
VALID_EVENT_KINDS = frozenset(
    {
        "started",
        "loading",
        "progress",
        "artifact",
        "eval",
        "warning",
        "log",
        "finished",
        "cancelled",
        "failed",
    }
)


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with Z suffix."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_relative_path(relative_path: str) -> str:
    """Validate and normalize a POSIX relative path against traversal attacks."""
    if not relative_path or "\x00" in relative_path:
        raise ValueError("Relative path must be a non-empty string without null bytes.")
    if relative_path.startswith("/") or relative_path.startswith("\\"):
        raise ValueError(f"Absolute path not allowed: {relative_path!r}")
    normalized = posixpath.normpath(relative_path.replace("\\", "/"))
    if normalized in (".", "..") or normalized.startswith("../") or "/../" in normalized:
        raise ValueError(f"Path traversal not allowed: {relative_path!r}")
    return normalized


def safe_resolve_under(root: Path, relative_path: str) -> Path:
    """Resolve `relative_path` strictly inside `root`."""
    normalized = validate_relative_path(relative_path)
    root_resolved = root.resolve()
    target = (root_resolved / normalized).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes root directory: {relative_path!r}") from exc
    return target


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hex SHA-256 of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_sha256_hex(value: str) -> str:
    lowered = value.strip().lower()
    if len(lowered) != 64 or any(ch not in "0123456789abcdef" for ch in lowered):
        raise ValueError(f"Invalid SHA-256 hex digest: {value!r}")
    return lowered


def validate_file_manifest(entry: dict[str, Any]) -> dict[str, Any]:
    role = str(entry.get("role", "")).strip()
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported file role: {role!r}")
    relative_path = validate_relative_path(str(entry.get("relativePath", "")))
    byte_count = int(entry.get("byteCount", -1))
    if byte_count < 0:
        raise ValueError(f"byteCount must be >= 0 for {relative_path!r}")
    digest = validate_sha256_hex(str(entry.get("sha256", "")))
    return {
        "role": role,
        "relativePath": relative_path,
        "byteCount": byte_count,
        "sha256": digest,
    }


_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_job_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    if cleaned in (".", "..") or ".." in cleaned or not _JOB_ID_RE.match(cleaned):
        raise ValueError(f"Invalid jobId {raw!r}: must be a single canonical identifier")
    return cleaned


def validate_job_submission(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a POST /v1/jobs payload and normalize defaults."""
    stage = str(payload.get("stage", "")).strip()
    if stage not in VALID_STAGES:
        raise ValueError(f"stage must be one of {sorted(VALID_STAGES)}, got {stage!r}")
    attempt_id = str(payload.get("attemptId", "")).strip()
    source_capture_id = str(payload.get("sourceCaptureId", "")).strip()
    if not attempt_id:
        raise ValueError("attemptId is required")
    if not source_capture_id:
        raise ValueError("sourceCaptureId is required")
    raw_files = payload.get("files")
    if not isinstance(raw_files, list):
        raise ValueError("files must be a list of file manifests")
    files = [validate_file_manifest(item) for item in raw_files]

    recon_raw = payload.get("reconstructionConfig") or {}
    recon_cfg = {
        "solver": str(recon_raw.get("solver", "glomap")),
        "matcher": str(recon_raw.get("matcher", "exhaustive")),
        "cameraModel": str(recon_raw.get("cameraModel", "SIMPLE_RADIAL")),
        "singleCamera": bool(recon_raw.get("singleCamera", True)),
        "useGpu": bool(recon_raw.get("useGpu", True)),
    }

    train_raw = payload.get("trainingConfig") or {}
    train_cfg = {
        "trainer": str(train_raw.get("trainer", "gsplat")),
        "iterations": int(train_raw.get("iterations", 10_000)),
        "maxSplats": int(train_raw.get("maxSplats", 3_000_000)),
        "maxResolution": int(train_raw.get("maxResolution", 2160)),
        "previewIntervalSteps": int(train_raw.get("previewIntervalSteps", 1000)),
        "previewMaxSplats": int(train_raw.get("previewMaxSplats", 100_000)),
        "previewRenderIntervalSteps": int(train_raw.get("previewRenderIntervalSteps", 500)),
        "scenePrep": train_raw.get("scenePrep"),
    }

    return {
        "jobId": validate_job_id(payload.get("jobId")),
        "stage": stage,
        "attemptId": attempt_id,
        "sourceCaptureId": source_capture_id,
        "componentId": payload.get("componentId"),
        "captureSessionId": payload.get("captureSessionId"),
        "runsProductLoop": bool(payload.get("runsProductLoop", False)),
        "reuseCachedCapture": bool(payload.get("reuseCachedCapture", True)),
        "reconstructionConfig": recon_cfg,
        "trainingConfig": train_cfg,
        "files": files,
    }
