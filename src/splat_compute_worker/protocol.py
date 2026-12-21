"""Protocol constants, path safety, hashing, and payload validation for Splats Compute HTTP v1."""

from __future__ import annotations

import hashlib
import math
import posixpath
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection

from .refine import (
    DEFAULT_MAX_SPLAT_FILE_BYTES,
    REFINE_MODEL_REGISTRY,
    VALID_COORDINATE_SPACES,
    VALID_REFINE_MODES,
    VALID_REFINE_STRENGTHS,
    VALID_SURFACE_KINDS,
    validate_rigid_w2c_matrix,
)

PROTOCOL_VERSION = 1
DEFAULT_CHUNK_SIZE_BYTES = 4 * 1024 * 1024  # 4 MiB
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 15
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_PUT_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

VALID_STAGES = frozenset({"reconstruct", "train", "refine"})
VALID_ROLES = frozenset({"capture", "reconstruction", "splat"})
VALID_CAMERA_GROUPINGS = frozenset({"single", "auto", "per_folder"})
VALID_MATCHERS = frozenset({"exhaustive", "sequential", "pairs"})
_CAMERA_MODEL_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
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


_RAW_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}\b"
)

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "token",
        "authorization",
        "proxy_authorization",
        "api_key",
        "apikey",
        "proxy_token",
        "proxytoken",
        "secret",
        "jwt",
        "password",
        "passwd",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "bearer_token",
        "client_secret",
        "private_key",
        "colab_runtime_proxy_token",
        "x_api_key",
        "x_auth_token",
        "x_colab_runtime_proxy_token",
    }
)
_SENSITIVE_KEY_SUFFIXES = (
    "_token",
    "_secret",
    "_password",
    "_passwd",
    "_api_key",
    "_apikey",
    "_jwt",
    "_authorization",
    "_private_key",
)
_SENSITIVE_KEY_PREFIXES = (
    "secret_",
    "api_key_",
    "proxy_token_",
    "auth_token_",
)

_SECRET_PATTERNS = (
    (re.compile(r"(colab-runtime-proxy-token=)(?!\[REDACTED\])[^\s&\"'}\]\\]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"((?:Bearer|Basic)\s+)(?!\[REDACTED\])[^\s\"'}\]\\,;]+", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(
            r'(["\'](?:access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|'
            r'bearer[_-]?token|proxy[_-]?token|colab[-_]runtime[-_]proxy[-_]token|'
            r'api[_-]?key|x[-_]api[-_]key|x[-_]auth[-_]token|authorization|'
            r'proxy[-_]authorization|client[_-]?secret|private[_-]?key|'
            r'secret|jwt|password|passwd|token)["\']\s*:\s*["\'])(?!\[REDACTED\])[^"\']+(["\'])',
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])((?:authorization|proxy[-_]authorization|x[-_]api[-_]key|"
            r"x[-_]auth[-_]token|x[-_]proxy[-_]token|proxy[-_]token|"
            r"x[-_]colab[-_]runtime[-_]proxy[-_]token|colab[-_]runtime[-_]proxy[-_]token)\s*:\s*[\"']?)"
            r"(?!Bearer\s+|Basic\s+|\[REDACTED\])[^\s,;\"'}\]\\]+([\"']?)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])((?:access[_-]?token|refresh[_-]?token|id[_-]?token|auth[_-]?token|"
            r"bearer[_-]?token|proxy[_-]?token|colab[-_]runtime[-_]proxy[-_]token|"
            r"api[_-]?key|x[-_]api[-_]key|client[_-]?secret|"
            r"private[_-]?key|secret|jwt|password|passwd|token)\s*=\s*[\"']?)"
            r"(?!\[REDACTED\])[^&\s\"'}\]\\,;]+([\"']?)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]\2",
    ),
    (_RAW_JWT_RE, "[REDACTED]"),
)


def _is_sensitive_key(key: Any) -> bool:
    """Return True if a mapping key names a secret/credential/token field."""
    if not isinstance(key, str):
        return False
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key.strip())
    norm = re.sub(r"[^a-z0-9]+", "_", snake.lower()).strip("_")
    if not norm:
        return False
    if norm in _SENSITIVE_KEY_EXACT:
        return True
    if norm.endswith(_SENSITIVE_KEY_SUFFIXES):
        return True
    if norm.startswith(_SENSITIVE_KEY_PREFIXES):
        return True
    return False


def _redact_sensitive_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return "[REDACTED]" if value else ""
    if isinstance(value, (bytes, bytearray, int, float)):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {k: _redact_sensitive_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_sensitive_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_sensitive_value(v) for v in value)
    return "[REDACTED]"


def redact_secrets(text: str) -> str:
    """Strip proxy/auth/OAuth/JWT/API tokens from CLI/error/traceback text before it reaches events, status, or logs."""
    result = str(text)
    for pat, repl in _SECRET_PATTERNS:
        result = pat.sub(repl, result)
    return result


def redact_secrets_in_obj(value: Any) -> Any:
    """Recursively redact secrets in structured dict keys and strings nested inside dicts/lists."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        redacted: dict[Any, Any] = {}
        for k, v in value.items():
            safe_k = redact_secrets(k) if isinstance(k, str) else k
            if _is_sensitive_key(k):
                redacted[safe_k] = _redact_sensitive_value(v)
            else:
                redacted[safe_k] = redact_secrets_in_obj(v)
        return redacted
    if isinstance(value, list):
        return [redact_secrets_in_obj(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets_in_obj(v) for v in value)
    return value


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


def _reject_symlink_chain(base: Path, target: Path, label: str) -> None:
    """Ensure `base` and every relative path component down to `target` is NOT a symlink."""
    if base.is_symlink():
        raise ValueError(f"Symlink path component not allowed: {label!r}")
    try:
        rel = target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Path escapes trusted root directory: {label!r}") from exc
    cursor = base
    for segment in rel.parts:
        cursor = cursor / segment
        if cursor.is_symlink():
            raise ValueError(f"Symlink path component not allowed: {label!r}")


def safe_resolve_under(
    root: Path, relative_path: str, *, trusted_root: Path | None = None
) -> Path:
    """Resolve `relative_path` strictly inside `root` while rejecting any symlink component.

    When `trusted_root` is provided, every component from `trusted_root` through `root`
    (for example `inputs` and `inputs/<role>`) is also verified not to be a symlink
    before resolving `root`.
    """
    normalized = validate_relative_path(relative_path)
    if trusted_root is not None:
        _reject_symlink_chain(trusted_root, root, relative_path)
    elif root.is_symlink():
        raise ValueError(f"Symlink root directory not allowed: {root!r}")

    root_resolved = root.resolve()
    if trusted_root is not None:
        trusted_resolved = trusted_root.resolve()
        try:
            root_resolved.relative_to(trusted_resolved)
        except ValueError as exc:
            raise ValueError(f"Root directory escapes trusted root: {root!r}") from exc

    cursor = root_resolved
    for segment in normalized.split("/"):
        if not segment:
            continue
        cursor = cursor / segment
        if cursor.is_symlink():
            raise ValueError(f"Symlink path component not allowed: {relative_path!r}")
    target = cursor.resolve()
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


def validate_file_manifest(
    entry: dict[str, Any], *, strict_byte_count: bool = False
) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise ValueError("Each file manifest entry must be an object")
    role = str(entry.get("role", "")).strip()
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported file role: {role!r}")
    relative_path = validate_relative_path(str(entry.get("relativePath", "")))
    raw_bytes = entry.get("byteCount", -1)
    if strict_byte_count:
        if isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int):
            raise ValueError(f"byteCount must be an integer for {relative_path!r}")
        byte_count = int(raw_bytes)
    else:
        if isinstance(raw_bytes, bool) or isinstance(raw_bytes, float):
            raise ValueError(f"byteCount must be an integer for {relative_path!r}")
        if isinstance(raw_bytes, int):
            byte_count = int(raw_bytes)
        elif isinstance(raw_bytes, str):
            stripped = raw_bytes.strip()
            if not stripped or not re.fullmatch(r"[+-]?[0-9]+", stripped):
                raise ValueError(f"byteCount must be an integer for {relative_path!r}")
            byte_count = int(stripped)
        else:
            raise ValueError(f"byteCount must be an integer for {relative_path!r}")
    if byte_count < 0:
        raise ValueError(f"byteCount must be >= 0 for {relative_path!r}")
    digest = validate_sha256_hex(str(entry.get("sha256", "")))
    return {
        "role": role,
        "relativePath": relative_path,
        "byteCount": byte_count,
        "sha256": digest,
    }


def _require_finite_float(raw: Any, field_name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be a finite number")
    return val


def _require_bounded_int(
    raw: Any, field_name: str, *, min_value: int, max_value: int
) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{field_name} must be an integer")
    if raw < min_value or raw > max_value:
        raise ValueError(f"{field_name} must be in [{min_value}, {max_value}], got {raw}")
    return int(raw)


def _validate_surface_constraint(raw: Any, idx: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"surfaceConstraints[{idx}] must be an object")
    kind = str(raw.get("kind", "")).strip()
    if kind not in VALID_SURFACE_KINDS:
        raise ValueError(
            f"surfaceConstraints[{idx}].kind must be one of {sorted(VALID_SURFACE_KINDS)}, got {kind!r}"
        )

    raw_center = raw.get("center")
    if not isinstance(raw_center, (list, tuple)) or len(raw_center) != 3:
        raise ValueError(f"surfaceConstraints[{idx}].center must be a list of 3 finite floats")
    center = [_require_finite_float(v, f"surfaceConstraints[{idx}].center[{i}]") for i, v in enumerate(raw_center)]

    raw_quat = raw.get("rotationXYZW")
    if not isinstance(raw_quat, (list, tuple)) or len(raw_quat) != 4:
        raise ValueError(f"surfaceConstraints[{idx}].rotationXYZW must be a list of 4 finite floats")
    quat = [_require_finite_float(v, f"surfaceConstraints[{idx}].rotationXYZW[{i}]") for i, v in enumerate(raw_quat)]
    q_norm = math.sqrt(sum(c * c for c in quat))
    if not math.isfinite(q_norm) or abs(q_norm - 1.0) > 1e-3:
        raise ValueError(
            f"surfaceConstraints[{idx}].rotationXYZW must be a normalized unit quaternion (norm={q_norm:.6f})"
        )

    raw_extents = raw.get("halfExtentsXZ")
    if not isinstance(raw_extents, (list, tuple)) or len(raw_extents) != 2:
        raise ValueError(f"surfaceConstraints[{idx}].halfExtentsXZ must be a list of 2 positive floats")
    extents = [
        _require_finite_float(v, f"surfaceConstraints[{idx}].halfExtentsXZ[{i}]")
        for i, v in enumerate(raw_extents)
    ]
    if extents[0] <= 0.0 or extents[1] <= 0.0:
        raise ValueError(f"surfaceConstraints[{idx}].halfExtentsXZ values must be > 0")

    thickness = _require_finite_float(raw.get("thicknessMeters"), f"surfaceConstraints[{idx}].thicknessMeters")
    if thickness <= 0.0 or thickness > 100.0:
        raise ValueError(
            f"surfaceConstraints[{idx}].thicknessMeters must be in (0, 100], got {thickness}"
        )

    return {
        "kind": kind,
        "center": center,
        "rotationXYZW": quat,
        "halfExtentsXZ": extents,
        "thicknessMeters": thickness,
    }


_CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_target_camera(raw: Any, idx: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"targetCameras[{idx}] must be an object")
    raw_id = raw.get("id")
    if not isinstance(raw_id, str):
        raise ValueError(f"targetCameras[{idx}].id must be a non-empty string")
    if raw_id != raw_id.strip():
        raise ValueError(
            f"targetCameras[{idx}].id {raw_id!r} must not contain leading or trailing whitespace"
        )
    cam_id = raw_id
    if (
        not cam_id
        or len(cam_id) > 64
        or ".." in cam_id
        or "/" in cam_id
        or "\\" in cam_id
        or "\x00" in cam_id
        or not _CAMERA_ID_RE.match(cam_id)
    ):
        raise ValueError(
            f"targetCameras[{idx}].id {raw_id!r} must be a 1-64 char canonical identifier ([A-Za-z0-9][A-Za-z0-9._-]*)"
        )
    w2c = validate_rigid_w2c_matrix(raw.get("worldToCamera"))
    width = _require_bounded_int(raw.get("width"), f"targetCameras[{idx}].width", min_value=1, max_value=16384)
    height = _require_bounded_int(raw.get("height"), f"targetCameras[{idx}].height", min_value=1, max_value=16384)
    fx = _require_finite_float(raw.get("fx"), f"targetCameras[{idx}].fx")
    fy = _require_finite_float(raw.get("fy"), f"targetCameras[{idx}].fy")
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"targetCameras[{idx}] fx and fy must be > 0")
    cx = _require_finite_float(raw.get("cx"), f"targetCameras[{idx}].cx")
    cy = _require_finite_float(raw.get("cy"), f"targetCameras[{idx}].cy")
    return {
        "id": cam_id,
        "worldToCamera": w2c,
        "width": width,
        "height": height,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
    }


def validate_refine_config(
    raw: Any,
    *,
    files: list[dict[str, Any]],
    allowed_refine_models: Collection[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize refineConfig strictly for stage=='refine'."""
    if not isinstance(raw, dict):
        raise ValueError("refineConfig must be an object for stage='refine'")

    mode = str(raw.get("mode", "")).strip()
    if mode not in VALID_REFINE_MODES:
        raise ValueError(f"refineConfig.mode must be one of {sorted(VALID_REFINE_MODES)}, got {mode!r}")

    model = str(raw.get("model", "")).strip()
    if not model or model not in REFINE_MODEL_REGISTRY:
        raise ValueError(
            f"refineConfig.model must be a supported model ID ({sorted(REFINE_MODEL_REGISTRY)}), got {model!r}"
        )
    if allowed_refine_models is not None and model not in allowed_refine_models:
        raise ValueError(
            f"Refine model {model!r} is not enabled on this worker (advertised: {sorted(allowed_refine_models)})"
        )
    descriptor = REFINE_MODEL_REGISTRY[model]
    if mode not in descriptor["modes"]:
        raise ValueError(
            f"Refine model {model!r} does not support mode {mode!r} (supported: {descriptor['modes']})"
        )

    strength = str(raw.get("strength", "balanced")).strip()
    if strength not in VALID_REFINE_STRENGTHS:
        raise ValueError(
            f"refineConfig.strength must be one of {sorted(VALID_REFINE_STRENGTHS)}, got {strength!r}"
        )

    distill_steps = _require_bounded_int(
        raw.get("distillSteps", 1500), "refineConfig.distillSteps", min_value=1, max_value=20_000
    )
    anchor_weight = _require_finite_float(
        raw.get("anchorRealViewWeight", 0.7), "refineConfig.anchorRealViewWeight"
    )
    if anchor_weight < 0.0 or anchor_weight > 1.0:
        raise ValueError(f"refineConfig.anchorRealViewWeight must be in [0.0, 1.0], got {anchor_weight}")

    preview_interval = _require_bounded_int(
        raw.get("previewIntervalSteps", 250),
        "refineConfig.previewIntervalSteps",
        min_value=1,
        max_value=20_000,
    )

    coord_space = str(raw.get("coordinateSpace", "parent-ply-v1")).strip()
    if coord_space not in VALID_COORDINATE_SPACES:
        raise ValueError(
            f"refineConfig.coordinateSpace must be one of {sorted(VALID_COORDINATE_SPACES)}, got {coord_space!r}"
        )

    raw_scale = raw.get("metersPerSourceUnit")
    meters_per_unit: float | None = None
    if raw_scale is not None:
        meters_per_unit = _require_finite_float(raw_scale, "refineConfig.metersPerSourceUnit")
        if meters_per_unit <= 0.0:
            raise ValueError("refineConfig.metersPerSourceUnit must be > 0")

    raw_constraints = raw.get("surfaceConstraints")
    if raw_constraints is None:
        raw_constraints = []
    if not isinstance(raw_constraints, list):
        raise ValueError("refineConfig.surfaceConstraints must be a list")
    if len(raw_constraints) > 64:
        raise ValueError("refineConfig.surfaceConstraints cannot exceed 64 entries")
    surface_constraints = [_validate_surface_constraint(c, idx) for idx, c in enumerate(raw_constraints)]
    if surface_constraints and meters_per_unit is None:
        raise ValueError(
            "refineConfig.metersPerSourceUnit is required whenever surfaceConstraints are supplied"
        )

    raw_targets = raw.get("targetCameras")
    if raw_targets is None:
        raw_targets = []
    if not isinstance(raw_targets, list):
        raise ValueError("refineConfig.targetCameras must be a list")
    if mode == "fill_angles":
        if not (3 <= len(raw_targets) <= 12):
            raise ValueError(
                f"refineConfig.targetCameras must contain 3..12 pins for mode='fill_angles', got {len(raw_targets)}"
            )
    elif len(raw_targets) > 12:
        raise ValueError(
            f"refineConfig.targetCameras cannot exceed 12 entries, got {len(raw_targets)}"
        )
    target_cameras = [_validate_target_camera(cam, idx) for idx, cam in enumerate(raw_targets)]
    seen_cam_ids: set[str] = set()
    for cam in target_cameras:
        if cam["id"] in seen_cam_ids:
            raise ValueError(f"Duplicate targetCameras id: {cam['id']!r}")
        seen_cam_ids.add(cam["id"])

    # Enforce model-declared reference frame & reconstruction requirements.
    has_capture = any(f["role"] == "capture" for f in files)
    has_recon = any(f["role"] == "reconstruction" for f in files)
    if descriptor["requiresReferenceFrames"] and not has_capture:
        raise ValueError(
            f"Refine model {model!r} requires at least one reference frame (role='capture')"
        )
    if descriptor["requiresReconstruction"] and not has_recon:
        raise ValueError(
            f"Refine model {model!r} requires a solved reconstruction (role='reconstruction')"
        )

    return {
        "mode": mode,
        "model": model,
        "strength": strength,
        "distillSteps": distill_steps,
        "anchorRealViewWeight": anchor_weight,
        "previewIntervalSteps": preview_interval,
        "coordinateSpace": coord_space,
        "metersPerSourceUnit": meters_per_unit,
        "surfaceConstraints": surface_constraints,
        "targetCameras": target_cameras,
    }


_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def normalize_camera_model_name(raw: Any, field_name: str = "cameraModel") -> str:
    """Normalize a COLMAP camera model name (e.g. 'simple-radial' -> 'SIMPLE_RADIAL')."""
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a non-empty string")
    normalized = raw.strip().upper().replace("-", "_")
    if not normalized or not _CAMERA_MODEL_NAME_RE.match(normalized):
        raise ValueError(
            f"Invalid camera model name for {field_name}: {raw!r}"
        )
    return normalized


def validate_camera_group_name(raw: Any) -> str:
    """Validate a single top-level folder camera group name (no separators or traversal)."""
    if not isinstance(raw, str):
        raise ValueError("cameraModelsByGroup keys must be non-empty strings")
    if raw != raw.strip():
        raise ValueError(f"Camera group name {raw!r} must not have leading/trailing whitespace")
    if not raw or raw in (".", "..") or ".." in raw or "/" in raw or "\\" in raw or "\x00" in raw:
        raise ValueError(f"Invalid camera group name: {raw!r}")
    return raw


def validate_job_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    if cleaned in (".", "..") or ".." in cleaned or not _JOB_ID_RE.match(cleaned):
        raise ValueError(f"Invalid jobId {raw!r}: must be a single canonical identifier")
    return cleaned


def validate_job_submission(
    payload: dict[str, Any],
    *,
    allowed_refine_models: Collection[str] | None = None,
    max_splat_file_bytes: int = DEFAULT_MAX_SPLAT_FILE_BYTES,
    allow_duplicate_manifests: bool = False,
) -> dict[str, Any]:
    """Validate a POST /v1/jobs payload and normalize defaults.

    Legacy `reconstruct` and `train` normalized dicts remain 100% identical (no `refineConfig` key)
    so idempotency checks against persisted jobs never drift.
    """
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
    files = [
        validate_file_manifest(item, strict_byte_count=(stage == "refine"))
        for item in raw_files
    ]

    # Enforce canonical unique manifest keys across all roles for stage='refine' and brand-new jobs.
    # Persisted historical legacy reconstruct/train idempotency retries may pass allow_duplicate_manifests=True.
    if stage == "refine" or not allow_duplicate_manifests:
        seen_keys: set[tuple[str, str]] = set()
        for item in files:
            key = (item["role"], item["relativePath"])
            if key in seen_keys:
                raise ValueError(f"Duplicate file manifest entry: {item['role']}:{item['relativePath']!r}")
            seen_keys.add(key)

    splat_files = [f for f in files if f["role"] == "splat"]
    if stage == "refine":
        if len(splat_files) != 1:
            raise ValueError(
                f"stage='refine' requires exactly 1 declared splat .ply file (role='splat'), got {len(splat_files)}"
            )
        splat_entry = splat_files[0]
        if not splat_entry["relativePath"].lower().endswith(".ply"):
            raise ValueError(
                f"Splat input file must have .ply extension, got {splat_entry['relativePath']!r}"
            )
        if splat_entry["byteCount"] <= 0:
            raise ValueError("Splat input .ply byteCount must be > 0")
        if splat_entry["byteCount"] > max_splat_file_bytes:
            raise ValueError(
                f"Splat input {splat_entry['relativePath']!r} ({splat_entry['byteCount']} bytes) "
                f"exceeds maximum allowed size of {max_splat_file_bytes} bytes"
            )
    elif splat_files:
        raise ValueError(f"role='splat' is only supported for stage='refine', not stage={stage!r}")

    recon_raw = payload.get("reconstructionConfig") or {}
    if not isinstance(recon_raw, dict):
        raise ValueError("reconstructionConfig must be an object")

    raw_match_pairs = recon_raw.get("matchPairsPath")
    match_pairs_path: str | None = None
    if raw_match_pairs is not None:
        if not isinstance(raw_match_pairs, str):
            raise ValueError("reconstructionConfig.matchPairsPath must be a string")
        match_pairs_path = validate_relative_path(raw_match_pairs)

    raw_matcher = recon_raw.get("matcher")
    if raw_matcher is None:
        matcher = "pairs" if match_pairs_path is not None else "exhaustive"
    else:
        matcher = str(raw_matcher).strip().lower()
        if matcher not in VALID_MATCHERS:
            raise ValueError(
                f"reconstructionConfig.matcher must be one of {sorted(VALID_MATCHERS)}, got {raw_matcher!r}"
            )

    if matcher == "pairs" and match_pairs_path is None:
        raise ValueError("reconstructionConfig.matchPairsPath is required when matcher='pairs'")
    if match_pairs_path is not None and matcher != "pairs":
        raise ValueError(
            f"reconstructionConfig.matchPairsPath requires matcher='pairs', got matcher={matcher!r}"
        )
    if stage == "reconstruct" and match_pairs_path is not None:
        has_pairs_file = any(
            f["role"] in ("reconstruction", "capture") and f["relativePath"] == match_pairs_path
            for f in files
        )
        if not has_pairs_file:
            raise ValueError(
                f"reconstructionConfig.matchPairsPath {match_pairs_path!r} must match a declared file "
                "with role 'reconstruction' or 'capture'"
            )

    recon_cfg: dict[str, Any] = {
        "solver": str(recon_raw.get("solver", "glomap")),
        "matcher": matcher,
        "cameraModel": normalize_camera_model_name(
            recon_raw.get("cameraModel", "SIMPLE_RADIAL"), "reconstructionConfig.cameraModel"
        ),
        "singleCamera": bool(recon_raw.get("singleCamera", True)),
        "useGpu": bool(recon_raw.get("useGpu", True)),
    }

    if "cameraGrouping" in recon_raw and recon_raw["cameraGrouping"] is not None:
        grouping = str(recon_raw["cameraGrouping"]).strip().lower()
        if grouping not in VALID_CAMERA_GROUPINGS:
            raise ValueError(
                f"reconstructionConfig.cameraGrouping must be one of {sorted(VALID_CAMERA_GROUPINGS)}, "
                f"got {recon_raw['cameraGrouping']!r}"
            )
        recon_cfg["cameraGrouping"] = grouping

    if "cameraModelsByGroup" in recon_raw and recon_raw["cameraModelsByGroup"] is not None:
        raw_by_group = recon_raw["cameraModelsByGroup"]
        if not isinstance(raw_by_group, dict):
            raise ValueError(
                "reconstructionConfig.cameraModelsByGroup must be an object mapping group -> cameraModel"
            )
        recon_cfg["cameraModelsByGroup"] = {
            validate_camera_group_name(k): normalize_camera_model_name(
                v, f"reconstructionConfig.cameraModelsByGroup[{str(k)!r}]"
            )
            for k, v in sorted(raw_by_group.items(), key=lambda kv: str(kv[0]))
        }

    if match_pairs_path is not None:
        recon_cfg["matchPairsPath"] = match_pairs_path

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

    normalized: dict[str, Any] = {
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

    if stage == "refine":
        normalized["refineConfig"] = validate_refine_config(
            payload.get("refineConfig"),
            files=files,
            allowed_refine_models=allowed_refine_models,
        )

    return normalized
