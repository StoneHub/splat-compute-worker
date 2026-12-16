"""Self-contained script executed inside a Google Colab GPU VM by ColabBridgeRunner.

Reads `/content/job_inputs/submission.json`, installs missing packages (`pycolmap`, `gsplat`,
`pytorch-msssim`), runs reconstruction (GLOMAP/COLMAP) or training (`gsplat`), writes structured
events to `/content/job_out/events.jsonl`, emits compact SH0 preview PLYs + rendered JPEGs,
and touches `/content/job_out/DONE` when finished.
"""

from __future__ import annotations

import array
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import types
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

EVENTS_PATH = Path("/content/job_out/events.jsonl")
OUT_DIR = Path("/content/job_out")
INPUT_DIR = Path("/content/job_inputs")
DONE_PATH = OUT_DIR / "DONE"
SH_C0 = 0.28209479177387814
DIFIX_REF_HF_REVISION = "d4830559772a5795c9d136302c5b197d6418d3fb"
COLAB_SUPPORTED_REFINE_MODELS = frozenset({"difix_ref"})

# Prebuilt AOT CUDA wheels of gsplat hosted on GitHub Releases to eliminate 3.5-13.8 min JIT compile on Colab.
# Matched strictly on (pythonTag, torchMajorMinor, cudaVersion, machine) with SHA-256 verification and
# automatic fallback to stock PyPI `pip install gsplat` whenever Colab upgrades Python/PyTorch/CUDA.
PREBUILT_GSPLAT_WHEELS: tuple[dict[str, str], ...] = (
    {
        "gsplatVersion": "1.5.3",
        "pythonTag": "cp313",
        "torchMajorMinor": "2.14",
        "cudaVersion": "13.0",
        "machine": "x86_64",
        "filename": "gsplat-1.5.3-cp313-cp313-linux_x86_64.whl",
        "url": (
            "https://github.com/StoneHub/splat-compute-worker/releases/download/"
            "wheels-gsplat-1.5.3-cu130-torch2.14-cp313/"
            "gsplat-1.5.3-cp313-cp313-linux_x86_64.whl"
        ),
        "sha256": "fe081cee5df8e4587fd83a7b7b41c2696d43aa28aa88ad2e471b293ad549b76f",
        "arches": "7.5;8.0;8.9+PTX",
    },
)

MAX_PLY_HEADER_BYTES = 64 * 1024
MAX_PLY_VERTICES = 50_000_000
PLY_VALIDATE_CHUNK_VERTICES = 65_536
_REQUIRED_3DGS_PROPS = frozenset(
    {
        "x", "y", "z",
        "f_dc_0", "f_dc_1", "f_dc_2",
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    }
)
_SH_REST_COUNT_TO_DEGREE = {0: 0, 9: 1, 24: 2, 45: 3}
_F_REST_NAME_RE = re.compile(r"^f_rest_(0|[1-9][0-9]*)$")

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
    result = str(text)
    for pat, repl in _SECRET_PATTERNS:
        result = pat.sub(repl, result)
    return result


def _redact_obj(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            safe_k = redact_secrets(k) if isinstance(k, str) else k
            if _is_sensitive_key(k):
                out[safe_k] = _redact_sensitive_value(v)
            else:
                out[safe_k] = _redact_obj(v)
        return out
    if isinstance(value, list):
        return [_redact_obj(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_obj(v) for v in value)
    return value


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def emit(event: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_event = _redact_obj(dict(event))
    safe_event.setdefault("occurredAt", now_iso())
    with EVENTS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(safe_event, separators=(",", ":")) + "\n")
        handle.flush()


def query_gpu() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "deviceName": parts[0],
            "utilizationPercent": float(parts[1]),
            "vramUsedBytes": int(float(parts[2]) * 1024 * 1024),
            "vramTotalBytes": int(float(parts[3]) * 1024 * 1024),
        }
    except Exception:
        return {}


def _parse_major_minor(version_str: str | None) -> str:
    if not version_str:
        return ""
    m = re.match(r"^\s*(\d+)\.(\d+)", str(version_str))
    return f"{m.group(1)}.{m.group(2)}" if m else ""


def _resolve_prebuilt_gsplat_wheel(
    *,
    python_tag: str | None = None,
    torch_version: str | None = None,
    cuda_version: str | None = None,
    machine: str | None = None,
    system_name: str | None = None,
) -> dict[str, str] | None:
    """Match the current Linux/Python/PyTorch/CUDA ABI to a verified prebuilt AOT gsplat wheel."""
    if (os.environ.get("SPLAT_DISABLE_PREBUILT_GSPLAT") or "").strip().lower() in ("1", "true", "yes"):
        return None

    override_url = (os.environ.get("SPLAT_GSPLAT_WHEEL_URL") or "").strip()
    if override_url:
        if not override_url.startswith("https://"):
            return None
        override_name = Path(override_url.split("?", 1)[0]).name
        if not override_name.endswith(".whl"):
            return None
        return {
            "gsplatVersion": "custom",
            "filename": override_name,
            "url": override_url,
            "sha256": (os.environ.get("SPLAT_GSPLAT_WHEEL_SHA256") or "").strip().lower(),
        }

    sys_nm = (system_name if system_name is not None else platform.system()).lower()
    if sys_nm != "linux":
        return None
    mach = (machine if machine is not None else platform.machine()).lower()
    py_tag = python_tag if python_tag is not None else f"cp{sys.version_info.major}{sys.version_info.minor}"

    if torch_version is None or cuda_version is None:
        try:
            import torch

            if torch_version is None:
                torch_version = getattr(torch, "__version__", "")
            if cuda_version is None:
                cuda_version = getattr(getattr(torch, "version", None), "cuda", "") or ""
        except ImportError:
            return None

    torch_mm = _parse_major_minor(torch_version)
    cuda_mm = _parse_major_minor(cuda_version)
    for entry in PREBUILT_GSPLAT_WHEELS:
        if (
            entry["pythonTag"] == py_tag
            and entry["torchMajorMinor"] == torch_mm
            and entry["cudaVersion"] == cuda_mm
            and entry["machine"].lower() == mach
        ):
            return dict(entry)
    return None


def _purge_modules(mod_names: Sequence[str]) -> None:
    for mod in mod_names:
        prefix = f"{mod}."
        for loaded_name in [k for k in list(sys.modules) if k == mod or k.startswith(prefix)]:
            sys.modules.pop(loaded_name, None)
    importlib.invalidate_caches()


def _try_install_prebuilt_gsplat(spec: dict[str, str]) -> bool:
    """Download, SHA-256 verify, and install a prebuilt AOT CUDA gsplat wheel; return False to fall back to JIT."""
    url = spec["url"]
    expected_sha = (spec.get("sha256") or "").strip().lower()
    filename = spec.get("filename") or Path(url.split("?", 1)[0]).name
    if not filename.endswith(".whl"):
        return False

    emit(
        {
            "kind": "loading",
            "phase": "loading",
            "detail": f"Installing prebuilt AOT CUDA gsplat wheel ({filename})",
        }
    )
    try:
        with tempfile.TemporaryDirectory(prefix="gsplat-wheel-") as tmp:
            whl_path = Path(tmp) / filename
            digest = hashlib.sha256()
            req = urllib.request.Request(url, headers={"User-Agent": "splat-compute-worker/1"})
            with urllib.request.urlopen(req, timeout=120) as resp, whl_path.open("wb") as fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    digest.update(chunk)
            actual_sha = digest.hexdigest().lower()
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(
                    f"Prebuilt gsplat wheel SHA-256 mismatch (got {actual_sha[:12]}, expected {expected_sha[:12]})"
                )
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", str(whl_path)])
        _purge_modules(["gsplat"])
        from gsplat.cuda._backend import _C

        if _C is None:
            raise ImportError("Prebuilt gsplat wheel loaded without compiled CUDA extension (_C is None)")
        return True
    except Exception as exc:
        emit(
            {
                "kind": "warning",
                "phase": "loading",
                "detail": redact_secrets(
                    f"Prebuilt gsplat wheel unavailable ({exc}); falling back to standard PyPI gsplat (JIT compile)"
                ),
            }
        )
        return False


def ensure_packages(pkgs: list[str]) -> None:
    # Distribution name -> importable module name for the packages we install on Colab.
    import_names = {"pycolmap-cuda12": "pycolmap", "pillow": "PIL", "pytorch-msssim": "pytorch_msssim"}
    missing: list[str] = []
    missing_mods: list[str] = []
    for pkg in pkgs:
        base = re.split(r"[=<>!~]", pkg, maxsplit=1)[0].strip()
        mod = import_names.get(base.lower(), base.replace("-", "_"))
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
            missing_mods.append(mod)
    if not missing:
        return

    used_prebuilt_gsplat = False
    gsplat_idx = next(
        (i for i, p in enumerate(missing) if re.split(r"[=<>!~]", p, maxsplit=1)[0].strip().lower() == "gsplat"),
        None,
    )
    if gsplat_idx is not None:
        wheel_spec = _resolve_prebuilt_gsplat_wheel()
        if wheel_spec is not None and _try_install_prebuilt_gsplat(wheel_spec):
            used_prebuilt_gsplat = True
            missing.pop(gsplat_idx)
            missing_mods.pop(gsplat_idx)

    if missing:
        emit({"kind": "loading", "phase": "loading", "detail": f"Installing {', '.join(missing)}"})
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
        # Purge any previously loaded/half-loaded modules for newly installed packages so
        # stale sys.modules entries never collide with newly installed on-disk submodules.
        _purge_modules(missing_mods)

    if used_prebuilt_gsplat:
        emit(
            {
                "kind": "loading",
                "phase": "loading",
                "detail": "Packages installed (prebuilt AOT CUDA gsplat wheel ready; zero JIT compile)",
            }
        )
    else:
        emit({"kind": "loading", "phase": "loading", "detail": "Packages installed; gsplat CUDA kernels compile on first use"})


def extract_features_compat(pycolmap: Any, db_path: Any, image_path: Any, *, camera_mode: Any, camera_model: str, device: Any = None) -> Any:
    """pycolmap 4.2.x removed the direct camera_model kwarg; pass it via ImageReaderOptions."""
    normalized_model = str(camera_model or "OPENCV").strip().upper().replace("-", "_")
    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device
    return pycolmap.extract_features(
        str(db_path),
        str(image_path),
        camera_mode=camera_mode,
        reader_options=pycolmap.ImageReaderOptions(camera_model=normalized_model),
        **kwargs,
    )


def _sh0_ply_header(count: int) -> bytes:
    return (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")


def write_sh0_ply(path: Path, means: Any, scales: Any, quats: Any, opacities: Any, sh0: Any, max_splats: int) -> None:
    import numpy as np

    m = means.detach().cpu().numpy().astype(np.float32)
    s = scales.detach().cpu().numpy().astype(np.float32)
    q = quats.detach().cpu().numpy().astype(np.float32)
    op = opacities.detach().cpu().numpy().astype(np.float32).reshape(-1)
    dc = sh0.detach().cpu().numpy().astype(np.float32).reshape(-1, 3)

    idx = np.arange(m.shape[0])
    if idx.shape[0] > max_splats:
        idx = np.argpartition(op, -max_splats)[-max_splats:]
    q_sel = q[idx]
    q_sel = q_sel / np.clip(np.linalg.norm(q_sel, axis=1, keepdims=True), 1e-8, None)

    packed = np.empty((idx.shape[0], 14), dtype="<f4")
    packed[:, 0:3] = m[idx]
    packed[:, 3:6] = dc[idx]
    packed[:, 6] = op[idx]
    packed[:, 7:10] = s[idx]
    packed[:, 10:14] = q_sel

    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        handle.write(_sh0_ply_header(idx.shape[0]))
        handle.write(packed.tobytes())
    tmp.replace(path)


def write_sparse_snapshot_ply(path: Path, pts: Any, max_points: int = 120_000) -> None:
    """Compact SH0 PLY of COLMAP sparse points. pts: (N, 6) float array x, y, z, r, g, b (0..255)."""
    import numpy as np

    if pts.shape[0] > max_points:
        pts = pts[:: max(1, pts.shape[0] // max_points)][:max_points]
    xyz = pts[:, :3].astype(np.float32)
    diag = float(np.linalg.norm(xyz.max(0) - xyz.min(0))) if pts.shape[0] else 1.0
    log_scale = math.log(max(1e-4, diag * 0.0028))
    dc = (pts[:, 3:6].astype(np.float32) / 255.0 - 0.5) / SH_C0
    packed = np.empty((xyz.shape[0], 14), dtype="<f4")
    packed[:, 0:3] = xyz
    packed[:, 3:6] = dc
    packed[:, 6] = 2.2  # opacity logit, sigmoid ~= 0.90
    packed[:, 7:10] = log_scale
    packed[:, 10:14] = (1.0, 0.0, 0.0, 0.0)  # identity quaternion (w, x, y, z)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        handle.write(_sh0_ply_header(xyz.shape[0]))
        handle.write(packed.tobytes())
    tmp.replace(path)


def run_reconstruct(submission: dict[str, Any]) -> None:
    ensure_packages(["pycolmap-cuda12", "numpy"])
    import sqlite3
    import numpy as np
    import pycolmap

    cfg = submission["reconstructionConfig"]
    solver = str(cfg.get("solver", "glomap")).lower()
    matcher = str(cfg.get("matcher", "exhaustive")).lower()
    images_dir = INPUT_DIR / "capture"
    db_path = OUT_DIR / "database.db"
    sparse_root = OUT_DIR / "sparse"
    sparse_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    device = pycolmap.Device.cuda if getattr(pycolmap, "has_cuda", False) and hasattr(pycolmap, "Device") else pycolmap.Device.auto
    emit({"kind": "progress", "phase": "reconstructing", "subphase": "extract", "detail": "Extracting SIFT features on GPU", "current": 0, "total": 3, "gpu": query_gpu()})
    extract_features_compat(
        pycolmap,
        db_path,
        images_dir,
        camera_mode=pycolmap.CameraMode.SINGLE if cfg.get("singleCamera", True) else pycolmap.CameraMode.AUTO,
        camera_model=str(cfg.get("cameraModel", "SIMPLE_RADIAL")),
        device=device,
    )
    emit({"kind": "progress", "phase": "reconstructing", "subphase": f"match:{matcher}", "detail": f"Running {matcher} GPU matching", "current": 1, "total": 3, "gpu": query_gpu()})
    if matcher == "sequential":
        pycolmap.match_sequential(str(db_path), device=device)
    else:
        # Two-stage exhaustive matching prevents CPU RANSAC from starving the GPU.
        match_opts = pycolmap.FeatureMatchingOptions()
        if hasattr(match_opts, "skip_geometric_verification"):
            match_opts.skip_geometric_verification = True
        pycolmap.match_exhaustive(str(db_path), matching_options=match_opts, device=device)
        con = sqlite3.connect(str(db_path))
        try:
            id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
            rows = con.execute("SELECT pair_id FROM matches WHERE rows >= 30").fetchall()
        finally:
            con.close()
        pairs_path = OUT_DIR / "candidate_pairs.txt"
        with pairs_path.open("w", encoding="utf-8") as handle:
            for (pair_id,) in rows:
                img2 = pair_id % 2147483647
                img1 = (pair_id - img2) // 2147483647
                if img1 in id_to_name and img2 in id_to_name:
                    handle.write(f"{id_to_name[img1]} {id_to_name[img2]}\n")
        ver_opts = pycolmap.TwoViewGeometryOptions()
        if hasattr(ver_opts, "ransac") and hasattr(ver_opts.ransac, "max_num_trials"):
            ver_opts.ransac.max_num_trials = 2000
        pycolmap.verify_matches(str(db_path), str(pairs_path), options=ver_opts)

    emit({"kind": "progress", "phase": "reconstructing", "subphase": f"map:{solver}", "detail": f"Running {solver.upper()} mapper", "current": 2, "total": 3, "gpu": query_gpu()})
    if solver == "glomap" and hasattr(pycolmap, "global_mapping"):
        maps = pycolmap.global_mapping(str(db_path), str(images_dir), str(sparse_root))
    else:
        maps = pycolmap.incremental_mapping(str(db_path), str(images_dir), str(sparse_root))
    if not maps:
        raise RuntimeError("No sparse model reconstructed")

    best_id, best = max(maps.items(), key=lambda kv: kv[1].num_reg_images())
    best_dir = OUT_DIR / "sparse_best"
    best_dir.mkdir(exist_ok=True)
    best.write_binary(str(best_dir))
    best.write_text(str(best_dir))

    if best.num_points3D() > 0:
        pts = np.array([[*p.xyz, *p.color] for p in best.points3D.values()], dtype=np.float32)
        snap_path = OUT_DIR / "sparse_preview.ply"
        write_sparse_snapshot_ply(snap_path, pts)
        emit({
            "kind": "artifact",
            "phase": "exporting",
            "detail": f"Sparse point preview ready ({pts.shape[0]} pts)",
            "remoteArtifact": {
                "kind": "sparse-snapshot",
                "label": "sparse_preview.ply",
                "remotePath": str(snap_path),
                "contentType": "application/octet-stream",
            },
        })

    bundle = OUT_DIR / "reconstruction-bundle.tar"
    with tarfile.open(bundle, "w") as tar:
        tar.add(best_dir, arcname=f"sparse/{best_id}")

    emit({
        "kind": "artifact",
        "phase": "exporting",
        "detail": "Sparse reconstruction bundle ready",
        "remoteArtifact": {
            "kind": "reconstruction-bundle",
            "label": "reconstruction-bundle.tar",
            "remotePath": str(bundle),
            "contentType": "application/x-tar",
        },
    })
    emit({
        "kind": "finished",
        "phase": "completed",
        "detail": f"{solver.upper()} registered {best.num_reg_images()} images ({best.num_points3D()} pts) in {round(time.monotonic() - t0, 1)}s",
    })


def _safe_extract_tar(tar_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    dest_root = dest.resolve()
    with tarfile.open(tar_path, "r:*") as tar:
        members = tar.getmembers()
        if len(members) > 50_000:
            raise ValueError("Reconstruction archive exceeds maximum member count")
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported tar entry type: {member.name!r}")
            target = (dest_root / member.name).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"Unsafe tar path escapes destination: {member.name!r}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest_root, filter="data")
        else:
            tar.extractall(dest_root, members=members)


def _safe_image_path(root: Path, rel_name: str) -> Path | None:
    candidate = (root / rel_name).resolve()
    resolved_root = root.resolve()
    if candidate == resolved_root or resolved_root not in candidate.parents:
        raise ValueError(f"COLMAP image path escapes capture root: {rel_name!r}")
    return candidate if candidate.is_file() else None


def run_train(submission: dict[str, Any]) -> None:
    ensure_packages(["pycolmap", "gsplat", "pytorch-msssim", "pillow"])
    import numpy as np
    import pycolmap
    import torch
    import torch.nn.functional as F
    if torch.cuda.is_available() and "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    from gsplat import MCMCStrategy, export_splats, rasterization
    from PIL import Image
    from pytorch_msssim import ssim

    cfg = submission["trainingConfig"]
    iters = int(cfg.get("iterations", 10_000))
    cap = int(cfg.get("maxSplats", 3_000_000))
    preview_interval = max(250, int(cfg.get("previewIntervalSteps", 1000)))
    preview_max_splats = int(cfg.get("previewMaxSplats", 100_000))
    render_interval = max(100, int(cfg.get("previewRenderIntervalSteps", 500)))
    max_res = int(cfg.get("maxResolution", 0) or 0)

    recon_dir = INPUT_DIR / "reconstruction"
    for tar_path in recon_dir.rglob("*.tar"):
        _safe_extract_tar(tar_path, recon_dir / "_extracted")
    cam_file = next(recon_dir.rglob("cameras.bin"), None) or next(recon_dir.rglob("cameras.txt"), None)
    if cam_file is None:
        raise FileNotFoundError("Missing COLMAP sparse model in reconstruction inputs")

    model = pycolmap.Reconstruction(str(cam_file.parent))
    images_dir = INPUT_DIR / "capture"
    for img in model.images.values():
        _safe_image_path(images_dir, img.name)

    # gsplat needs pinhole cameras: undistort radial/opencv models into a temporary dataset.
    def _is_pinhole(cam: Any) -> bool:
        m = str(cam.model).upper()
        return m.endswith("PINHOLE") and "RADIAL" not in m and "OPENCV" not in m and "FISHEYE" not in m

    if any(not _is_pinhole(c) for c in model.cameras.values()) and hasattr(pycolmap, "undistort_images"):
        und_dir = OUT_DIR / "undistorted"
        try:
            pycolmap.undistort_images(str(und_dir), str(cam_file.parent), str(images_dir))
            und_cam = next(und_dir.rglob("cameras.bin"), None) or next(und_dir.rglob("cameras.txt"), None)
            und_model = pycolmap.Reconstruction(str(und_cam.parent)) if und_cam else None
            und_images_dir = und_dir / "images"
            if und_model is not None and und_model.num_reg_images() > 0 and und_images_dir.is_dir():
                model = und_model
                images_dir = und_images_dir
                emit({"kind": "progress", "phase": "training", "subphase": "undistort", "detail": "Undistorted cameras to pinhole"})
            else:
                emit({"kind": "warning", "phase": "training", "detail": "Undistortion returned no images; training with original cameras"})
        except Exception as exc:
            emit({"kind": "warning", "phase": "training", "detail": redact_secrets(f"Undistortion failed ({exc}); training with original cameras")})

    def cam_intrinsics(cam: Any, w: int, h: int) -> tuple[float, float, float, float]:
        p = list(cam.params)
        name = str(cam.model).upper()
        if "SIMPLE" in name or "RADIAL" in name:
            return float(p[0]), float(p[0]), float(p[1]), float(p[2])
        if len(p) >= 4:
            return float(p[0]), float(p[1]), float(p[2]), float(p[3])
        return float(max(w, h)), float(max(w, h)), w / 2.0, h / 2.0

    frames = []
    for img in sorted(model.images.values(), key=lambda x: x.name):
        p = _safe_image_path(images_dir, img.name)
        if p is None:
            continue
        cam = model.cameras[img.camera_id]
        pil = Image.open(p).convert("RGB")
        w, h = pil.size
        fx, fy, cx, cy = cam_intrinsics(cam, w, h)
        if max_res > 0 and max(w, h) > max_res:
            scale = max_res / max(w, h)
            w, h = max(1, round(w * scale)), max(1, round(h * scale))
            pil = pil.resize((w, h), Image.BILINEAR)
            fx, fy, cx, cy = fx * scale, fy * scale, cx * scale, cy * scale
        arr = torch.from_numpy(np.array(pil, dtype=np.uint8)).cuda()
        K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda")
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        w2c = torch.eye(4, dtype=torch.float32, device="cuda")
        w2c[:3, :3] = torch.from_numpy(pose.rotation.matrix()).float()
        w2c[:3, 3] = torch.from_numpy(pose.translation).float()
        frames.append({"name": img.name, "img": arr, "K": K, "w2c": w2c, "w": w, "h": h})

    if not frames:
        raise RuntimeError("No training images matched the reconstruction model")
    if model.num_points3D() == 0:
        raise RuntimeError("Reconstruction model contains zero 3D sparse points")

    centers = torch.stack([-(f["w2c"][:3, :3].T @ f["w2c"][:3, 3]) for f in frames])
    norm_scale = 1.0 / max(1e-4, float((centers - centers.mean(0)).norm(dim=1).median()))
    for fr in frames:
        fr["w2c"] = fr["w2c"].clone()
        fr["w2c"][:3, 3] *= norm_scale
    scene_scale = float(((centers * norm_scale) - (centers * norm_scale).mean(0)).norm(dim=1).max()) * 1.1

    pts_xyz = np.array([p.xyz for p in model.points3D.values()], dtype=np.float32) * norm_scale
    pts_rgb = np.array([p.color for p in model.points3D.values()], dtype=np.float32) / 255.0
    n_pts = pts_xyz.shape[0]
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(pts_xyz).cuda()),
        "scales": torch.nn.Parameter(torch.full((n_pts, 3), math.log(max(1e-3, scene_scale * 0.005)), device="cuda")),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").repeat(n_pts, 1)),
        "opacities": torch.nn.Parameter(torch.zeros((n_pts,), device="cuda")),
        "sh0": torch.nn.Parameter(torch.from_numpy((pts_rgb - 0.5) / SH_C0).unsqueeze(1).cuda()),
        "shN": torch.nn.Parameter(torch.zeros((n_pts, 15, 3), device="cuda")),
    })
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
    t0 = time.monotonic()

    for step in range(iters):
        fr = frames[step % len(frames)]
        gt = fr["img"].float()[None] / 255.0
        sh_deg = min(3, step // 1000)
        renders, _, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=torch.cat([params["sh0"], params["shN"]], dim=1),
            viewmats=fr["w2c"][None],
            Ks=fr["K"][None],
            width=fr["w"],
            height=fr["h"],
            sh_degree=sh_deg,
            packed=False,
        )
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = 0.8 * F.l1_loss(renders, gt) + 0.2 * (1.0 - ssim(renders.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), data_range=1.0))
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info, lr=optimizers["means"].param_groups[0]["lr"])

        if step % 250 == 0 or step == iters - 1:
            elapsed = max(0.01, time.monotonic() - t0)
            mse = float(((renders[0].clamp(0, 1) - gt[0]) ** 2).mean())
            psnr = round(-10.0 * math.log10(max(mse, 1e-8)), 2)
            emit({
                "kind": "progress",
                "phase": "training",
                "subphase": "gsplat",
                "detail": f"Step {step + 1} / {iters} · loss {float(loss):.4f} · PSNR {psnr} dB",
                "current": step + 1,
                "total": iters,
                "training": {
                    "backendName": "gsplat-cuda",
                    "currentStep": step + 1,
                    "totalSteps": iters,
                    "activeSplatCount": int(params["means"].shape[0]),
                    "maxSplatCount": cap,
                    "stepsPerSecond": round((step + 1) / elapsed, 2),
                    "elapsedSeconds": round(elapsed, 1),
                    "loss": round(float(loss), 4),
                    "psnr": psnr,
                },
                "gpu": query_gpu(),
            })

        # Truthful `previewRenders`: emit a JPEG from the rendered frame on the preview
        # render cadence, and always at least once (final step).
        if ((step + 1) % render_interval == 0 and (step + 1) < iters) or step == iters - 1:
            img_out = renders[0].clamp(0, 1)
            mse_r = float(((img_out - gt[0]) ** 2).mean())
            psnr_r = round(-10.0 * math.log10(max(mse_r, 1e-8)), 2)
            render_path = OUT_DIR / f"render_step_{step + 1:06d}.jpg"
            pil_out = Image.fromarray((img_out * 255.0).to(torch.uint8).cpu().numpy())
            pil_out.thumbnail((960, 960))
            pil_out.save(render_path, quality=85)
            emit({
                "kind": "artifact",
                "phase": "training",
                "detail": f"Preview render at step {step + 1} (PSNR {psnr_r} dB)",
                "remoteArtifact": {
                    "kind": "preview-render",
                    "label": render_path.name,
                    "remotePath": str(render_path),
                    "contentType": "image/jpeg",
                    "step": step + 1,
                    "cameraName": fr["name"],
                    "psnr": psnr_r,
                },
            })

        if (step + 1) % preview_interval == 0 and (step + 1) < iters:
            prev_path = OUT_DIR / f"preview_step_{step + 1:06d}.ply"
            write_sh0_ply(
                prev_path,
                params["means"] / norm_scale,
                params["scales"] - math.log(norm_scale),
                params["quats"],
                params["opacities"],
                params["sh0"],
                max_splats=preview_max_splats,
            )
            emit({
                "kind": "artifact",
                "phase": "training",
                "detail": f"Preview splat ready at step {step + 1}",
                "remoteArtifact": {
                    "kind": "preview-splat",
                    "label": prev_path.name,
                    "remotePath": str(prev_path),
                    "step": step + 1,
                },
            })

    final_ply = OUT_DIR / f"colab_gsplat_{iters}.ply"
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
    emit({
        "kind": "artifact",
        "phase": "exporting",
        "detail": "Final trained PLY ready",
        "remoteArtifact": {
            "kind": "splat-ply",
            "label": final_ply.name,
            "remotePath": str(final_ply),
            "step": iters,
        },
    })
    emit({"kind": "finished", "phase": "completed", "detail": f"Trained {iters} steps on Colab GPU"})


def _quat_xyzw_to_mat3(q: list[float]) -> list[list[float]]:
    n = math.sqrt(sum(c * c for c in q))
    x, y, z, w = (c / max(n, 1e-12) for c in q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


def _mat3_to_quat_xyzw(r: list[list[float]]) -> tuple[float, float, float, float]:
    m00, m01, m02 = r[0][0], r[0][1], r[0][2]
    m10, m11, m12 = r[1][0], r[1][1], r[1][2]
    m20, m21, m22 = r[2][0], r[2][1], r[2][2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        q = (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        q = ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        q = ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    n = max(1e-12, math.sqrt(sum(c * c for c in q)))
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _slerp_xyzw(q0: tuple[float, float, float, float], q1: tuple[float, float, float, float], t: float) -> tuple[float, float, float, float]:
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = (-q1[0], -q1[1], -q1[2], -q1[3])
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        res = tuple(a + t * (b - a) for a, b in zip(q0, q1))
    else:
        th0 = math.acos(dot)
        sin0 = math.sin(th0)
        s0 = math.sin(th0 * (1.0 - t)) / sin0
        s1 = math.sin(th0 * t) / sin0
        res = tuple(s0 * a + s1 * b for a, b in zip(q0, q1))
    n = max(1e-12, math.sqrt(sum(c * c for c in res)))
    return (res[0] / n, res[1] / n, res[2] / n, res[3] / n)


def _cam_center(w2c: list[list[float]]) -> tuple[float, float, float]:
    r = [w2c[i][:3] for i in range(3)]
    t = [w2c[0][3], w2c[1][3], w2c[2][3]]
    return (
        -(r[0][0] * t[0] + r[1][0] * t[1] + r[2][0] * t[2]),
        -(r[0][1] * t[0] + r[1][1] * t[1] + r[2][1] * t[2]),
        -(r[0][2] * t[0] + r[1][2] * t[1] + r[2][2] * t[2]),
    )


def _w2c_from_rc(r: list[list[float]], c: tuple[float, float, float]) -> list[list[float]]:
    t = [-(r[i][0] * c[0] + r[i][1] * c[1] + r[i][2] * c[2]) for i in range(3)]
    return [
        [r[0][0], r[0][1], r[0][2], t[0]],
        [r[1][0], r[1][1], r[1][2], t[1]],
        [r[2][0], r[2][1], r[2][2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _parse_ply_header(
    ply_path: Path,
    *,
    max_header_bytes: int = MAX_PLY_HEADER_BYTES,
    max_vertices: int = MAX_PLY_VERTICES,
) -> dict[str, Any]:
    """Strict binary little-endian float32 3DGS PLY header validator matching refine.parse_ply_header."""
    with ply_path.open("rb") as fh:
        head = fh.read(max_header_bytes + 1)

    end_lf = b"end_header\n"
    end_crlf = b"end_header\r\n"
    idx_lf = head.find(end_lf)
    idx_crlf = head.find(end_crlf)
    if idx_lf != -1 and (idx_crlf == -1 or idx_lf < idx_crlf):
        header_bytes = idx_lf + len(end_lf)
    elif idx_crlf != -1:
        header_bytes = idx_crlf + len(end_crlf)
    else:
        raise ValueError(f"PLY header missing 'end_header' within {max_header_bytes} bytes")
    if header_bytes > max_header_bytes:
        raise ValueError(f"PLY header exceeds maximum size of {max_header_bytes} bytes")
    try:
        header_text = head[:header_bytes].decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("PLY header must be valid ASCII") from exc

    lines = [ln.strip() for ln in header_text.splitlines() if ln.strip()]
    if not lines or lines[0] != "ply":
        raise ValueError("Invalid PLY header: missing 'ply' magic line")

    fmt_seen = False
    elem_seen = False
    v_count = 0
    props: list[tuple[str, str]] = []
    seen_props: set[str] = set()

    for line in lines[1:]:
        if line == "end_header":
            break
        if line.startswith("comment ") or line == "comment" or line.startswith("obj_info "):
            continue
        toks = line.split()
        if not toks:
            continue
        kw = toks[0]
        if kw == "format":
            if fmt_seen:
                raise ValueError("Duplicate format line in PLY header")
            if len(toks) != 3 or toks[1] != "binary_little_endian" or toks[2] != "1.0":
                raise ValueError(f"Unsupported PLY format {line!r}; expected 'format binary_little_endian 1.0'")
            fmt_seen = True
        elif kw == "element":
            if len(toks) != 3:
                raise ValueError(f"Malformed PLY element line: {line!r}")
            ename = toks[1]
            if ename != "vertex":
                raise ValueError(f"Unsupported PLY element {ename!r}; only a single 'element vertex' is supported")
            if elem_seen:
                raise ValueError("Multiple PLY elements are not supported; expected single 'element vertex'")
            try:
                v_count = int(toks[2])
            except ValueError as exc:
                raise ValueError(f"Invalid PLY element count in {line!r}") from exc
            if v_count < 0:
                raise ValueError(f"Negative PLY element count in {line!r}")
            elem_seen = True
        elif kw == "property":
            if not elem_seen:
                raise ValueError(f"PLY property declared before element: {line!r}")
            if len(toks) >= 2 and toks[1] == "list":
                raise ValueError(f"List properties are not supported in binary 3DGS PLY ({line!r})")
            if len(toks) != 3:
                raise ValueError(f"Malformed PLY property line: {line!r}")
            ptype, pname = toks[1], toks[2]
            if pname in seen_props:
                raise ValueError(f"Duplicate PLY property name {pname!r} in element 'vertex'")
            if ptype not in ("float", "float32"):
                raise ValueError(f"Unsupported PLY vertex property type {ptype!r} for {pname!r}; only float/float32 is supported")
            seen_props.add(pname)
            props.append((pname, "<f4"))
        else:
            raise ValueError(f"Unsupported PLY header directive: {line!r}")

    if not fmt_seen:
        raise ValueError("PLY header missing format declaration")
    if not elem_seen:
        raise ValueError("PLY header must contain exactly one 'element vertex'")
    if v_count <= 0:
        raise ValueError("PLY vertex count must be > 0")
    if v_count > max_vertices:
        raise ValueError(f"PLY vertex count {v_count} exceeds limit {max_vertices}")

    missing = sorted(_REQUIRED_3DGS_PROPS - seen_props)
    if missing:
        raise ValueError(f"PLY missing required 3DGS vertex properties: {', '.join(missing)}")

    rest_indices: list[int] = []
    for pname, _ in props:
        if pname.startswith("f_rest_"):
            m = _F_REST_NAME_RE.match(pname)
            if m is None:
                raise ValueError(f"Malformed SH rest property name {pname!r}; expected canonical f_rest_<index>")
            rest_indices.append(int(m.group(1)))
    rest_count = len(rest_indices)
    if rest_count not in _SH_REST_COUNT_TO_DEGREE:
        raise ValueError(f"Unsupported f_rest_* count {rest_count}; expected one of {sorted(_SH_REST_COUNT_TO_DEGREE)}")
    if rest_count > 0 and set(rest_indices) != set(range(rest_count)):
        raise ValueError(f"Non-contiguous f_rest_* indices; expected exact range 0..{rest_count - 1}")

    return {
        "header_bytes": header_bytes,
        "vertex_count": v_count,
        "vertex_stride": len(props) * 4,
        "props": props,
        "sh_degree": _SH_REST_COUNT_TO_DEGREE[rest_count],
    }


def _check_float32_buffer_finite(buf: bytes) -> bool:
    try:
        import numpy as np

        return bool(np.isfinite(np.frombuffer(buf, dtype="<f4")).all())
    except ImportError:
        floats = array.array("f")
        floats.frombytes(buf)
        if sys.byteorder != "little":
            floats.byteswap()
        return all(map(math.isfinite, floats))


def _validate_splat_ply_file(
    ply_path: Path,
    *,
    max_header_bytes: int = MAX_PLY_HEADER_BYTES,
    max_vertices: int = MAX_PLY_VERTICES,
    chunk_vertices: int = PLY_VALIDATE_CHUNK_VERTICES,
) -> dict[str, Any]:
    """Validate strict float32 3DGS PLY header, exact byte size, and 100% of vertex records."""
    info = _parse_ply_header(
        ply_path, max_header_bytes=max_header_bytes, max_vertices=max_vertices
    )
    actual_size = ply_path.stat().st_size
    expected_size = info["header_bytes"] + info["vertex_count"] * info["vertex_stride"]
    if actual_size != expected_size:
        raise ValueError(
            f"PLY byte size mismatch: expected {expected_size} bytes from header, got {actual_size}"
        )

    remaining = int(info["vertex_count"])
    stride = int(info["vertex_stride"])
    batch_rows = max(1, int(chunk_vertices))
    with ply_path.open("rb") as fh:
        fh.seek(info["header_bytes"])
        while remaining > 0:
            take = min(batch_rows, remaining)
            expected_chunk = take * stride
            buf = fh.read(expected_chunk)
            if len(buf) != expected_chunk:
                raise ValueError("Unexpected EOF while reading PLY vertex records")
            if not _check_float32_buffer_finite(buf):
                raise ValueError("PLY contains non-finite (NaN/Inf) splat attribute")
            remaining -= take
    return info


def _load_ply_to_cpu_params(ply_path: Path) -> tuple[dict[str, Any], int]:
    import numpy as np
    import torch

    info = _validate_splat_ply_file(ply_path)
    header_bytes = int(info["header_bytes"])
    v_count = int(info["vertex_count"])
    props = info["props"]
    sh_deg = int(info["sh_degree"])

    with ply_path.open("rb") as fh:
        fh.seek(header_bytes)
        raw = np.fromfile(fh, dtype=np.dtype(props), count=v_count)
    means = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float32)
    scales = np.stack([raw["scale_0"], raw["scale_1"], raw["scale_2"]], axis=1).astype(np.float32)
    quats = np.stack([raw["rot_0"], raw["rot_1"], raw["rot_2"], raw["rot_3"]], axis=1).astype(np.float32)
    opacs = raw["opacity"].astype(np.float32).reshape(v_count)
    sh0 = np.stack([raw["f_dc_0"], raw["f_dc_1"], raw["f_dc_2"]], axis=1).astype(np.float32).reshape(v_count, 1, 3)
    k_rest = (sh_deg + 1) ** 2 - 1
    if k_rest > 0:
        rest_names = [f"f_rest_{i}" for i in range(3 * k_rest)]
        rest_flat = np.stack([raw[c] for c in rest_names], axis=1).astype(np.float32)
        sh_n = rest_flat.reshape(v_count, 3, k_rest).transpose(0, 2, 1).copy()
    else:
        sh_n = np.zeros((v_count, 0, 3), dtype=np.float32)
    return (
        {
            "means": torch.tensor(means, dtype=torch.float32),
            "scales": torch.tensor(scales, dtype=torch.float32),
            "quats": torch.tensor(quats, dtype=torch.float32),
            "opacities": torch.tensor(opacs, dtype=torch.float32),
            "sh0": torch.tensor(sh0, dtype=torch.float32),
            "shN": torch.tensor(sh_n, dtype=torch.float32),
        },
        sh_deg,
    )


def _save_cpu_params_to_ply(out_path: Path, params: dict[str, Any], sh_deg: int) -> int:
    import numpy as np

    means = params["means"].detach().cpu().numpy().astype(np.float32)
    scales = params["scales"].detach().cpu().numpy().astype(np.float32)
    quats = params["quats"].detach().cpu().numpy().astype(np.float32)
    quats = quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), 1e-8, None)
    opacs = params["opacities"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    sh0 = params["sh0"].detach().cpu().numpy().astype(np.float32).reshape(-1, 3)
    sh_n = params["shN"].detach().cpu().numpy().astype(np.float32)
    n = means.shape[0]
    k_rest = (sh_deg + 1) ** 2 - 1
    rest_count = 3 * k_rest if (k_rest > 0 and sh_n.shape[1] >= k_rest) else 0
    hdr = ["ply", "format binary_little_endian 1.0", f"element vertex {n}", "property float x", "property float y", "property float z", "property float f_dc_0", "property float f_dc_1", "property float f_dc_2"]
    hdr.extend(f"property float f_rest_{i}" for i in range(rest_count))
    hdr.extend(["property float opacity", "property float scale_0", "property float scale_1", "property float scale_2", "property float rot_0", "property float rot_1", "property float rot_2", "property float rot_3", "end_header"])
    packed = np.empty((n, 14 + rest_count), dtype="<f4")
    packed[:, 0:3] = means
    packed[:, 3:6] = sh0
    col = 6
    if rest_count > 0:
        packed[:, col : col + rest_count] = sh_n[:, :k_rest, :].transpose(0, 2, 1).reshape(n, rest_count)
        col += rest_count
    packed[:, col] = opacs
    packed[:, col + 1 : col + 4] = scales
    packed[:, col + 4 : col + 8] = quats
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        fh.write(("\n".join(hdr) + "\n").encode("ascii"))
        fh.write(packed.tobytes())
    tmp.replace(out_path)
    return int(n)


def _clear_vram() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _reset_vram_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _vram_stats() -> dict[str, int]:
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "allocatedBytes": int(torch.cuda.memory_allocated()),
                "peakAllocatedBytes": int(torch.cuda.max_memory_allocated()),
                "reservedBytes": int(torch.cuda.memory_reserved()),
            }
    except Exception:
        pass
    return {"allocatedBytes": 0, "peakAllocatedBytes": 0, "reservedBytes": 0}


def _emit_vram_checkpoint(phase_label: str) -> dict[str, int]:
    peak_bytes = _vram_stats()["peakAllocatedBytes"]
    _clear_vram()
    post_bytes = _vram_stats()["allocatedBytes"]
    emit(
        {
            "kind": "log",
            "phase": "refining",
            "subphase": f"refine:vram:{phase_label}",
            "detail": (
                f"VRAM after {phase_label}: peak={peak_bytes / (1024 ** 2):.1f} MiB, "
                f"post={post_bytes / (1024 ** 2):.1f} MiB"
            ),
        }
    )
    return {"peakAllocatedBytes": peak_bytes, "postPhaseAllocatedBytes": post_bytes}


def _is_oom_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _run_with_oom_backoff(
    fn: Callable[[int], Any],
    *,
    initial_resolution: int,
    min_resolution: int = 512,
    on_backoff: Callable[[int, int], None] | None = None,
    fallback_fn: Callable[[int], Any] | None = None,
    on_fallback: Callable[[int], None] | None = None,
    clear_cache: Callable[[], None] = _clear_vram,
) -> tuple[Any, int]:
    """Halve working resolution on OOM, exiting `try/except` BEFORE cleanup & retry."""
    res = max(min_resolution, int(initial_resolution))
    while True:
        oom_hit = False
        oom_msg = ""
        try:
            return fn(res), res
        except Exception as exc:
            if not _is_oom_error(exc):
                raise
            oom_hit = True
            oom_msg = str(exc)
            exc.__traceback__ = None
            del exc

        # Exception block has exited: active frame references are gone; now reclaim VRAM/objects.
        if oom_hit:
            clear_cache()
            next_res = max(min_resolution, res // 2)
            if next_res < res:
                if on_backoff is not None:
                    on_backoff(res, next_res)
                res = next_res
                continue

            if fallback_fn is None:
                raise RuntimeError(
                    f"CUDA out of memory even at minimum resolution {res}px; "
                    f"aborting cleanly without truncating parent splats ({oom_msg})"
                )

            if on_fallback is not None:
                on_fallback(res)

            fb_oom_hit = False
            fb_oom_msg = ""
            try:
                return fallback_fn(res), res
            except Exception as fb_exc:
                if not _is_oom_error(fb_exc):
                    raise
                fb_oom_hit = True
                fb_oom_msg = str(fb_exc)
                fb_exc.__traceback__ = None
                del fb_exc

            if fb_oom_hit:
                clear_cache()
                raise RuntimeError(
                    f"CUDA out of memory even at minimum resolution {res}px and "
                    "smaller-active-region/chunked-camera fallback; "
                    f"aborting cleanly without truncating parent splats ({fb_oom_msg})"
                )


def _should_use_real_view(
    global_step_index: int, anchor_weight: float, *, has_enhanced_views: bool = True
) -> bool:
    if not has_enhanced_views:
        return True
    w = min(1.0, max(0.0, float(anchor_weight)))
    if w <= 0.0:
        return False
    if w >= 1.0:
        return True
    k = max(0, int(global_step_index))
    return math.floor((k + 1) * w + 1e-12) > math.floor(k * w + 1e-12)


def _select_distill_view_step(
    global_step_index: int,
    real_step_idx: int,
    enhanced_step_idx: int,
    *,
    num_real_views: int,
    num_enhanced_views: int,
    anchor_weight: float,
) -> tuple[bool, int, int, int]:
    """Select view with independent real/enhanced counters so all target pins receive uniform coverage."""
    use_real = _should_use_real_view(
        global_step_index, anchor_weight, has_enhanced_views=(num_enhanced_views > 0)
    )
    if use_real:
        return True, real_step_idx % max(1, int(num_real_views)), real_step_idx + 1, enhanced_step_idx
    return False, enhanced_step_idx % max(1, int(num_enhanced_views)), real_step_idx, enhanced_step_idx + 1


def _reconcile_matched_holdout_eval(
    *,
    baseline_psnr: float | None,
    baseline_config: tuple[int, bool],
    eval_post: Callable[[int, bool], tuple[float | None, tuple[int, bool]]],
    eval_baseline_at: Callable[[int, bool], tuple[float | None, tuple[int, bool]]],
    on_reeval_baseline: Callable[[tuple[int, bool], tuple[int, bool]], None] | None = None,
) -> tuple[float | None, float | None, tuple[int, bool]]:
    """Run post-refine holdout eval and re-evaluate baseline at identical config if backoff changed it."""
    refined_psnr, post_cfg = eval_post(baseline_config[0], baseline_config[1])
    if refined_psnr is None or baseline_psnr is None:
        return baseline_psnr, refined_psnr, post_cfg
    matched_base_cfg = baseline_config
    for _ in range(3):
        if post_cfg == matched_base_cfg:
            return baseline_psnr, refined_psnr, post_cfg
        if on_reeval_baseline is not None:
            on_reeval_baseline(matched_base_cfg, post_cfg)
        baseline_psnr, matched_base_cfg = eval_baseline_at(post_cfg[0], post_cfg[1])
        if baseline_psnr is None:
            return None, refined_psnr, post_cfg
        if matched_base_cfg == post_cfg:
            return baseline_psnr, refined_psnr, post_cfg
        refined_psnr, post_cfg = eval_post(matched_base_cfg[0], matched_base_cfg[1])
        if refined_psnr is None:
            return baseline_psnr, None, post_cfg
    if matched_base_cfg != post_cfg:
        return None, None, post_cfg
    return baseline_psnr, refined_psnr, post_cfg


def _is_pinhole_camera(cam: Any) -> bool:
    model_name = str(cam.model).split(".")[-1].upper()
    return model_name in ("PINHOLE", "SIMPLE_PINHOLE")


def _undistort_colmap_to_pinhole(
    pycolmap: Any, sparse_dir: Path, images_dir: Path, und_dir: Path
) -> tuple[Any, Path]:
    """Undistort distorted COLMAP camera models to PINHOLE for refine, failing clearly on error."""
    model = pycolmap.Reconstruction(str(sparse_dir))
    for img in model.images.values():
        _safe_image_path(images_dir, img.name)

    distorted = sorted({str(c.model) for c in model.cameras.values() if not _is_pinhole_camera(c)})
    if not distorted:
        return model, images_dir

    if not hasattr(pycolmap, "undistort_images"):
        raise RuntimeError(
            f"Refine requires PINHOLE cameras, but reconstruction uses distorted model(s) {distorted} "
            "and pycolmap.undistort_images is unavailable"
        )

    und_dir.mkdir(parents=True, exist_ok=True)
    try:
        pycolmap.undistort_images(str(und_dir), str(sparse_dir), str(images_dir))
    except Exception as exc:
        raise RuntimeError(
            f"Camera undistortion failed for distorted model(s) {distorted}: {redact_secrets(str(exc))}"
        ) from exc

    und_cam = next(und_dir.rglob("cameras.bin"), None) or next(und_dir.rglob("cameras.txt"), None)
    und_images_dir = und_dir / "images"
    if und_cam is None or not und_images_dir.is_dir():
        raise RuntimeError(
            f"Camera undistortion for {distorted} did not produce a PINHOLE reconstruction and undistorted images"
        )
    und_model = pycolmap.Reconstruction(str(und_cam.parent))
    if und_model.num_reg_images() <= 0:
        raise RuntimeError(f"Camera undistortion for {distorted} produced 0 registered images")
    remaining = sorted({str(c.model) for c in und_model.cameras.values() if not _is_pinhole_camera(c)})
    if remaining:
        raise RuntimeError(f"Camera undistortion left non-pinhole camera model(s): {remaining}")
    emit(
        {
            "kind": "progress",
            "phase": "refining",
            "subphase": "refine:undistort",
            "detail": f"Undistorted cameras ({', '.join(distorted)}) to PINHOLE for refine",
        }
    )
    return und_model, und_images_dir


def _cam_intr_pinhole(cam: Any, w: int, h: int) -> tuple[float, float, float, float]:
    p = list(cam.params)
    nm = str(cam.model).split(".")[-1].upper()
    if nm not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(
            f"Distorted camera model {cam.model!r} must be undistorted to PINHOLE before rasterization"
        )
    if nm == "SIMPLE_PINHOLE":
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    if len(p) >= 4:
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    return float(max(w, h)), float(max(w, h)), w / 2.0, h / 2.0


def _scaled_dims(w: int, h: int, mres: int) -> tuple[int, int, float]:
    if max(w, h) <= mres:
        return w, h, 1.0
    sc = mres / float(max(w, h))
    return max(16, int(round(w * sc))), max(16, int(round(h * sc))), sc


def _load_gt_cuda(path: Path, rw: int, rh: int) -> Any:
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (rw, rh):
            rgb = rgb.resize((rw, rh), Image.BILINEAR)
        return torch.from_numpy(np.array(rgb, dtype=np.uint8)).to(device="cuda", dtype=torch.float32)[None] / 255.0


def _gsplat_colors(p: dict[str, Any]) -> Any:
    import torch

    return torch.cat([p["sh0"], p["shN"]], dim=1) if p["shN"].shape[1] > 0 else p["sh0"]


def _select_active_region_indices(
    cpu_params: dict[str, Any],
    enhanced_items: Sequence[dict[str, Any]],
    surface_constraints: Sequence[dict[str, Any]],
    *,
    max_fraction: float = 0.5,
) -> Any:
    import torch

    means = cpu_params["means"]
    n = int(means.shape[0])
    target_k = max(1, min(n, int(round(n * max_fraction))))
    if target_k >= n:
        return torch.arange(n, dtype=torch.long)

    focus_points: list[list[float]] = []
    for c in surface_constraints:
        focus_points.append([float(v) for v in c["center"]])
    for item in enhanced_items:
        cx, cy, cz = _cam_center(item["worldToCamera"])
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


_DIFIX_PIPELINE_CLASS_CACHE: dict[tuple[Any, Any], type[Any]] = {}


def _get_difix_pipeline_class() -> type[Any]:
    """Return concrete `DifixPipeline` class (installed `pipeline_difix` or built-in adapter)."""
    for mod_name in ("pipeline_difix", "difix.pipeline_difix"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        cls = getattr(mod, "DifixPipeline", None)
        if isinstance(cls, type) and callable(getattr(cls, "from_pretrained", None)):
            return cls

    import diffusers
    import peft
    import torch
    import transformers

    base_cls = getattr(diffusers, "DiffusionPipeline", None)
    if not (isinstance(base_cls, type) and callable(getattr(base_cls, "from_pretrained", None))):
        raise ImportError("diffusers.DiffusionPipeline with from_pretrained is required for DifixPipeline")

    ddpm_cls = getattr(diffusers, "DDPMScheduler", None)
    if ddpm_cls is None:
        try:
            ddpm_cls = getattr(importlib.import_module("diffusers.schedulers"), "DDPMScheduler", None)
        except ImportError:
            ddpm_cls = None
    if not isinstance(ddpm_cls, type):
        raise ImportError("diffusers.DDPMScheduler is required for nvidia/difix_ref")

    vae_ip_cls = getattr(diffusers, "VaeImageProcessor", None)
    if vae_ip_cls is None:
        try:
            vae_ip_cls = getattr(importlib.import_module("diffusers.image_processor"), "VaeImageProcessor", None)
        except ImportError:
            vae_ip_cls = None
    if not isinstance(vae_ip_cls, type):
        raise ImportError("diffusers.image_processor.VaeImageProcessor is required for DifixPipeline")

    if not (
        isinstance(getattr(transformers, "CLIPTextModel", None), type)
        and isinstance(getattr(transformers, "CLIPTokenizer", None), type)
    ):
        raise ImportError("transformers.CLIPTextModel and CLIPTokenizer are required for DifixPipeline")
    if not hasattr(peft, "LoraConfig"):
        raise ImportError("peft.LoraConfig is required by nvidia/difix_ref custom VAE")
    import einops
    if not hasattr(einops, "rearrange"):
        raise ImportError("einops.rearrange is required by nvidia/difix_ref custom UNet")

    # Bridge diffusers 0.29..0.43+ layout/mixin renames for nvidia/difix_ref custom UNet & VAE (authored on 0.25.1).
    try:
        importlib.import_module("diffusers.models.unet_2d_blocks")
    except ImportError as exc:
        try:
            sys.modules["diffusers.models.unet_2d_blocks"] = importlib.import_module(
                "diffusers.models.unets.unet_2d_blocks"
            )
        except ImportError:
            raise ImportError(
                "diffusers.models.unet_2d_blocks (or diffusers.models.unets.unet_2d_blocks) is required by nvidia/difix_ref custom UNet"
            ) from exc

    try:
        importlib.import_module("diffusers.models.unet_2d_condition")
    except ImportError:
        try:
            sys.modules["diffusers.models.unet_2d_condition"] = importlib.import_module(
                "diffusers.models.unets.unet_2d_condition"
            )
        except ImportError:
            pass

    try:
        loaders_mod = importlib.import_module("diffusers.loaders")
        if not hasattr(loaders_mod, "FromOriginalVAEMixin"):
            mixin_bases = tuple(
                c
                for c in (
                    getattr(loaders_mod, "FromOriginalModelMixin", None),
                    getattr(loaders_mod, "PeftAdapterMixin", None),
                )
                if isinstance(c, type)
            ) or (object,)
            setattr(loaders_mod, "FromOriginalVAEMixin", type("FromOriginalVAEMixin", mixin_bases, {}))
    except ImportError:
        pass

    try:
        emb_mod = importlib.import_module("diffusers.models.embeddings")
        if not hasattr(emb_mod, "PositionNet"):
            fallback_pos = getattr(emb_mod, "GLIGENTextBoundingboxProjection", None) or type("PositionNet", (), {})
            setattr(emb_mod, "PositionNet", fallback_pos)
    except ImportError:
        pass

    pipeline_output_cls: Any = None
    try:
        pipeline_output_cls = getattr(
            importlib.import_module("diffusers.pipelines.stable_diffusion.pipeline_output"),
            "StableDiffusionPipelineOutput",
            None,
        )
    except ImportError:
        pipeline_output_cls = None

    cache_key = (base_cls, vae_ip_cls)
    cached = _DIFIX_PIPELINE_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    class DifixPipeline(base_cls):  # type: ignore[misc,valid-type]
        """Self-contained NVIDIA Difix3D+ (`nvidia/difix_ref`) single-step reference-conditioned pipeline."""

        model_cpu_offload_seq = "text_encoder->unet->vae"
        _optional_components = ["safety_checker", "feature_extractor", "image_encoder"]
        _exclude_from_cpu_offload = ["safety_checker"]

        def __init__(
            self,
            vae: Any,
            text_encoder: Any,
            tokenizer: Any,
            unet: Any,
            scheduler: Any,
            safety_checker: Any = None,
            feature_extractor: Any = None,
            image_encoder: Any = None,
            requires_safety_checker: bool = False,
        ) -> None:
            super().__init__()
            if hasattr(self, "register_modules"):
                self.register_modules(
                    vae=vae,
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    unet=unet,
                    scheduler=scheduler,
                    safety_checker=safety_checker,
                    feature_extractor=feature_extractor,
                    image_encoder=image_encoder,
                )
            else:
                self.vae = vae
                self.text_encoder = text_encoder
                self.tokenizer = tokenizer
                self.unet = unet
                self.scheduler = scheduler
                self.safety_checker = safety_checker
                self.feature_extractor = feature_extractor
                self.image_encoder = image_encoder

            block_out = getattr(getattr(self.vae, "config", None), "block_out_channels", (128, 256, 512, 512))
            self.vae_scale_factor = 2 ** (len(block_out) - 1)
            self.image_processor = vae_ip_cls(vae_scale_factor=self.vae_scale_factor)
            if hasattr(self, "register_to_config"):
                self.register_to_config(requires_safety_checker=requires_safety_checker)

        def enable_vae_slicing(self) -> None:
            if hasattr(self.vae, "enable_slicing"):
                self.vae.enable_slicing()

        def enable_vae_tiling(self) -> None:
            if hasattr(self.vae, "enable_tiling"):
                self.vae.enable_tiling()

        def __call__(
            self,
            prompt: str | Sequence[str] = "remove degradation",
            image: Any = None,
            ref_image: Any = None,
            num_inference_steps: int = 1,
            timesteps: Sequence[int] | None = None,
            guidance_scale: float = 0.0,
            generator: Any = None,
            output_type: str = "pil",
            return_dict: bool = True,
            **kwargs: Any,
        ) -> Any:
            if image is None:
                raise ValueError("DifixPipeline requires `image` input")
            prompts = [prompt] if isinstance(prompt, str) else list(prompt)

            device = getattr(self, "_execution_device", None) or getattr(self.unet, "device", None)
            if device is None and hasattr(self.unet, "parameters"):
                try:
                    device = next(self.unet.parameters()).device
                except StopIteration:
                    device = "cpu"
            if device is None:
                device = "cpu"

            unet_dtype = getattr(self.unet, "dtype", getattr(torch, "float32", None))
            vae_dtype = getattr(self.vae, "dtype", unet_dtype)

            with torch.inference_mode():
                max_len = int(getattr(self.tokenizer, "model_max_length", 77))
                text_inputs = self.tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=max_len,
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = text_inputs.input_ids
                if hasattr(input_ids, "to"):
                    input_ids = input_ids.to(device)
                prompt_embeds = self.text_encoder(input_ids)[0]
                if hasattr(prompt_embeds, "to"):
                    prompt_embeds = prompt_embeds.to(device=device, dtype=unet_dtype)

                img_t = self.image_processor.preprocess(image)
                if hasattr(img_t, "to"):
                    img_t = img_t.to(device=device, dtype=vae_dtype)
                target_batch = int(img_t.shape[0])

                if ref_image is not None:
                    ref_t = self.image_processor.preprocess(ref_image)
                    if hasattr(ref_t, "to"):
                        ref_t = ref_t.to(device=device, dtype=vae_dtype)
                    enc_in = torch.cat([img_t, ref_t], dim=0)
                else:
                    enc_in = img_t

                enc_out = self.vae.encode(enc_in)
                if hasattr(enc_out, "latent_dist"):
                    latents = enc_out.latent_dist.sample(generator)
                elif hasattr(enc_out, "latents"):
                    latents = enc_out.latents
                else:
                    latents = enc_out

                scaling_factor = float(getattr(getattr(self.vae, "config", None), "scaling_factor", 0.18215))
                latents = latents * scaling_factor
                if hasattr(latents, "to"):
                    latents = latents.to(device=device, dtype=unet_dtype)

                if ref_image is not None:
                    prompt_embeds = torch.cat([prompt_embeds, prompt_embeds], dim=0)

                if timesteps is not None:
                    ts_list = [int(t) for t in timesteps]
                    try:
                        self.scheduler.set_timesteps(timesteps=ts_list, device=device)
                    except TypeError:
                        self.scheduler.set_timesteps(len(ts_list), device=device)
                        self.scheduler.timesteps = torch.tensor(ts_list, device=device)
                else:
                    self.scheduler.set_timesteps(int(num_inference_steps), device=device)

                for t in self.scheduler.timesteps:
                    latent_model_input = self.scheduler.scale_model_input(latents, t)
                    noise_pred = self.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=prompt_embeds,
                        return_dict=False,
                    )[0]
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if ref_image is not None:
                    latents = latents[:target_batch]

                vae_enc = getattr(self.vae, "encoder", None)
                vae_dec = getattr(self.vae, "decoder", None)
                if vae_enc is not None and vae_dec is not None and hasattr(vae_enc, "current_down_blocks"):
                    down_blocks = vae_enc.current_down_blocks
                    if ref_image is not None and isinstance(down_blocks, (list, tuple)):
                        vae_dec.incoming_skip_acts = [b[:target_batch] for b in down_blocks]
                    else:
                        vae_dec.incoming_skip_acts = down_blocks

                if output_type == "latent":
                    decoded = latents
                else:
                    decode_in = latents / scaling_factor
                    if hasattr(decode_in, "to"):
                        decode_in = decode_in.to(dtype=vae_dtype)
                    decoded = self.vae.decode(decode_in, return_dict=False)[0]
                    if ref_image is not None and getattr(decoded, "shape", [target_batch])[0] > target_batch:
                        decoded = decoded[:target_batch]
                    if hasattr(decoded, "to") and hasattr(torch, "float32"):
                        decoded = decoded.to(dtype=torch.float32)
                    do_denorm = [True] * int(getattr(decoded, "shape", [target_batch])[0])
                    decoded = self.image_processor.postprocess(
                        decoded, output_type=output_type, do_denormalize=do_denorm
                    )

            if hasattr(self, "maybe_free_model_hooks"):
                self.maybe_free_model_hooks()
            if not return_dict:
                return (decoded, None)
            if pipeline_output_cls is not None:
                return pipeline_output_cls(images=decoded, nsfw_content_detected=None)
            return types.SimpleNamespace(images=decoded, nsfw_content_detected=None)

    DifixPipeline.__name__ = "DifixPipeline"
    DifixPipeline.__qualname__ = "DifixPipeline"
    _DIFIX_PIPELINE_CLASS_CACHE[cache_key] = DifixPipeline
    return DifixPipeline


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
    sh_deg: int,
    max_splats_per_chunk: int | None = None,
    device: str = "cuda",
) -> tuple[Any, Any]:
    """Frustum-cull on CPU, depth-sort front-to-back, and alpha-composite chunked GPU splat uploads."""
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

    k_t = torch.tensor(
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
            c_cols = _gsplat_colors(c_gpu)
            c_qn = F.normalize(c_gpu["quats"], dim=-1)
            c_se = torch.exp(c_gpu["scales"])
            c_os = torch.sigmoid(c_gpu["opacities"])
            ren, alp, _ = rasterization(
                means=c_gpu["means"],
                quats=c_qn,
                scales=c_se,
                opacities=c_os,
                colors=c_cols,
                viewmats=w2c_t[None],
                Ks=k_t[None],
                width=rw,
                height=rh,
                sh_degree=sh_deg,
                packed=True,
                radius_clip=3.0,
            )
            c_rgb = ren[0].detach().cpu().to(torch.float32)
            c_alp = alp[0].detach().cpu().to(torch.float32).clamp(0.0, 1.0)
            if c_alp.ndim == 2:
                c_alp = c_alp.unsqueeze(-1)
            accum_rgb = accum_rgb + transmittance * c_rgb
            accum_alpha = accum_alpha + transmittance * c_alp
            transmittance = transmittance * (1.0 - c_alp).clamp(0.0, 1.0)
            del ren, alp, c_gpu, c_cols, c_qn, c_se, c_os
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    del k_t, w2c_t
    return accum_rgb.clamp(0.0, 1.0), accum_alpha.clamp(0.0, 1.0)


def _refine_eval_holdout(
    cpu_params: dict[str, Any],
    holdout_frames: Sequence[dict[str, Any]],
    sh_deg: int,
    mres: int,
    *,
    chunked_camera: bool = False,
    device: str = "cuda",
    max_splats_per_chunk: int | None = None,
) -> float | None:
    """Standalone holdout PSNR evaluation helper; zero GPU tensors survive return."""
    if not holdout_frames:
        return None
    import numpy as np
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from PIL import Image

    psnrs: list[float] = []
    subset = holdout_frames[:4] if chunked_camera else holdout_frames[:8]
    if chunked_camera:
        effective_res = max(256, int(mres) // 2)
        for hf in subset:
            rw, rh, sc = _scaled_dims(hf["width"], hf["height"], effective_res)
            rgb_cpu, _ = _rasterize_camera_chunked_splats(
                cpu_params,
                hf["worldToCamera"],
                fx=hf["fx"] * sc,
                fy=hf["fy"] * sc,
                cx=hf["cx"] * sc,
                cy=hf["cy"] * sc,
                rw=rw,
                rh=rh,
                sh_deg=sh_deg,
                max_splats_per_chunk=max_splats_per_chunk,
                device=device,
            )
            with Image.open(hf["path"]) as im:
                rgb_gt = im.convert("RGB")
                if rgb_gt.size != (rw, rh):
                    rgb_gt = rgb_gt.resize((rw, rh), Image.BILINEAR)
                gt_cpu = torch.from_numpy(np.array(rgb_gt, dtype=np.uint8)).to(torch.float32) / 255.0
            mse = float(((rgb_cpu.clamp(0, 1) - gt_cpu) ** 2).mean().item())
            psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
        return round(sum(psnrs) / len(psnrs), 2) if psnrs else None

    gpu_p = {k: v.to(device) for k, v in cpu_params.items()}
    with torch.no_grad():
        cols = _gsplat_colors(gpu_p)
        qn = F.normalize(gpu_p["quats"], dim=-1)
        se = torch.exp(gpu_p["scales"])
        osig = torch.sigmoid(gpu_p["opacities"])
        for hf in subset:
            rw, rh, sc = _scaled_dims(hf["width"], hf["height"], mres)
            k_t = torch.tensor(
                [[hf["fx"] * sc, 0.0, hf["cx"] * sc], [0.0, hf["fy"] * sc, hf["cy"] * sc], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=device,
            )
            w2c_t = torch.tensor(hf["worldToCamera"], dtype=torch.float32, device=device)
            gt = _load_gt_cuda(hf["path"], rw, rh) if device == "cuda" else (
                torch.from_numpy(
                    np.array(Image.open(hf["path"]).convert("RGB").resize((rw, rh), Image.BILINEAR), dtype=np.uint8)
                ).to(device=device, dtype=torch.float32)[None] / 255.0
            )
            ren, _, _ = rasterization(
                means=gpu_p["means"],
                quats=qn,
                scales=se,
                opacities=osig,
                colors=cols,
                viewmats=w2c_t[None],
                Ks=k_t[None],
                width=rw,
                height=rh,
                sh_degree=sh_deg,
                packed=True,
            )
            mse = float(((ren[0].clamp(0, 1) - gt[0]) ** 2).mean().item())
            psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
            del ren, gt, k_t, w2c_t
    return round(sum(psnrs) / len(psnrs), 2) if psnrs else None


def _refine_phase_a_render(
    cpu_params: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    sh_deg: int,
    r_dir: Path,
    working_res: int,
    *,
    chunked_camera: bool = False,
    device: str = "cuda",
    max_splats_per_chunk: int | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Standalone Phase A render helper; writes sequential integer-indexed files and leaks zero GPU tensors.

    In `chunked_camera=True` fallback mode, reduces render resolution (`max(256, working_res // 2)`) and
    streams depth-sorted frustum-culled splat chunks to GPU with front-to-back alpha compositing.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from PIL import Image

    rendered_items: list[dict[str, Any]] = []
    round_voids: list[float] = []
    if chunked_camera:
        effective_res = max(256, int(working_res) // 2)
        for cand_idx, cand in enumerate(candidates):
            rw, rh, sc = _scaled_dims(cand["width"], cand["height"], effective_res)
            rgb_cpu, alp_cpu = _rasterize_camera_chunked_splats(
                cpu_params,
                cand["worldToCamera"],
                fx=cand["fx"] * sc,
                fy=cand["fy"] * sc,
                cx=cand["cx"] * sc,
                cy=cand["cy"] * sc,
                rw=rw,
                rh=rh,
                sh_deg=sh_deg,
                max_splats_per_chunk=max_splats_per_chunk,
                device=device,
            )
            rgb_u8 = (rgb_cpu.clamp(0, 1) * 255.0).to(torch.uint8).numpy()
            alp_np = alp_cpu.squeeze(-1).clamp(0, 1).numpy().astype(np.float32)

            vf = float((alp_np < 0.5).mean())
            round_voids.append(vf)
            ip = r_dir / f"render_{cand_idx:04d}.png"
            ap = r_dir / f"render_{cand_idx:04d}_alpha.npy"
            Image.fromarray(rgb_u8).save(ip)
            np.save(ap, alp_np)
            rendered_items.append(
                {**cand, "candidateIndex": cand_idx, "renderPath": ip, "alphaPath": ap, "voidFraction": vf}
            )
        return rendered_items, round_voids

    gpu_p = {k: v.to(device) for k, v in cpu_params.items()}
    with torch.no_grad():
        cols = _gsplat_colors(gpu_p)
        qn = F.normalize(gpu_p["quats"], dim=-1)
        se = torch.exp(gpu_p["scales"])
        osig = torch.sigmoid(gpu_p["opacities"])
        for cand_idx, cand in enumerate(candidates):
            rw, rh, sc = _scaled_dims(cand["width"], cand["height"], working_res)
            k_t = torch.tensor(
                [[cand["fx"] * sc, 0.0, cand["cx"] * sc], [0.0, cand["fy"] * sc, cand["cy"] * sc], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=device,
            )
            w2c_t = torch.tensor(cand["worldToCamera"], dtype=torch.float32, device=device)
            ren, alp, _ = rasterization(
                means=gpu_p["means"],
                quats=qn,
                scales=se,
                opacities=osig,
                colors=cols,
                viewmats=w2c_t[None],
                Ks=k_t[None],
                width=rw,
                height=rh,
                sh_degree=sh_deg,
                packed=True,
            )
            rgb_u8 = (ren[0].clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
            alp_np = alp[0].squeeze(-1).clamp(0, 1).cpu().numpy().astype(np.float32)
            del ren, alp, k_t, w2c_t

            vf = float((alp_np < 0.5).mean())
            round_voids.append(vf)
            # Strictly sequential integer-indexed filenames (NEVER derived from client camera["id"]).
            ip = r_dir / f"render_{cand_idx:04d}.png"
            ap = r_dir / f"render_{cand_idx:04d}_alpha.npy"
            Image.fromarray(rgb_u8).save(ip)
            np.save(ap, alp_np)
            rendered_items.append(
                {**cand, "candidateIndex": cand_idx, "renderPath": ip, "alphaPath": ap, "voidFraction": vf}
            )
    return rendered_items, round_voids


def _refine_phase_b_enhance(
    model_id: str,
    rendered_items: Sequence[dict[str, Any]],
    train_frames: Sequence[dict[str, Any]],
    e_dir: Path,
    *,
    strength: str,
    working_res: int,
    low_vram: bool = False,
) -> list[dict[str, Any]]:
    """Standalone Phase B enhance helper; loads/unloads bf16 DifixPipeline cleanly and writes sequential integer filenames."""
    if model_id != "difix_ref":
        raise RuntimeError(f"Enhancer model {model_id!r} is not implemented in Colab runtime")

    import torch
    from PIL import Image

    if not os.environ.get("HF_TOKEN"):
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

    pipeline_cls = _get_difix_pipeline_class()
    hf_revision = (os.environ.get("SPLAT_DIFIX_REF_REVISION") or DIFIX_REF_HF_REVISION).strip() or DIFIX_REF_HF_REVISION
    pipe = pipeline_cls.from_pretrained(
        "nvidia/difix_ref",
        revision=hf_revision,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    pipe.to("cuda")
    if low_vram:
        for attr in ("enable_attention_slicing", "enable_vae_slicing", "enable_vae_tiling"):
            fn = getattr(pipe, attr, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)

    timestep = {"conservative": 150, "balanced": 199, "aggressive": 249}.get(strength, 199)
    enhanced_items: list[dict[str, Any]] = []
    try:
        for item_idx, item in enumerate(rendered_items):
            cand_idx = int(item.get("candidateIndex", item_idx))
            ref_f = train_frames[min(max(0, int(item["nearestRefIndex"])), len(train_frames) - 1)]
            with Image.open(item["renderPath"]) as r_im, Image.open(ref_f["path"]) as ref_im:
                r_rgb = r_im.convert("RGB")
                ew, eh, _ = _scaled_dims(r_rgb.width, r_rgb.height, working_res)
                if r_rgb.size != (ew, eh):
                    r_rgb = r_rgb.resize((ew, eh), Image.BILINEAR)
                ref_rgb = ref_im.convert("RGB").resize(r_rgb.size, Image.BILINEAR)
                with torch.inference_mode():
                    out = pipe(
                        prompt="remove degradation and floating artifacts, preserve scene details",
                        image=r_rgb,
                        ref_image=ref_rgb,
                        num_inference_steps=1,
                        timesteps=[timestep],
                        guidance_scale=0.0,
                    )
                out_img = out.images[0] if hasattr(out, "images") else out[0]
            # Strictly sequential integer-indexed filenames (NEVER derived from client camera["id"]).
            ep = e_dir / f"enhanced_{cand_idx:04d}.png"
            out_img.save(ep)
            enhanced_items.append({**item, "candidateIndex": cand_idx, "enhancedPath": ep})
            if low_vram and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return enhanced_items
    finally:
        try:
            pipe.to("cpu")
        except Exception:
            pass
        del pipe


def _refine_phase_c_distill(
    *,
    cpu_params: dict[str, Any],
    sh_deg: int,
    initial_count: int,
    train_frames: Sequence[dict[str, Any]],
    enhanced_items: Sequence[dict[str, Any]],
    r_idx: int,
    num_rounds: int,
    round_steps: int,
    global_step_start: int,
    total_steps: int,
    anchor_weight: float,
    preview_interval: int,
    surface_constraints: Sequence[dict[str, Any]],
    meters_per_unit: float | None,
    plane_weight: float,
    model_id: str,
    working_res: int,
    t0: float,
    active_region_fallback: bool = False,
    real_step_start: int = 0,
    enhanced_step_start: int = 0,
) -> tuple[dict[str, Any], int, int, int]:
    """Standalone Phase C distill helper; returns ONLY CPU tensors + step count (zero GPU tensors survive)."""
    import torch
    import torch.nn.functional as F
    from gsplat import MCMCStrategy, rasterization
    from PIL import Image
    from pytorch_msssim import ssim

    active_indices = None
    if active_region_fallback:
        active_indices = _select_active_region_indices(
            cpu_params, enhanced_items, surface_constraints, max_fraction=0.5
        )
        source_cpu = {k: v[active_indices].clone() for k, v in cpu_params.items()}
    else:
        source_cpu = cpu_params

    params = torch.nn.ParameterDict(
        {k: torch.nn.Parameter(v.clone().to("cuda")) for k, v in source_cpu.items()}
    )
    cap_max = max(initial_count, min(int(initial_count * 1.15), initial_count + 250_000))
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

    real_step_idx = max(0, int(real_step_start))
    enhanced_step_idx = max(0, int(enhanced_step_start))

    for lstep in range(round_steps):
        global_idx = global_step_start + lstep
        use_real, view_idx, real_step_idx, enhanced_step_idx = _select_distill_view_step(
            global_idx,
            real_step_idx,
            enhanced_step_idx,
            num_real_views=len(train_frames),
            num_enhanced_views=len(enhanced_items),
            anchor_weight=anchor_weight,
        )
        if use_real:
            fr = train_frames[view_idx]
            rw, rh, sc = _scaled_dims(fr["width"], fr["height"], working_res)
            gt = _load_gt_cuda(fr["path"], rw, rh)
            fx, fy, cx, cy = fr["fx"] * sc, fr["fy"] * sc, fr["cx"] * sc, fr["cy"] * sc
            w2c_t = torch.tensor(fr["worldToCamera"], dtype=torch.float32, device="cuda")
            cam_nm = fr["name"]
        else:
            cand = enhanced_items[view_idx]
            rw, rh, sc = _scaled_dims(cand["width"], cand["height"], working_res)
            gt = _load_gt_cuda(cand["enhancedPath"], rw, rh)
            fx, fy, cx, cy = cand["fx"] * sc, cand["fy"] * sc, cand["cx"] * sc, cand["cy"] * sc
            w2c_t = torch.tensor(cand["worldToCamera"], dtype=torch.float32, device="cuda")
            cam_nm = f"cam_{int(cand.get('candidateIndex', 0)):04d}"

        k_t = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda")
        extra_kw = {"radius_clip": 3.0} if active_region_fallback else {}
        ren, _, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=_gsplat_colors(params),
            viewmats=w2c_t[None],
            Ks=k_t[None],
            width=rw,
            height=rh,
            sh_degree=sh_deg,
            packed=True,
            **extra_kw,
        )
        if strategy is not None and strat_state is not None:
            strategy.step_pre_backward(params, optimizers, strat_state, lstep, info)
        loss = 0.8 * F.l1_loss(ren, gt) + 0.2 * (1.0 - ssim(ren.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2), data_range=1.0))
        if surface_constraints and meters_per_unit:
            alpha_s = torch.sigmoid(params["opacities"]).detach()
            p_losses = []
            for sc_item in surface_constraints:
                c_t = torch.tensor(sc_item["center"], dtype=params["means"].dtype, device="cuda")
                r_t = torch.tensor(_quat_xyzw_to_mat3(sc_item["rotationXYZW"]), dtype=params["means"].dtype, device="cuda")
                hx, hz = float(sc_item["halfExtentsXZ"][0]), float(sc_item["halfExtentsXZ"][1])
                hth = float(sc_item["thicknessMeters"]) / float(meters_per_unit)
                loc = (params["means"] - c_t[None, :]) @ r_t
                m_in = (loc[:, 0].abs() <= hx) & (loc[:, 2].abs() <= hz) & (loc[:, 1].abs() <= hth) & (alpha_s >= 0.05)
                if torch.any(m_in):
                    p_losses.append(((loc[m_in, 1] ** 2) * alpha_s[m_in]).mean())
            if p_losses:
                loss = loss + plane_weight * (sum(p_losses) / len(p_losses))

        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if strategy is not None and strat_state is not None:
            strategy.step_post_backward(params, optimizers, strat_state, lstep, info, lr=optimizers["means"].param_groups[0]["lr"])

        cur_step = global_step_start + lstep + 1
        if cur_step % 100 == 0 or lstep == round_steps - 1:
            elapsed = max(0.01, time.monotonic() - t0)
            emit({
                "kind": "progress",
                "phase": "refining",
                "subphase": "refine:distill",
                "detail": f"Round {r_idx + 1}/{num_rounds} step {cur_step}/{total_steps} · loss {float(loss):.4f}",
                "current": cur_step,
                "total": total_steps,
                "training": {
                    "backendName": f"gsplat-refine:{model_id}",
                    "currentStep": cur_step,
                    "totalSteps": total_steps,
                    "activeSplatCount": int(params["means"].shape[0]),
                    "maxSplatCount": cap_max,
                    "stepsPerSecond": round(cur_step / elapsed, 2),
                    "elapsedSeconds": round(elapsed, 1),
                    "loss": round(float(loss), 4),
                },
                "gpu": query_gpu(),
            })

        if cur_step % preview_interval == 0 and cur_step < total_steps:
            prev_path = OUT_DIR / f"refine_preview_step_{cur_step:06d}.ply"
            write_sh0_ply(prev_path, params["means"], params["scales"], params["quats"], params["opacities"], params["sh0"], max_splats=100_000)
            emit({
                "kind": "artifact",
                "phase": "refining",
                "detail": f"Refine preview splat ready at step {cur_step}",
                "remoteArtifact": {"kind": "preview-splat", "label": prev_path.name, "remotePath": str(prev_path), "step": cur_step},
            })
            r_path = OUT_DIR / f"refine_render_step_{cur_step:06d}.jpg"
            pil_r = Image.fromarray((ren[0].detach().clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy())
            pil_r.thumbnail((960, 960))
            pil_r.save(r_path, quality=85)
            emit({
                "kind": "artifact",
                "phase": "refining",
                "detail": f"Refine render preview at step {cur_step}",
                "remoteArtifact": {"kind": "preview-render", "label": r_path.name, "remotePath": str(r_path), "contentType": "image/jpeg", "step": cur_step, "cameraName": cam_nm},
            })

        if active_region_fallback and (lstep % 10 == 0) and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if active_region_fallback and active_indices is not None:
        updated_cpu = {k: v.detach().cpu().clone() for k, v in cpu_params.items()}
        for k in updated_cpu:
            updated_cpu[k][active_indices] = params[k].detach().cpu()
    else:
        updated_cpu = {k: v.detach().cpu().clone() for k, v in params.items()}

    return (
        updated_cpu,
        round_steps,
        real_step_idx - max(0, int(real_step_start)),
        enhanced_step_idx - max(0, int(enhanced_step_start)),
    )


def run_refine(submission: dict[str, Any]) -> None:
    """24 GB L4 safe sequential refine pipeline on Colab GPU (Phase A Render -> Phase B Enhance -> Phase C Distill)."""
    cfg = submission["refineConfig"]
    mode = str(cfg["mode"])
    model_id = str(cfg["model"])
    strength = str(cfg.get("strength", "balanced"))
    total_steps = int(cfg.get("distillSteps", 1500))
    anchor_weight = float(cfg.get("anchorRealViewWeight", 0.7))
    preview_interval = max(1, int(cfg.get("previewIntervalSteps", 250)))
    surface_constraints = list(cfg.get("surfaceConstraints") or [])
    meters_per_unit = cfg.get("metersPerSourceUnit")
    target_cameras = list(cfg.get("targetCameras") or [])

    if model_id not in COLAB_SUPPORTED_REFINE_MODELS:
        raise RuntimeError(
            f"Refine model {model_id!r} is not implemented in Colab runtime "
            f"(supported: {sorted(COLAB_SUPPORTED_REFINE_MODELS)})"
        )

    pkgs = [
        "pycolmap",
        "gsplat",
        "pytorch-msssim",
        "pillow",
        "diffusers",
        "transformers",
        "accelerate",
        "peft",
        "einops",
    ]
    ensure_packages(pkgs)

    import pycolmap
    import torch
    if torch.cuda.is_available() and "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    from PIL import Image

    splat_entry = next((f for f in submission.get("files", []) if f.get("role") == "splat"), None)
    if splat_entry is None:
        raise FileNotFoundError("Missing declared splat .ply input in submission")
    input_ply = (INPUT_DIR / "splat" / splat_entry["relativePath"]).resolve()
    splat_root = (INPUT_DIR / "splat").resolve()
    if input_ply == splat_root or splat_root not in input_ply.parents or not input_ply.is_file():
        raise FileNotFoundError(f"Splat .ply file not found: {splat_entry['relativePath']!r}")

    emit({"kind": "loading", "phase": "refining", "subphase": "refine:load", "detail": f"Loading {splat_entry['relativePath']} directly into gsplat tensors"})
    cpu_params, sh_deg = _load_ply_to_cpu_params(input_ply)
    initial_count = int(cpu_params["means"].shape[0])

    recon_dir = INPUT_DIR / "reconstruction"
    for tar_path in recon_dir.rglob("*.tar"):
        _safe_extract_tar(tar_path, recon_dir / "_extracted")
    cam_file = next(recon_dir.rglob("cameras.bin"), None) or next(recon_dir.rglob("cameras.txt"), None)
    if cam_file is None:
        raise FileNotFoundError("Missing COLMAP sparse model in reconstruction inputs")

    work_dir = OUT_DIR / "refine_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    colmap_model, images_dir = _undistort_colmap_to_pinhole(
        pycolmap, cam_file.parent, INPUT_DIR / "capture", work_dir / "undistorted"
    )

    # Keep frames strictly on disk (stream 1 image to GPU at a time).
    frames: list[dict[str, Any]] = []
    for img in sorted(colmap_model.images.values(), key=lambda x: x.name):
        p = _safe_image_path(images_dir, img.name)
        if p is None:
            continue
        cam = colmap_model.cameras[img.camera_id]
        with Image.open(p) as hdr:
            w, h = hdr.size
        fx, fy, cx, cy = _cam_intr_pinhole(cam, w, h)
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        rot = pose.rotation.matrix()
        tr = pose.translation
        w2c = [
            [float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]), float(tr[0])],
            [float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]), float(tr[1])],
            [float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]), float(tr[2])],
            [0.0, 0.0, 0.0, 1.0],
        ]
        frames.append({"name": img.name, "path": p, "width": w, "height": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "worldToCamera": w2c})
    if not frames:
        raise RuntimeError("No capture reference frames matched the reconstruction model")

    # Deterministic holdout split outside optimization.
    if len(frames) >= 8:
        holdout_frames = [f for i, f in enumerate(frames) if i % 8 == 0]
        train_frames = [f for i, f in enumerate(frames) if i % 8 != 0]
    else:
        holdout_frames, train_frames = [], frames

    def _nearest_train(w2c: list[list[float]]) -> int:
        tc = _cam_center(w2c)
        return min(
            range(len(train_frames)),
            key=lambda i: sum((a - b) ** 2 for a, b in zip(tc, _cam_center(train_frames[i]["worldToCamera"]))),
        )

    # Build candidate camera rounds.
    if mode == "fill_angles":
        rounds_cands: list[list[dict[str, Any]]] = []
        for r_idx, frac in enumerate((1.0 / 3.0, 2.0 / 3.0, 1.0)):
            rc: list[dict[str, Any]] = []
            for tgt in target_cameras:
                ref_i = _nearest_train(tgt["worldToCamera"])
                src = train_frames[ref_i]
                cs, ct = _cam_center(src["worldToCamera"]), _cam_center(tgt["worldToCamera"])
                ci = tuple((1.0 - frac) * cs[k] + frac * ct[k] for k in range(3))
                qs = _mat3_to_quat_xyzw([src["worldToCamera"][k][:3] for k in range(3)])
                qt = _mat3_to_quat_xyzw([tgt["worldToCamera"][k][:3] for k in range(3)])
                ri = _quat_xyzw_to_mat3(list(_slerp_xyzw(qs, qt, frac)))
                rc.append({
                    "id": f"{tgt['id']}_r{r_idx + 1}",
                    "worldToCamera": _w2c_from_rc(ri, ci),
                    "width": int(tgt["width"]),
                    "height": int(tgt["height"]),
                    "fx": float(tgt["fx"]),
                    "fy": float(tgt["fy"]),
                    "cx": float(tgt["cx"]),
                    "cy": float(tgt["cy"]),
                    "nearestRefIndex": ref_i,
                })
            rounds_cands.append(rc)
    else:
        stride = max(1, max(1, len(train_frames) - 1) // 24)
        cands: list[dict[str, Any]] = []
        for i in range(0, max(1, len(train_frames) - 1), stride):
            if len(cands) >= 24:
                break
            a = train_frames[i]
            b = train_frames[min(len(train_frames) - 1, i + 1)]
            ca, cb = _cam_center(a["worldToCamera"]), _cam_center(b["worldToCamera"])
            cm = tuple(0.5 * (ca[k] + cb[k]) for k in range(3))
            qa = _mat3_to_quat_xyzw([a["worldToCamera"][k][:3] for k in range(3)])
            qb = _mat3_to_quat_xyzw([b["worldToCamera"][k][:3] for k in range(3)])
            rm = _quat_xyzw_to_mat3(list(_slerp_xyzw(qa, qb, 0.5)))
            cands.append({
                "id": f"interp_{i:04d}",
                "worldToCamera": _w2c_from_rc(rm, cm),
                "width": a["width"],
                "height": a["height"],
                "fx": a["fx"],
                "fy": a["fy"],
                "cx": a["cx"],
                "cy": a["cy"],
                "nearestRefIndex": i,
            })
        rounds_cands = [cands]

    def _warn_backoff(phase_name: str, old_r: int, new_r: int) -> None:
        emit({"kind": "warning", "phase": "refining", "detail": f"CUDA OOM in {phase_name} at {old_r}px; backing off to {new_r}px"})

    def _warn_fallback(phase_name: str, res: int) -> None:
        emit({
            "kind": "warning",
            "phase": "refining",
            "detail": f"CUDA OOM in {phase_name} at {res}px; falling back to chunked-camera / smaller-active-region mode",
        })

    working_res = 1600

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
            val, final_res = _run_with_oom_backoff(
                lambda res: _refine_eval_holdout(eval_params, holdout_frames, sh_deg, res, chunked_camera=True),
                initial_resolution=start_res,
                min_resolution=512,
                on_backoff=lambda o, n: _warn_backoff(phase_label, o, n),
            )
            return val, (final_res, True)

        val, final_res = _run_with_oom_backoff(
            lambda res: _refine_eval_holdout(eval_params, holdout_frames, sh_deg, res, chunked_camera=False),
            initial_resolution=start_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff(phase_label, o, n),
            fallback_fn=lambda res: _refine_eval_holdout(eval_params, holdout_frames, sh_deg, res, chunked_camera=True),
            on_fallback=_mark_fallback,
        )
        return val, (final_res, used_chunked)

    _reset_vram_peak()
    baseline_psnr, baseline_eval_cfg = _eval_holdout_with_config(
        cpu_params, "baseline eval", working_res, False
    )
    working_res = baseline_eval_cfg[0]
    _emit_vram_checkpoint("baseline_eval")

    num_rounds = max(1, len(rounds_cands))
    steps_per_round = max(1, total_steps // num_rounds)
    plane_weight = {"conservative": 0.05, "balanced": 0.15, "aggressive": 0.30}.get(strength, 0.15)
    global_step = 0
    real_step_cursor = 0
    enhanced_step_cursor = 0
    void_fracs: list[float] = []
    t0 = time.monotonic()

    for r_idx, candidates in enumerate(rounds_cands):
        # Phase A: Render candidates + accumulated alpha maps via standalone helper, then free VRAM.
        emit({"kind": "progress", "phase": "refining", "subphase": "refine:render", "detail": f"Round {r_idx + 1}/{num_rounds} Phase A: rendering {len(candidates)} candidate views", "current": r_idx, "total": num_rounds, "gpu": query_gpu()})
        r_dir = work_dir / f"round_{r_idx}" / "render"
        r_dir.mkdir(parents=True, exist_ok=True)
        _reset_vram_peak()
        (rendered_items, round_voids), working_res = _run_with_oom_backoff(
            lambda res: _refine_phase_a_render(cpu_params, candidates, sh_deg, r_dir, res, chunked_camera=False),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("render", o, n),
            fallback_fn=lambda res: _refine_phase_a_render(cpu_params, candidates, sh_deg, r_dir, res, chunked_camera=True),
            on_fallback=lambda r: _warn_fallback("render", r),
        )
        void_fracs.extend(round_voids)
        _emit_vram_checkpoint(f"round_{r_idx}_render")

        # Phase B: Load enhancer independently in bf16 via standalone helper, enhance to disk, unload & free VRAM.
        emit({"kind": "progress", "phase": "refining", "subphase": "refine:enhance", "detail": f"Round {r_idx + 1}/{num_rounds} Phase B: enhancing {len(rendered_items)} views with {model_id} (bf16)", "current": r_idx, "total": num_rounds, "gpu": query_gpu()})
        e_dir = work_dir / f"round_{r_idx}" / "enhanced"
        e_dir.mkdir(parents=True, exist_ok=True)
        _reset_vram_peak()
        enhanced_items, working_res = _run_with_oom_backoff(
            lambda res: _refine_phase_b_enhance(
                model_id, rendered_items, train_frames, e_dir, strength=strength, working_res=res, low_vram=False
            ),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("enhance", o, n),
            fallback_fn=lambda res: _refine_phase_b_enhance(
                model_id, rendered_items, train_frames, e_dir, strength=strength, working_res=res, low_vram=True
            ),
            on_fallback=lambda r: _warn_fallback("enhance", r),
        )
        _emit_vram_checkpoint(f"round_{r_idx}_enhance")

        # Phase C: Anchored gsplat distillation via standalone helper with OBB surface plane loss & OOM backoff.
        round_steps = (total_steps - global_step) if r_idx == num_rounds - 1 else steps_per_round
        _reset_vram_peak()
        (cpu_params, steps_done, real_done, enh_done), working_res = _run_with_oom_backoff(
            lambda res: _refine_phase_c_distill(
                cpu_params=cpu_params,
                sh_deg=sh_deg,
                initial_count=initial_count,
                train_frames=train_frames,
                enhanced_items=enhanced_items,
                r_idx=r_idx,
                num_rounds=num_rounds,
                round_steps=round_steps,
                global_step_start=global_step,
                total_steps=total_steps,
                anchor_weight=anchor_weight,
                preview_interval=preview_interval,
                surface_constraints=surface_constraints,
                meters_per_unit=meters_per_unit,
                plane_weight=plane_weight,
                model_id=model_id,
                working_res=res,
                t0=t0,
                active_region_fallback=False,
                real_step_start=real_step_cursor,
                enhanced_step_start=enhanced_step_cursor,
            ),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("distill", o, n),
            fallback_fn=lambda res: _refine_phase_c_distill(
                cpu_params=cpu_params,
                sh_deg=sh_deg,
                initial_count=initial_count,
                train_frames=train_frames,
                enhanced_items=enhanced_items,
                r_idx=r_idx,
                num_rounds=num_rounds,
                round_steps=round_steps,
                global_step_start=global_step,
                total_steps=total_steps,
                anchor_weight=anchor_weight,
                preview_interval=preview_interval,
                surface_constraints=surface_constraints,
                meters_per_unit=meters_per_unit,
                plane_weight=plane_weight,
                model_id=model_id,
                working_res=res,
                t0=t0,
                active_region_fallback=True,
                real_step_start=real_step_cursor,
                enhanced_step_start=enhanced_step_cursor,
            ),
            on_fallback=lambda r: _warn_fallback("distill", r),
        )
        global_step += steps_done
        real_step_cursor += real_done
        enhanced_step_cursor += enh_done
        _emit_vram_checkpoint(f"round_{r_idx}_distill")

    def _eval_post_at(target_res: int, target_chunked: bool) -> tuple[float | None, tuple[int, bool]]:
        start_r = min(working_res, target_res) if not target_chunked else target_res
        return _eval_holdout_with_config(cpu_params, "post-refine eval", start_r, target_chunked)

    def _reeval_baseline_at(target_res: int, target_chunked: bool) -> tuple[float | None, tuple[int, bool]]:
        base_params, base_sh = _load_ply_to_cpu_params(input_ply)
        try:
            if base_sh != sh_deg:
                base_sh = sh_deg
            return _eval_holdout_with_config(base_params, "baseline re-eval", target_res, target_chunked)
        finally:
            del base_params
            _clear_vram()

    _reset_vram_peak()
    baseline_psnr, refined_psnr, final_eval_cfg = _reconcile_matched_holdout_eval(
        baseline_psnr=baseline_psnr,
        baseline_config=baseline_eval_cfg,
        eval_post=_eval_post_at,
        eval_baseline_at=_reeval_baseline_at,
        on_reeval_baseline=lambda old_cfg, new_cfg: emit(
            {
                "kind": "log",
                "phase": "refining",
                "subphase": "refine:eval_reconcile",
                "detail": (
                    f"Re-evaluating baseline holdout PSNR at {new_cfg[0]}px "
                    f"(chunked={new_cfg[1]}) to match post-refine eval (was {old_cfg[0]}px, chunked={old_cfg[1]})"
                ),
            }
        ),
    )
    working_res = final_eval_cfg[0]
    _emit_vram_checkpoint("post_eval")

    delta = round(refined_psnr - baseline_psnr, 2) if (refined_psnr is not None and baseline_psnr is not None) else None
    mean_void = round(sum(void_fracs) / len(void_fracs), 4) if void_fracs else 0.0
    emit({
        "kind": "eval",
        "phase": "refining",
        "subphase": "refine:eval",
        "detail": f"Holdout eval: {refined_psnr} dB (delta {delta:+.2f} dB)" if delta is not None else f"Refine completed ({mode})",
        "eval": {"mode": mode, "model": model_id, "baselineHoldoutPsnr": baseline_psnr, "refinedHoldoutPsnr": refined_psnr, "psnrDeltaDb": delta, "meanVoidFraction": mean_void},
    })

    final_ply = OUT_DIR / f"colab_refined_{mode}_{global_step}.ply"
    final_count = _save_cpu_params_to_ply(final_ply, cpu_params, sh_deg)
    emit({
        "kind": "artifact",
        "phase": "exporting",
        "detail": "Final refined PLY ready",
        "remoteArtifact": {"kind": "splat-ply", "label": final_ply.name, "remotePath": str(final_ply), "step": global_step, "psnr": refined_psnr},
    })
    emit({"kind": "finished", "phase": "completed", "detail": f"Refined {final_count} splats ({mode} via {model_id}, {global_step} steps) on Colab GPU"})


def main() -> None:
    exit_code = 0
    try:
        sub = json.loads((INPUT_DIR / "submission.json").read_text(encoding="utf-8"))
        stage = sub.get("stage")
        if stage == "reconstruct":
            run_reconstruct(sub)
        elif stage == "train":
            run_train(sub)
        elif stage == "refine":
            run_refine(sub)
        else:
            raise ValueError(f"Unsupported job stage: {stage!r}")
    except Exception as exc:
        safe_detail = redact_secrets(str(exc))
        safe_tb = redact_secrets(traceback.format_exc())
        emit({"kind": "failed", "phase": "failed", "detail": safe_detail})
        sys.stderr.write(safe_tb)
        sys.stderr.flush()
        exit_code = 1
    finally:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        DONE_PATH.write_text("1", encoding="utf-8")
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
