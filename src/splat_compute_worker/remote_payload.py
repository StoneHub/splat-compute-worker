"""Colab GPU worker entrypoint executed inside a Google Colab VM by ColabBridgeRunner.

Bundled alongside the shared pure-Python modules (`preview.py`, `protocol.py`, `refine.py`,
`colmap_utils.py`, `cuda_refine.py`) into `/content/run_splat_job.py`.

Reads `/content/job_inputs/submission.json`, installs missing packages (`pycolmap`, `gsplat`,
`pytorch-msssim`), runs reconstruction (GLOMAP/COLMAP), training (`gsplat`), or refine
(Difix3D+ sequential 24 GB L4 pipeline), writes structured events to `/content/job_out/events.jsonl`,
and touches `/content/job_out/DONE` when finished.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from .colmap_utils import (
    camera_intrinsics,
    extract_features_compat,
    is_pinhole_camera as _is_pinhole_camera,
    locate_sparse_model as _locate_sparse_model,
    run_two_stage_exhaustive_matching,
    safe_extract_tar as _safe_extract_tar,
    safe_image_path as _safe_image_path,
    undistort_colmap_to_pinhole,
)
from .cuda_refine import (
    cuda_eval_holdout as _refine_eval_holdout,
    cuda_phase_a_render,
    cuda_phase_b_enhance,
    cuda_phase_c_distill,
)
from .preview import (
    export_compact_gsplat_preview_ply,
    write_sparse_points_as_splat_ply,
)
from .protocol import (
    redact_secrets,
    redact_secrets_in_obj as _redact_obj,
    utc_now_iso as now_iso,
)
from .refine import (
    DIFIX_REF_HF_REVISION,
    SH_C0,
    build_fill_angles_trajectories,
    build_repair_candidate_cameras,
    clear_cuda_cache as _clear_vram,
    execute_sequential_refine_rounds,
    get_cuda_vram_stats as _vram_stats,
    get_difix_pipeline_class as _get_difix_pipeline_class,
    load_ply_to_gsplat_params,
    reconcile_matched_holdout_eval as _reconcile_matched_holdout_eval,
    reset_cuda_peak_memory_stats as _reset_vram_peak,
    run_with_oom_resolution_backoff as _run_with_oom_backoff,
    save_gsplat_params_to_ply as _save_cpu_params_to_ply,
    select_distill_view_step as _core_select_distill_view_step,
    should_use_real_view as _should_use_real_view,
    split_holdout_indices,
    validate_splat_ply_file as _core_validate_splat_ply_file,
)

EVENTS_PATH = Path("/content/job_out/events.jsonl")
OUT_DIR = Path("/content/job_out")
INPUT_DIR = Path("/content/job_inputs")
DONE_PATH = OUT_DIR / "DONE"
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


def _ensure_cuda_arch_env() -> None:
    import torch

    if torch.cuda.is_available() and "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


# Backwards-compatible aliases / thin adapters used by tests.
def write_sh0_ply(
    path: Path, means: Any, scales: Any, quats: Any, opacities: Any, sh0: Any, max_splats: int
) -> None:
    export_compact_gsplat_preview_ply(
        path, means=means, scales=scales, quats=quats, opacities=opacities, sh0=sh0, max_splats=max_splats
    )


def write_sparse_snapshot_ply(path: Path, pts: Any, max_points: int = 120_000) -> None:
    """Compact SH0 PLY of COLMAP sparse points. pts: (N, 6) array x, y, z, r, g, b (0..255)."""
    rows = [
        (float(r[0]), float(r[1]), float(r[2]), int(r[3]), int(r[4]), int(r[5]))
        for r in pts
    ]
    write_sparse_points_as_splat_ply(path, rows, max_points=max_points)


def _cam_intr_pinhole(cam: Any, w: int, h: int) -> tuple[float, float, float, float]:
    return camera_intrinsics(cam, w, h, strict_pinhole=True)


def _undistort_colmap_to_pinhole(
    pycolmap: Any, sparse_dir: Path, images_dir: Path, und_dir: Path
) -> tuple[Any, Path]:
    return undistort_colmap_to_pinhole(
        pycolmap,
        sparse_dir,
        images_dir,
        und_dir,
        on_progress=lambda detail: emit(
            {"kind": "progress", "phase": "refining", "subphase": "refine:undistort", "detail": detail}
        ),
    )


def _validate_splat_ply_file(ply_path: Path) -> dict[str, Any]:
    info = _core_validate_splat_ply_file(ply_path)
    return {
        "vertex_count": info.vertex_count,
        "sh_degree": info.sh_degree,
        "header_bytes": info.header_bytes,
        "vertex_stride": info.vertex_stride,
        "vertex_properties": [p[0] for p in info.vertex_properties],
    }


def _load_ply_to_cpu_params(ply_path: Path) -> tuple[dict[str, Any], int]:
    return load_ply_to_gsplat_params(ply_path, device="cpu")


def _select_distill_view_step(
    global_idx: int,
    real_step_idx: int,
    enhanced_step_idx: int,
    *,
    num_real_views: int,
    num_enhanced_views: int,
    anchor_weight: float,
) -> tuple[bool, int, int, int]:
    return _core_select_distill_view_step(
        global_idx,
        real_step_idx,
        enhanced_step_idx,
        num_real_views=num_real_views,
        num_enhanced_views=num_enhanced_views,
        anchor_real_view_weight=anchor_weight,
    )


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
    return cuda_phase_a_render(
        cpu_params,
        candidates,
        sh_deg,
        r_dir,
        working_res,
        chunked_camera=chunked_camera,
        device=device,
        max_splats_per_chunk=max_splats_per_chunk,
    )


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


def run_reconstruct(submission: dict[str, Any]) -> None:
    ensure_packages(["pycolmap-cuda12", "numpy"])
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

    device = (
        pycolmap.Device.cuda
        if getattr(pycolmap, "has_cuda", False) and hasattr(pycolmap, "Device")
        else pycolmap.Device.auto
    )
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
        run_two_stage_exhaustive_matching(pycolmap, db_path, use_gpu=True, device=device)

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


def run_train(submission: dict[str, Any]) -> None:
    ensure_packages(["pycolmap", "gsplat", "pytorch-msssim", "pillow"])
    import numpy as np
    import pycolmap
    import torch
    import torch.nn.functional as F

    _ensure_cuda_arch_env()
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
    sparse_dir = _locate_sparse_model(recon_dir)
    model = pycolmap.Reconstruction(str(sparse_dir))
    images_dir = INPUT_DIR / "capture"
    for img in model.images.values():
        _safe_image_path(images_dir, img.name)

    if any(not _is_pinhole_camera(c) for c in model.cameras.values()) and hasattr(pycolmap, "undistort_images"):
        und_dir = OUT_DIR / "undistorted"
        try:
            pycolmap.undistort_images(str(und_dir), str(sparse_dir), str(images_dir))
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

    frames = []
    for img in sorted(model.images.values(), key=lambda x: x.name):
        p = _safe_image_path(images_dir, img.name)
        if p is None:
            continue
        cam = model.cameras[img.camera_id]
        pil = Image.open(p).convert("RGB")
        w, h = pil.size
        fx, fy, cx, cy = camera_intrinsics(cam, w, h, strict_pinhole=False)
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

    ensure_packages(
        [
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
    )

    import pycolmap
    from PIL import Image

    _ensure_cuda_arch_env()

    splat_entry = next((f for f in submission.get("files", []) if f.get("role") == "splat"), None)
    if splat_entry is None:
        raise FileNotFoundError("Missing declared splat .ply input in submission")
    splat_root = (INPUT_DIR / "splat").resolve()
    input_ply = (splat_root / splat_entry["relativePath"]).resolve()
    if input_ply == splat_root or splat_root not in input_ply.parents or not input_ply.is_file():
        raise FileNotFoundError(f"Splat .ply file not found: {splat_entry['relativePath']!r}")

    emit({"kind": "loading", "phase": "refining", "subphase": "refine:load", "detail": f"Loading {splat_entry['relativePath']} directly into gsplat tensors"})
    cpu_params, sh_deg = _load_ply_to_cpu_params(input_ply)
    initial_count = int(cpu_params["means"].shape[0])

    sparse_dir = _locate_sparse_model(INPUT_DIR / "reconstruction")
    work_dir = OUT_DIR / "refine_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    colmap_model, images_dir = _undistort_colmap_to_pinhole(
        pycolmap, sparse_dir, INPUT_DIR / "capture", work_dir / "undistorted"
    )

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

    train_indices, holdout_indices = split_holdout_indices(len(frames), holdout_stride=8)
    train_frames = [frames[i] for i in train_indices]
    holdout_frames = [frames[i] for i in holdout_indices]

    if mode == "fill_angles":
        rounds_cands = build_fill_angles_trajectories(
            train_frames, target_cameras, rounds=(1.0 / 3.0, 2.0 / 3.0, 1.0)
        )
    else:
        rounds_cands = [
            build_repair_candidate_cameras(
                train_frames, surface_constraints=surface_constraints, max_candidates=24
            )
        ]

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

    def _on_distill_progress(info: dict[str, Any]) -> None:
        emit({
            "kind": "progress",
            "phase": "refining",
            "subphase": "refine:distill",
            "detail": (
                f"Round {info['roundIdx'] + 1}/{info['numRounds']} step "
                f"{info['currentStep']}/{info['totalSteps']} · loss {info['loss']:.4f}"
            ),
            "current": info["currentStep"],
            "total": info["totalSteps"],
            "training": {
                "backendName": f"gsplat-refine:{info['modelId']}",
                "currentStep": info["currentStep"],
                "totalSteps": info["totalSteps"],
                "activeSplatCount": info["activeSplatCount"],
                "maxSplatCount": info["maxSplatCount"],
                "stepsPerSecond": info["stepsPerSecond"],
                "elapsedSeconds": info["elapsedSeconds"],
                "loss": info["loss"],
            },
            "gpu": query_gpu(),
        })

    def _on_preview_splat(prev_path: Path, step: int) -> None:
        emit({
            "kind": "artifact",
            "phase": "refining",
            "detail": f"Refine preview splat at step {step}",
            "remoteArtifact": {"kind": "preview-splat", "label": prev_path.name, "remotePath": str(prev_path), "step": step},
        })

    def _on_preview_render(render_path: Path, step: int, cam_label: str) -> None:
        emit({
            "kind": "artifact",
            "phase": "refining",
            "detail": f"Refine preview render at step {step}",
            "remoteArtifact": {
                "kind": "preview-render",
                "label": render_path.name,
                "remotePath": str(render_path),
                "contentType": "image/jpeg",
                "step": step,
                "cameraName": cam_label,
            },
        })

    def _phase_a(ri: int, cands: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal working_res
        emit({"kind": "progress", "phase": "refining", "subphase": "refine:render", "detail": f"Round {ri + 1}/{num_rounds} Phase A: rendering {len(cands)} candidate views", "current": ri, "total": num_rounds, "gpu": query_gpu()})
        r_dir = work_dir / f"round_{ri}" / "render"
        r_dir.mkdir(parents=True, exist_ok=True)
        _reset_vram_peak()
        (rendered_items, round_voids), working_res = _run_with_oom_backoff(
            lambda res: cuda_phase_a_render(cpu_params, cands, sh_deg, r_dir, res, chunked_camera=False),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("render", o, n),
            fallback_fn=lambda res: cuda_phase_a_render(cpu_params, cands, sh_deg, r_dir, res, chunked_camera=True),
            on_fallback=lambda r: _warn_fallback("render", r),
        )
        void_fracs.extend(round_voids)
        _emit_vram_checkpoint(f"round_{ri}_render")
        return rendered_items

    def _phase_b(ri: int, rendered_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal working_res
        emit({"kind": "progress", "phase": "refining", "subphase": "refine:enhance", "detail": f"Round {ri + 1}/{num_rounds} Phase B: enhancing {len(rendered_items)} views with {model_id} (bf16)", "current": ri, "total": num_rounds, "gpu": query_gpu()})
        e_dir = work_dir / f"round_{ri}" / "enhanced"
        e_dir.mkdir(parents=True, exist_ok=True)
        _reset_vram_peak()
        enhanced_items, working_res = _run_with_oom_backoff(
            lambda res: cuda_phase_b_enhance(
                model_id, rendered_items, train_frames, e_dir, mode=mode, strength=strength, max_res=res, low_vram=False
            ),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("enhance", o, n),
            fallback_fn=lambda res: cuda_phase_b_enhance(
                model_id, rendered_items, train_frames, e_dir, mode=mode, strength=strength, max_res=res, low_vram=True
            ),
            on_fallback=lambda r: _warn_fallback("enhance", r),
        )
        _emit_vram_checkpoint(f"round_{ri}_enhance")
        return enhanced_items

    def _phase_c(ri: int, enhanced_items: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal cpu_params, working_res, global_step, real_step_cursor, enhanced_step_cursor
        round_steps = (total_steps - global_step) if ri == num_rounds - 1 else steps_per_round
        _reset_vram_peak()
        (updated_cpu, summary), working_res = _run_with_oom_backoff(
            lambda res: cuda_phase_c_distill(
                cpu_params=cpu_params,
                sh_degree=sh_deg,
                initial_splat_count=initial_count,
                train_frames=train_frames,
                enhanced_records=enhanced_items,
                round_idx=ri,
                num_rounds=num_rounds,
                round_steps=round_steps,
                global_step_start=global_step,
                total_distill_steps=total_steps,
                anchor_weight=anchor_weight,
                preview_interval=preview_interval,
                surface_constraints=surface_constraints,
                meters_per_unit=meters_per_unit,
                strength_plane_weight=plane_weight,
                model_id=model_id,
                max_res=res,
                t0=t0,
                active_region_fallback=False,
                real_step_start=real_step_cursor,
                enhanced_step_start=enhanced_step_cursor,
                preview_dir=OUT_DIR,
                on_progress=_on_distill_progress,
                on_preview_splat=_on_preview_splat,
                on_preview_render=_on_preview_render,
            ),
            initial_resolution=working_res,
            min_resolution=512,
            on_backoff=lambda o, n: _warn_backoff("distill", o, n),
            fallback_fn=lambda res: cuda_phase_c_distill(
                cpu_params=cpu_params,
                sh_degree=sh_deg,
                initial_splat_count=initial_count,
                train_frames=train_frames,
                enhanced_records=enhanced_items,
                round_idx=ri,
                num_rounds=num_rounds,
                round_steps=round_steps,
                global_step_start=global_step,
                total_distill_steps=total_steps,
                anchor_weight=anchor_weight,
                preview_interval=preview_interval,
                surface_constraints=surface_constraints,
                meters_per_unit=meters_per_unit,
                strength_plane_weight=plane_weight,
                model_id=model_id,
                max_res=res,
                t0=t0,
                active_region_fallback=True,
                real_step_start=real_step_cursor,
                enhanced_step_start=enhanced_step_cursor,
                preview_dir=OUT_DIR,
                on_progress=_on_distill_progress,
                on_preview_splat=_on_preview_splat,
                on_preview_render=_on_preview_render,
            ),
            on_fallback=lambda r: _warn_fallback("distill", r),
        )
        cpu_params = updated_cpu
        global_step += int(summary["steps"])
        real_step_cursor += int(summary["realSteps"])
        enhanced_step_cursor += int(summary["enhancedSteps"])
        _emit_vram_checkpoint(f"round_{ri}_distill")
        return summary

    execute_sequential_refine_rounds(
        rounds_candidates=rounds_cands,
        render_phase=_phase_a,
        enhance_phase=_phase_b,
        distill_phase=_phase_c,
        clear_cache=_clear_vram,
    )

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
