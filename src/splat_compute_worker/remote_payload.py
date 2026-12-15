"""Self-contained script executed inside a Google Colab GPU VM by ColabBridgeRunner.

Reads `/content/job_inputs/submission.json`, installs missing packages (`pycolmap`, `gsplat`,
`pytorch-msssim`), runs reconstruction (GLOMAP/COLMAP) or training (`gsplat`), writes structured
events to `/content/job_out/events.jsonl`, emits compact SH0 preview PLYs + rendered JPEGs,
and touches `/content/job_out/DONE` when finished.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVENTS_PATH = Path("/content/job_out/events.jsonl")
OUT_DIR = Path("/content/job_out")
INPUT_DIR = Path("/content/job_inputs")
DONE_PATH = OUT_DIR / "DONE"
SH_C0 = 0.28209479177387814


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def emit(event: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    event.setdefault("occurredAt", now_iso())
    with EVENTS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, separators=(",", ":")) + "\n")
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


def ensure_packages(pkgs: list[str]) -> None:
    # Distribution name -> importable module name for the packages we install on Colab.
    import_names = {"pycolmap-cuda12": "pycolmap", "pillow": "PIL", "pytorch-msssim": "pytorch_msssim"}
    missing = []
    for pkg in pkgs:
        base = pkg.split("==")[0]
        mod = import_names.get(base.lower(), base.replace("-", "_"))
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        emit({"kind": "loading", "phase": "loading", "detail": f"Installing {', '.join(missing)}"})
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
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
            emit({"kind": "warning", "phase": "training", "detail": f"Undistortion failed ({exc}); training with original cameras"})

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


def main() -> None:
    try:
        sub = json.loads((INPUT_DIR / "submission.json").read_text(encoding="utf-8"))
        if sub["stage"] == "reconstruct":
            run_reconstruct(sub)
        else:
            run_train(sub)
    except Exception as exc:
        emit({"kind": "failed", "phase": "failed", "detail": str(exc)})
        raise
    finally:
        DONE_PATH.write_text("1", encoding="utf-8")


if __name__ == "__main__":
    main()
