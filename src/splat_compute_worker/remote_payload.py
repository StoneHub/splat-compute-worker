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
    missing = []
    for mod, pkg in [(p.split("==")[0].replace("-", "_"), p) for p in pkgs]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        emit({"kind": "loading", "phase": "loading", "detail": f"Installing {', '.join(missing)}"})
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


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

    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {idx.shape[0]}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        handle.write(header)
        handle.write(packed.tobytes())
    tmp.replace(path)


def run_reconstruct(submission: dict[str, Any]) -> None:
    ensure_packages(["pycolmap-cuda12"])
    import sqlite3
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
    pycolmap.extract_features(
        str(db_path),
        str(images_dir),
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
    from gsplat import MCMCStrategy, export_splats, rasterization
    from PIL import Image
    from pytorch_msssim import ssim

    cfg = submission["trainingConfig"]
    iters = int(cfg.get("iterations", 10_000))
    cap = int(cfg.get("maxSplats", 3_000_000))
    preview_interval = max(250, int(cfg.get("previewIntervalSteps", 1000)))
    preview_max_splats = int(cfg.get("previewMaxSplats", 100_000))

    recon_dir = INPUT_DIR / "reconstruction"
    for tar_path in recon_dir.rglob("*.tar"):
        with tarfile.open(tar_path, "r:*") as tar:
            tar.extractall(recon_dir / "_extracted")
    cam_file = next(recon_dir.rglob("cameras.bin"), None) or next(recon_dir.rglob("cameras.txt"), None)
    if cam_file is None:
        raise FileNotFoundError("Missing COLMAP sparse model in reconstruction inputs")

    model = pycolmap.Reconstruction(str(cam_file.parent))
    images_dir = INPUT_DIR / "capture"
    frames = []
    for img in sorted(model.images.values(), key=lambda x: x.name):
        p = images_dir / img.name
        if not p.is_file():
            continue
        cam = model.cameras[img.camera_id]
        pil = Image.open(p).convert("RGB")
        w, h = pil.size
        arr = torch.from_numpy(np.array(pil, dtype=np.uint8)).cuda()
        cp = list(cam.params)
        fx = float(cp[0])
        fy = float(cp[1] if len(cp) >= 4 and "SIMPLE" not in str(cam.model).upper() else cp[0])
        cx = float(cp[2] if len(cp) >= 4 and "SIMPLE" not in str(cam.model).upper() else cp[1])
        cy = float(cp[3] if len(cp) >= 4 and "SIMPLE" not in str(cam.model).upper() else cp[2])
        K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device="cuda")
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        w2c = torch.eye(4, dtype=torch.float32, device="cuda")
        w2c[:3, :3] = torch.from_numpy(pose.rotation.matrix()).float()
        w2c[:3, 3] = torch.from_numpy(pose.translation).float()
        frames.append({"name": img.name, "img": arr, "K": K, "w2c": w2c, "w": w, "h": h})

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
            emit({
                "kind": "progress",
                "phase": "training",
                "subphase": "gsplat",
                "detail": f"Step {step + 1} / {iters} · loss {float(loss):.4f}",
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
                },
                "gpu": query_gpu(),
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
