"""Shared CUDA/gsplat refine phase helpers used by both LocalCUDARunner and Colab remote_payload."""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from .preview import export_compact_gsplat_preview_ply
from .refine import (
    camera_center_from_w2c,
    clear_cuda_cache,
    compute_surface_obb_plane_loss,
    create_enhancer,
    select_distill_view_step,
)


def scaled_refine_dims(w: int, h: int, max_res: int) -> tuple[int, int, float]:
    """Scale `(w, h)` proportionally so `max(w, h) <= max_res` (minimum 16px per side)."""
    if max_res <= 0 or max(w, h) <= max_res:
        return w, h, 1.0
    scale = max_res / float(max(w, h))
    return max(16, int(round(w * scale))), max(16, int(round(h * scale))), scale


def load_frame_tensor_cuda(
    path: Path,
    target_w: int,
    target_h: int,
    *,
    device: str = "cuda",
) -> Any:
    """Stream a single RGB image from disk onto `device` as a `(1, H, W, 3)` float32 tensor in `[0, 1]`."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as pil:
        rgb = pil.convert("RGB")
        if rgb.size != (target_w, target_h):
            rgb = rgb.resize((target_w, target_h), Image.BILINEAR)
        arr = np.array(rgb, dtype=np.uint8)
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)[None] / 255.0


def make_gsplat_colors(params: dict[str, Any]) -> Any:
    """Concatenate SH0 and optional SHN bands for `gsplat.rasterization`."""
    import torch

    if params["shN"].shape[1] > 0:
        return torch.cat([params["sh0"], params["shN"]], dim=1)
    return params["sh0"]


def select_active_region_indices(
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


def rasterize_camera_chunked_splats(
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
            c_colors = make_gsplat_colors(c_gpu)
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


def cuda_eval_holdout(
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
            rw, rh, sc = scaled_refine_dims(hf["width"], hf["height"], effective_res)
            rgb_cpu, _ = rasterize_camera_chunked_splats(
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
        colors = make_gsplat_colors(gpu_p)
        quats_n = F.normalize(gpu_p["quats"], dim=-1)
        scales_e = torch.exp(gpu_p["scales"])
        opacs_s = torch.sigmoid(gpu_p["opacities"])
        for hf in frames_subset:
            rw, rh, sc = scaled_refine_dims(hf["width"], hf["height"], max_res)
            k_mat = torch.tensor(
                [[hf["fx"] * sc, 0.0, hf["cx"] * sc], [0.0, hf["fy"] * sc, hf["cy"] * sc], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=device,
            )
            w2c_t = torch.tensor(hf["worldToCamera"], dtype=torch.float32, device=device)
            gt = load_frame_tensor_cuda(hf["path"], rw, rh, device=device)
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


def cuda_phase_a_render(
    cpu_params: dict[str, Any],
    candidates: Sequence[dict[str, Any]],
    sh_degree: int,
    round_dir: Path,
    max_res: int,
    cancel_ev: threading.Event | None = None,
    *,
    chunked_camera: bool = False,
    device: str = "cuda",
    max_splats_per_chunk: int | None = None,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Standalone Phase A render helper; writes sequential integer-indexed files and leaks zero GPU tensors.

    In `chunked_camera=True` fallback mode, reduces render resolution (`max(256, max_res // 2)`) and
    streams depth-sorted frustum-culled splat chunks to GPU with front-to-back alpha compositing.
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
            if cancel_ev is not None and cancel_ev.is_set():
                break
            rw, rh, sc = scaled_refine_dims(cand["width"], cand["height"], effective_res)
            rgb_cpu, alp_cpu = rasterize_camera_chunked_splats(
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

    gpu_p = {k: v.to(device) for k, v in cpu_params.items()}
    with torch.no_grad():
        colors = make_gsplat_colors(gpu_p)
        quats_n = F.normalize(gpu_p["quats"], dim=-1)
        scales_e = torch.exp(gpu_p["scales"])
        opacs_s = torch.sigmoid(gpu_p["opacities"])
        for cand_idx, cand in enumerate(candidates):
            if cancel_ev is not None and cancel_ev.is_set():
                break
            rw, rh, sc = scaled_refine_dims(cand["width"], cand["height"], max_res)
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


def cuda_phase_b_enhance(
    model_id: str,
    rendered_records: Sequence[dict[str, Any]],
    train_frames: Sequence[dict[str, Any]],
    enh_dir: Path,
    *,
    mode: str = "repair_artifacts",
    strength: str,
    max_res: int,
    cancel_ev: threading.Event | None = None,
    low_vram: bool = False,
) -> list[dict[str, Any]]:
    """Standalone Phase B enhance helper; loads/unloads enhancer cleanly and writes sequential integer filenames."""
    import numpy as np
    from PIL import Image

    if not os.environ.get("HF_TOKEN"):
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

    enhancer = create_enhancer(model_id)
    try:
        try:
            enhancer.load(device="cuda", dtype="bfloat16", low_vram=low_vram)
        except TypeError:
            enhancer.load(device="cuda", dtype="bfloat16")
        enhanced: list[dict[str, Any]] = []
        for item_idx, item in enumerate(rendered_records):
            if cancel_ev is not None and cancel_ev.is_set():
                break
            cand_idx = int(item.get("candidateIndex", item_idx))
            ref_idx = int(item.get("nearestRefIndex", 0))
            ref_frame = train_frames[min(max(0, ref_idx), len(train_frames) - 1)]
            with Image.open(item["renderPath"]) as r_pil, Image.open(ref_frame["path"]) as ref_pil:
                r_rgb = r_pil.convert("RGB")
                ew, eh, _ = scaled_refine_dims(r_rgb.width, r_rgb.height, max_res)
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


def cuda_phase_c_distill(
    *,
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
    cancel_ev: threading.Event | None = None,
    active_region_fallback: bool = False,
    real_step_start: int = 0,
    enhanced_step_start: int = 0,
    preview_dir: Path | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    on_preview_splat: Callable[[Path, int], None] | None = None,
    on_preview_render: Callable[[Path, int, str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Standalone Phase C distill helper; returns only CPU tensors + plain metrics (zero GPU tensors survive)."""
    import torch
    import torch.nn.functional as F
    from gsplat import MCMCStrategy, rasterization
    from PIL import Image
    from pytorch_msssim import ssim

    active_indices = None
    if active_region_fallback:
        active_indices = select_active_region_indices(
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

    for local_step in range(round_steps):
        if cancel_ev is not None and cancel_ev.is_set():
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
            rw, rh, sc = scaled_refine_dims(fr["width"], fr["height"], max_res)
            gt = load_frame_tensor_cuda(fr["path"], rw, rh)
            fx, fy, cx, cy = fr["fx"] * sc, fr["fy"] * sc, fr["cx"] * sc, fr["cy"] * sc
            w2c_t = torch.tensor(fr["worldToCamera"], dtype=torch.float32, device="cuda")
            cam_label = fr["name"]
        else:
            cand = enhanced_records[view_idx]
            rw, rh, sc = scaled_refine_dims(cand["width"], cand["height"], max_res)
            gt = load_frame_tensor_cuda(cand["enhancedPath"], rw, rh)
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
            colors=make_gsplat_colors(params),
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

        if callable(on_progress) and (cur_global % 100 == 0 or local_step == round_steps - 1):
            elapsed = max(0.01, time.monotonic() - t0)
            on_progress(
                {
                    "roundIdx": round_idx,
                    "numRounds": num_rounds,
                    "currentStep": cur_global,
                    "totalSteps": total_distill_steps,
                    "activeSplatCount": int(params["means"].shape[0]),
                    "maxSplatCount": cap_max,
                    "stepsPerSecond": round(cur_global / elapsed, 2),
                    "elapsedSeconds": round(elapsed, 1),
                    "loss": round(last_loss, 4),
                    "modelId": model_id,
                }
            )

        if preview_dir is not None and cur_global % preview_interval == 0 and cur_global < total_distill_steps:
            if callable(on_preview_splat):
                prev_path = preview_dir / f"refine_preview_step_{cur_global:06d}.ply"
                export_compact_gsplat_preview_ply(
                    prev_path,
                    means=params["means"],
                    scales=params["scales"],
                    quats=params["quats"],
                    opacities=params["opacities"],
                    sh0=params["sh0"],
                    max_splats=100_000,
                )
                on_preview_splat(prev_path, cur_global)

            if callable(on_preview_render):
                render_path = preview_dir / f"refine_render_step_{cur_global:06d}.jpg"
                pil_out = Image.fromarray(
                    (renders[0].detach().clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
                )
                pil_out.thumbnail((960, 960))
                pil_out.save(render_path, quality=85)
                on_preview_render(render_path, cur_global, cam_label)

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
    )
