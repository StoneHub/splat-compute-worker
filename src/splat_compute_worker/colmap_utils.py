"""Shared COLMAP/GLOMAP archive, path-safety, feature-extraction, matching, and undistortion helpers."""

from __future__ import annotations

import sqlite3
import tarfile
from pathlib import Path
from typing import Any, Callable

from .protocol import redact_secrets


def safe_extract_tar(tar_path: Path, dest: Path) -> None:
    """Safely extract a reconstruction tar archive, rejecting traversal, symlinks, and oversized archives."""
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


def safe_image_path(root: Path, rel_name: str) -> Path | None:
    """Resolve a COLMAP image name strictly under `root`, returning None if absent."""
    resolved_root = root.resolve()
    candidate = (resolved_root / rel_name).resolve()
    if candidate == resolved_root or resolved_root not in candidate.parents:
        raise ValueError(f"COLMAP image path escapes capture root: {rel_name!r}")
    return candidate if candidate.is_file() else None


def locate_sparse_model(recon_dir: Path) -> Path:
    """Locate a COLMAP sparse model directory under `recon_dir`, safely extracting any `.tar` bundles first."""
    for tar_path in recon_dir.rglob("*.tar"):
        safe_extract_tar(tar_path, recon_dir / "_extracted")
    for marker in ("cameras.bin", "cameras.txt"):
        found = next(recon_dir.rglob(marker), None)
        if found is not None:
            return found.parent
    raise FileNotFoundError(f"No COLMAP sparse model found under {recon_dir}")


def is_pinhole_camera(cam: Any) -> bool:
    """Return True iff `cam.model` is already a distortion-free PINHOLE or SIMPLE_PINHOLE model."""
    model_name = str(cam.model).split(".")[-1].upper()
    return model_name in ("PINHOLE", "SIMPLE_PINHOLE")


def undistort_colmap_to_pinhole(
    pycolmap: Any,
    sparse_dir: Path,
    images_dir: Path,
    undistort_dir: Path,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[Any, Path]:
    """Load COLMAP sparse model and undistort radial/opencv cameras to PINHOLE, failing clearly if impossible."""
    model = pycolmap.Reconstruction(str(sparse_dir))
    for img in model.images.values():
        safe_image_path(images_dir, img.name)

    distorted = sorted({str(c.model) for c in model.cameras.values() if not is_pinhole_camera(c)})
    if not distorted:
        return model, images_dir

    if not hasattr(pycolmap, "undistort_images"):
        raise RuntimeError(
            f"PINHOLE cameras are required, but reconstruction uses distorted model(s) {distorted} "
            "and pycolmap.undistort_images is unavailable"
        )

    undistort_dir.mkdir(parents=True, exist_ok=True)
    try:
        pycolmap.undistort_images(str(undistort_dir), str(sparse_dir), str(images_dir))
    except Exception as exc:
        raise RuntimeError(
            f"Camera undistortion failed for distorted model(s) {distorted}: {redact_secrets(str(exc))}"
        ) from exc

    und_cam = next(undistort_dir.rglob("cameras.bin"), None) or next(
        undistort_dir.rglob("cameras.txt"), None
    )
    und_images_dir = undistort_dir / "images"
    if und_cam is None or not und_images_dir.is_dir():
        raise RuntimeError(
            f"Camera undistortion for {distorted} did not produce a PINHOLE reconstruction and undistorted images"
        )
    und_model = pycolmap.Reconstruction(str(und_cam.parent))
    if und_model.num_reg_images() <= 0:
        raise RuntimeError(f"Camera undistortion for {distorted} produced 0 registered images")
    remaining = sorted(
        {str(c.model) for c in und_model.cameras.values() if not is_pinhole_camera(c)}
    )
    if remaining:
        raise RuntimeError(f"Camera undistortion left non-pinhole camera model(s): {remaining}")
    if callable(on_progress):
        on_progress(f"Undistorted cameras ({', '.join(distorted)}) to PINHOLE")
    return und_model, und_images_dir


def camera_intrinsics(
    cam: Any,
    width: int,
    height: int,
    *,
    strict_pinhole: bool = False,
) -> tuple[float, float, float, float]:
    """Extract `(fx, fy, cx, cy)` from a COLMAP camera, optionally enforcing PINHOLE-only."""
    p = list(cam.params)
    model_name = str(cam.model).split(".")[-1].upper()
    if strict_pinhole and model_name not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(
            f"Distorted camera model {cam.model!r} must be undistorted to PINHOLE before rasterization"
        )
    if model_name == "SIMPLE_PINHOLE" or (
        not strict_pinhole and ("SIMPLE_RADIAL" in model_name or "RADIAL" in model_name)
    ):
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    if len(p) >= 4:
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    return float(max(width, height)), float(max(width, height)), width / 2.0, height / 2.0


def extract_features_compat(
    pycolmap: Any,
    db_path: Any,
    image_path: Any,
    *,
    camera_mode: Any,
    camera_model: str,
    device: Any = None,
) -> Any:
    """Call pycolmap.extract_features across 4.x versions.

    pycolmap 4.2.x removed the direct `camera_model` kwarg; the camera model must go
    through `ImageReaderOptions`, which older 4.x releases also accept.
    """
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


def run_two_stage_exhaustive_matching(
    pycolmap: Any,
    db_path: Path,
    *,
    use_gpu: bool = True,
    device: Any = None,
    min_raw_matches: int = 30,
    max_ransac_trials: int = 2000,
) -> None:
    """Split GPU SIFT matching from CPU RANSAC verification to prevent CPU starvation."""
    has_cuda = bool(getattr(pycolmap, "has_cuda", False)) and use_gpu
    if device is None and has_cuda and hasattr(pycolmap, "Device"):
        device = pycolmap.Device.cuda

    if has_cuda and hasattr(pycolmap, "verify_matches") and hasattr(pycolmap, "FeatureMatchingOptions"):
        match_opts = pycolmap.FeatureMatchingOptions()
        if hasattr(match_opts, "skip_geometric_verification"):
            match_opts.skip_geometric_verification = True
        kwargs: dict[str, Any] = {"matching_options": match_opts}
        if device is not None:
            kwargs["device"] = device
        pycolmap.match_exhaustive(str(db_path), **kwargs)

        pairs_path = db_path.parent / "verified_candidate_pairs.txt"
        con = sqlite3.connect(str(db_path))
        try:
            id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
            rows = con.execute("SELECT pair_id FROM matches WHERE rows >= ?", (min_raw_matches,)).fetchall()
        finally:
            con.close()

        lines: list[str] = []
        for (pair_id,) in rows:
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
