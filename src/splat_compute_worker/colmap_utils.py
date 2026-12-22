"""Shared COLMAP/GLOMAP archive, path-safety, feature-extraction, matching, and undistortion helpers."""

from __future__ import annotations

import sqlite3
import tarfile
from pathlib import Path
from typing import Any, Callable, Sequence

from .protocol import (
    normalize_camera_model_name,
    redact_secrets,
    safe_resolve_under,
    validate_relative_path,
)

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})

# Standard COLMAP SQLite camera model enum IDs (fallback when pycolmap.CameraModelId is absent).
_COLMAP_CAMERA_MODEL_IDS: dict[str, int] = {
    "SIMPLE_PINHOLE": 0,
    "PINHOLE": 1,
    "SIMPLE_RADIAL": 2,
    "RADIAL": 3,
    "OPENCV": 4,
    "OPENCV_FISHEYE": 5,
    "FULL_OPENCV": 6,
    "FOV": 7,
    "SIMPLE_RADIAL_FISHEYE": 8,
    "RADIAL_FISHEYE": 9,
    "THIN_PRISM_FISHEYE": 10,
    "RAD_TAN_THIN_PRISM_FISHEYE": 11,
}


def list_capture_images(images_dir: Path) -> list[str]:
    """List sorted POSIX relative image paths under `images_dir`, skipping symlinks."""
    if not images_dir.is_dir():
        return []
    root = images_dir.resolve()
    names: list[str] = []
    for p in images_dir.rglob("*"):
        if p.is_symlink() or not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        resolved = p.resolve()
        if resolved == root or root not in resolved.parents:
            continue
        names.append(resolved.relative_to(root).as_posix())
    return sorted(names)


def image_group_name(relative_path: str) -> str:
    """Return the top-level folder prefix for a capture image, or 'default' if flat."""
    normalized = relative_path.replace("\\", "/").lstrip("./")
    if "/" in normalized:
        return normalized.split("/", 1)[0]
    return "default"


def resolve_camera_grouping(cfg: dict[str, Any]) -> str:
    """Resolve effective cameraGrouping ('single' | 'auto' | 'per_folder') with legacy fallback."""
    explicit = cfg.get("cameraGrouping")
    if explicit is not None:
        return str(explicit).strip().lower()
    return "single" if bool(cfg.get("singleCamera", True)) else "auto"


def resolve_camera_models_by_group(
    cfg: dict[str, Any], image_names: Sequence[str]
) -> tuple[dict[str, str], bool]:
    """Map each image group to its normalized camera model and report whether models are heterogeneous."""
    default_model = normalize_camera_model_name(str(cfg.get("cameraModel", "SIMPLE_RADIAL")))
    raw_map = cfg.get("cameraModelsByGroup") or {}
    explicit_map = {
        str(k): normalize_camera_model_name(str(v), f"cameraModelsByGroup[{str(k)!r}]")
        for k, v in raw_map.items()
    }
    groups = sorted({image_group_name(name) for name in image_names})
    if not groups:
        group_to_model = dict(explicit_map)
    else:
        group_to_model = {g: explicit_map.get(g, default_model) for g in groups}
    is_heterogeneous = bool(explicit_map) and len(set(group_to_model.values())) > 1
    return group_to_model, is_heterogeneous


def build_undistort_camera_options(pycolmap: Any, *, max_image_size: int = 0) -> Any | None:
    """Build pycolmap.UndistortCameraOptions with ultrawide-safe guards when supported."""
    opt_cls = getattr(pycolmap, "UndistortCameraOptions", None)
    if opt_cls is None:
        return None
    opts = opt_cls()
    if hasattr(opts, "blank_pixels"):
        opts.blank_pixels = 0.0
    if hasattr(opts, "min_scale"):
        opts.min_scale = 0.2
    if hasattr(opts, "max_scale"):
        opts.max_scale = 1.0
    if hasattr(opts, "max_image_size"):
        opts.max_image_size = int(max_image_size) if max_image_size and max_image_size > 0 else -1
    if hasattr(opts, "max_cam_point_norm"):
        opts.max_cam_point_norm = 2.0
    return opts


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
    max_image_size: int = 0,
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
    undistort_kwargs: dict[str, Any] = {}
    undistort_opts = build_undistort_camera_options(pycolmap, max_image_size=max_image_size)
    if undistort_opts is not None:
        undistort_kwargs["undistort_options"] = undistort_opts
    try:
        pycolmap.undistort_images(str(undistort_dir), str(sparse_dir), str(images_dir), **undistort_kwargs)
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
    image_names: Sequence[str] | None = None,
    device: Any = None,
) -> Any:
    """Call pycolmap.extract_features across 4.x versions.

    pycolmap 4.2.x removed the direct `camera_model` kwarg; the camera model must go
    through `ImageReaderOptions`, which older 4.x releases also accept.
    """
    normalized_model = normalize_camera_model_name(str(camera_model or "OPENCV"))
    kwargs: dict[str, Any] = {}
    if image_names is not None:
        kwargs["image_names"] = list(image_names)
    if device is not None:
        kwargs["device"] = device
    return pycolmap.extract_features(
        str(db_path),
        str(image_path),
        camera_mode=camera_mode,
        reader_options=pycolmap.ImageReaderOptions(camera_model=normalized_model),
        **kwargs,
    )


def _camera_model_id_for_name(pycolmap: Any, model_name: str) -> int | None:
    enum_cls = getattr(pycolmap, "CameraModelId", None)
    if enum_cls is not None and hasattr(enum_cls, model_name):
        try:
            return int(getattr(enum_cls, model_name))
        except (TypeError, ValueError):
            pass
    return _COLMAP_CAMERA_MODEL_IDS.get(model_name)


def verify_database_camera_models(
    pycolmap: Any,
    db_path: Path,
    group_to_model: dict[str, str],
    image_names: Sequence[str],
) -> None:
    """Verify every extracted image in a COLMAP SQLite database got its group's camera ID and model."""
    if not db_path.is_file():
        return
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return
    try:
        tables = {
            row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if not {"images", "cameras"} <= tables:
            return
        rows = con.execute(
            "SELECT i.name, i.camera_id, c.model FROM images i JOIN cameras c ON i.camera_id = c.camera_id"
        ).fetchall()
    finally:
        con.close()

    by_name = {str(name): (int(cam_id), int(model_id)) for name, cam_id, model_id in rows}
    group_cam_ids: dict[str, set[int]] = {}
    cam_id_to_group: dict[int, str] = {}

    for rel_name in image_names:
        group = image_group_name(rel_name)
        expected_model_name = group_to_model.get(group)
        if rel_name not in by_name:
            raise RuntimeError(
                f"Feature extraction database missing image {rel_name!r} (group {group!r})"
            )
        cam_id, actual_model_id = by_name[rel_name]
        if expected_model_name is not None:
            expected_model_id = _camera_model_id_for_name(pycolmap, expected_model_name)
            if expected_model_id is not None and actual_model_id != expected_model_id:
                raise RuntimeError(
                    f"Image {rel_name!r} (group {group!r}) got camera model ID {actual_model_id}, "
                    f"expected {expected_model_id} ({expected_model_name})"
                )
        group_cam_ids.setdefault(group, set()).add(cam_id)
        prev_group = cam_id_to_group.get(cam_id)
        if prev_group is not None and prev_group != group:
            raise RuntimeError(
                f"Camera ID {cam_id} was unexpectedly shared between groups {prev_group!r} and {group!r}"
            )
        cam_id_to_group[cam_id] = group

    for group, cam_ids in group_cam_ids.items():
        if len(cam_ids) > 1:
            raise RuntimeError(
                f"Camera group {group!r} received multiple camera IDs {sorted(cam_ids)}; expected 1"
            )


def extract_features_grouped(
    pycolmap: Any,
    db_path: Path,
    images_dir: Path,
    cfg: dict[str, Any],
    *,
    image_names: Sequence[str] | None = None,
    device: Any = None,
) -> dict[str, str]:
    """Run single, auto, homogeneous per_folder, or heterogeneous per-group feature extraction."""
    all_images = list(image_names) if image_names is not None else list_capture_images(images_dir)
    grouping = resolve_camera_grouping(cfg)
    group_to_model, is_heterogeneous = resolve_camera_models_by_group(cfg, all_images)
    default_model = normalize_camera_model_name(str(cfg.get("cameraModel", "SIMPLE_RADIAL")))

    if is_heterogeneous:
        grouped_files: dict[str, list[str]] = {}
        for rel_name in all_images:
            grouped_files.setdefault(image_group_name(rel_name), []).append(rel_name)
        for group_name in sorted(grouped_files):
            group_files = sorted(grouped_files[group_name])
            group_model = group_to_model[group_name]
            extract_features_compat(
                pycolmap,
                db_path,
                images_dir,
                camera_mode=pycolmap.CameraMode.SINGLE,
                camera_model=group_model,
                image_names=group_files,
                device=device,
            )
        verify_database_camera_models(pycolmap, db_path, group_to_model, all_images)
        return group_to_model

    if grouping == "per_folder":
        camera_mode = pycolmap.CameraMode.PER_FOLDER
    elif grouping == "single":
        camera_mode = pycolmap.CameraMode.SINGLE
    else:
        camera_mode = pycolmap.CameraMode.AUTO

    homog_model = (
        next(iter(set(group_to_model.values())))
        if cfg.get("cameraModelsByGroup") and group_to_model
        else default_model
    )
    extract_features_compat(
        pycolmap,
        db_path,
        images_dir,
        camera_mode=camera_mode,
        camera_model=homog_model,
        device=device,
    )
    return {g: homog_model for g in group_to_model}


def resolve_match_pairs_file(
    submission: dict[str, Any], inputs_root: Path, images_dir: Path
) -> tuple[Path, int]:
    """Validate and resolve a declared custom match-pairs file and verify all referenced images exist."""
    cfg = submission.get("reconstructionConfig") or {}
    raw_rel = cfg.get("matchPairsPath")
    if not raw_rel:
        raise ValueError("reconstructionConfig.matchPairsPath is required for custom pairs matching")
    rel_path = validate_relative_path(str(raw_rel))

    files = submission.get("files") or []
    role_match: str | None = None
    for preferred_role in ("reconstruction", "capture"):
        if any(
            f.get("role") == preferred_role and f.get("relativePath") == rel_path
            for f in files
        ):
            role_match = preferred_role
            break
    if role_match is None:
        raise ValueError(
            f"Declared matchPairsPath {rel_path!r} not found under role 'reconstruction' or 'capture'"
        )

    role_dir = safe_resolve_under(inputs_root, role_match, trusted_root=inputs_root)
    pairs_path = safe_resolve_under(role_dir, rel_path, trusted_root=inputs_root)
    if not pairs_path.is_file():
        raise FileNotFoundError(f"Match-pairs file missing on disk: {role_match}/{rel_path}")

    pair_count = 0
    for line_no, raw_line in enumerate(pairs_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(
                f"Invalid match-pairs entry at line {line_no} of {rel_path!r}: expected 2 image paths"
            )
        for img_name in parts:
            norm_img = validate_relative_path(img_name)
            resolved_img = safe_image_path(images_dir, norm_img)
            if resolved_img is None:
                raise ValueError(
                    f"Match-pairs entry at line {line_no} references missing image: {img_name!r}"
                )
        pair_count += 1

    if pair_count == 0:
        raise ValueError(f"Match-pairs file {rel_path!r} contains 0 image pairs")
    return pairs_path, pair_count


def run_custom_pairs_matching(
    pycolmap: Any,
    db_path: Path,
    pairs_path: Path,
    *,
    use_gpu: bool = True,
    device: Any = None,
) -> None:
    """Run COLMAP custom pair matching across pycolmap 4.x (`match_image_pairs`) and legacy (`match_pairs`)."""
    has_cuda = bool(getattr(pycolmap, "has_cuda", False)) and use_gpu
    if device is None and has_cuda and hasattr(pycolmap, "Device"):
        device = pycolmap.Device.cuda

    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device

    if hasattr(pycolmap, "match_image_pairs") and hasattr(pycolmap, "ImportedPairingOptions"):
        pairing_opts = pycolmap.ImportedPairingOptions()
        pairing_opts.match_list_path = str(pairs_path)
        pycolmap.match_image_pairs(str(db_path), pairing_options=pairing_opts, **kwargs)
        return
    if hasattr(pycolmap, "match_pairs"):
        pycolmap.match_pairs(str(db_path), str(pairs_path), **kwargs)
        return
    raise RuntimeError(
        "Custom pairs matching requires pycolmap.match_image_pairs or pycolmap.match_pairs, "
        "neither of which is available"
    )


def compute_camera_group_stats(
    model: Any,
    image_names: Sequence[str],
    group_models: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Compute per-group total and registered image counts so dropped lenses are never hidden."""
    totals: dict[str, int] = {}
    registered: dict[str, int] = {}
    observed_models: dict[str, str] = {}

    for rel_name in image_names:
        group = image_group_name(rel_name)
        totals[group] = totals.get(group, 0) + 1
        registered.setdefault(group, 0)

    images_map = getattr(model, "images", None)
    images_iter = images_map.values() if images_map is not None and hasattr(images_map, "values") else []
    cameras = getattr(model, "cameras", None)
    for img in images_iter:
        has_pose_attr = getattr(img, "has_pose", True)
        is_reg = bool(has_pose_attr()) if callable(has_pose_attr) else bool(has_pose_attr)
        if not is_reg:
            continue
        group = image_group_name(str(img.name))
        totals.setdefault(group, 0)
        registered[group] = registered.get(group, 0) + 1
        cam_id = getattr(img, "camera_id", None)
        cam = None
        if cameras is not None and cam_id is not None:
            if hasattr(cameras, "get"):
                cam = cameras.get(cam_id)
            else:
                try:
                    if cam_id in cameras:
                        cam = cameras[cam_id]
                except Exception:
                    cam = None
        if cam is not None and group not in observed_models:
            observed_models[group] = str(cam.model).split(".")[-1].upper()

    stats: list[dict[str, Any]] = []
    for group in sorted(totals):
        model_name = observed_models.get(group) or (group_models or {}).get(group)
        stats.append(
            {
                "group": group,
                "totalImages": totals[group],
                "registeredImages": registered.get(group, 0),
                "cameraModel": model_name,
            }
        )
    return stats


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
