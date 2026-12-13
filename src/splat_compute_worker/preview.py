"""Lightweight live preview builders: SH0 compact preview PLYs and sparse-point PLYs.

Standard 3DGS PLY files with degree-3 SH carry 59 float32 properties (236 bytes/splat),
so 3M splats weigh ~708 MB. For interactive live training previews over HTTP/SSE, we emit
an SH0-only (DC color) binary little-endian PLY containing only the top-K highest-opacity
splats: 14 float32 properties (56 bytes/splat), so 100,000 splats weigh ~5.6 MB (over
125x smaller) while remaining 100% compatible with MetalSplatter / FastSplatPLYLoader.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Iterable, Sequence

SH_C0 = 0.28209479177387814

SH0_PLY_HEADER_TEMPLATE = """ply
format binary_little_endian 1.0
element vertex {count}
property float x
property float y
property float z
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
end_header
"""

_SH0_STRUCT = struct.Struct("<14f")


def rgb_to_sh0(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Convert normalized [0, 1] RGB to 3DGS SH0 DC coefficients."""
    return (
        (r - 0.5) / SH_C0,
        (g - 0.5) / SH_C0,
        (b - 0.5) / SH_C0,
    )


def write_sh0_preview_ply(
    output_path: Path,
    vertices: Sequence[tuple[float, ...]],
) -> int:
    """Write a binary little-endian SH0 3DGS PLY directly without heavy dependencies.

    Each vertex tuple must have 14 floats:
      (x, y, z, f_dc_0, f_dc_1, f_dc_2, opacity_logit, sx, sy, sz, rw, rx, ry, rz)
    Returns vertex count written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = SH0_PLY_HEADER_TEMPLATE.format(count=len(vertices)).encode("ascii")
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        handle.write(header)
        pack = _SH0_STRUCT.pack
        for row in vertices:
            handle.write(pack(*row))
    tmp_path.replace(output_path)
    return len(vertices)


def write_sparse_points_as_splat_ply(
    output_path: Path,
    points_xyz_rgb: Iterable[tuple[float, float, float, int, int, int]],
    point_scale_log: float | None = None,
    max_points: int = 120_000,
) -> int:
    """Convert COLMAP/GLOMAP sparse (x, y, z, r, g, b) points into a MetalSplatter-ready SH0 PLY."""
    pts = list(points_xyz_rgb)
    if not pts:
        return write_sh0_preview_ply(output_path, [])

    if len(pts) > max_points:
        stride = max(1, len(pts) // max_points)
        pts = pts[::stride][:max_points]

    if point_scale_log is None:
        # Derive a sensible isotropic splat radius from bounding box extent.
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        diag = math.sqrt(
            (max(xs) - min(xs)) ** 2
            + (max(ys) - min(ys)) ** 2
            + (max(zs) - min(zs)) ** 2
        )
        radius = max(1e-4, diag * 0.0028)
        point_scale_log = math.log(radius)

    opacity_logit = 2.2  # sigmoid(2.2) ~= 0.90
    rows: list[tuple[float, ...]] = []
    for x, y, z, r, g, b in pts:
        dc0, dc1, dc2 = rgb_to_sh0(r / 255.0, g / 255.0, b / 255.0)
        rows.append(
            (
                float(x),
                float(y),
                float(z),
                dc0,
                dc1,
                dc2,
                opacity_logit,
                point_scale_log,
                point_scale_log,
                point_scale_log,
                1.0,
                0.0,
                0.0,
                0.0,
            )
        )
    return write_sh0_preview_ply(output_path, rows)


def export_compact_gsplat_preview_ply(
    output_path: Path,
    means: "Any",
    scales: "Any",
    quats: "Any",
    opacities: "Any",
    sh0: "Any",
    max_splats: int = 100_000,
    min_opacity_logit: float = -3.0,
) -> int:
    """Fast vectorized numpy/torch exporter for live training preview PLYs (~2-6 MB)."""
    import numpy as np

    def _to_np(arr: "Any") -> np.ndarray:
        if hasattr(arr, "detach"):
            arr = arr.detach().cpu().numpy()
        return np.asarray(arr, dtype=np.float32)

    m = _to_np(means)
    s = _to_np(scales)
    q = _to_np(quats)
    op = _to_np(opacities).reshape(-1)
    dc = _to_np(sh0).reshape(-1, 3)

    n = m.shape[0]
    if n == 0:
        return write_sh0_preview_ply(output_path, [])

    keep = op >= min_opacity_logit
    if np.count_nonzero(keep) >= 16:
        idx = np.nonzero(keep)[0]
    else:
        idx = np.arange(n)

    if idx.shape[0] > max_splats:
        # Pick top-K by opacity for clean visual structure.
        sub_op = op[idx]
        topk = np.argpartition(sub_op, -max_splats)[-max_splats:]
        idx = idx[topk]

    q_sel = q[idx]
    q_norm = np.linalg.norm(q_sel, axis=1, keepdims=True)
    q_sel = q_sel / np.clip(q_norm, 1e-8, None)

    packed = np.empty((idx.shape[0], 14), dtype="<f4")
    packed[:, 0:3] = m[idx]
    packed[:, 3:6] = dc[idx]
    packed[:, 6] = op[idx]
    packed[:, 7:10] = s[idx]
    packed[:, 10:14] = q_sel

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = SH0_PLY_HEADER_TEMPLATE.format(count=idx.shape[0]).encode("ascii")
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("wb") as handle:
        handle.write(header)
        handle.write(packed.tobytes())
    tmp_path.replace(output_path)
    return int(idx.shape[0])
