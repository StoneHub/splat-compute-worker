#!/usr/bin/env python3
"""Build a multi-arch AOT CUDA wheel of gsplat inside a Google Colab GPU VM.

Run this on a Colab runtime (e.g. via `colab exec -s <sess> -f scripts/build_colab_gsplat_wheel.py`)
whenever Colab bumps its Python, PyTorch, or CUDA version, then upload the produced `.whl` and
`wheel_manifest.json` to a GitHub Release on `SplatsFactory/splat-compute-worker` and add the entry to
`PREBUILT_GSPLAT_WHEELS` in `src/splat_compute_worker/remote_payload.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME

GSPLAT_VERSION = os.environ.get("GSPLAT_VERSION", "1.5.3").strip() or "1.5.3"
CUDA_ARCH_LIST = os.environ.get("SPLAT_WHEEL_CUDA_ARCH_LIST", "7.5;8.0;8.9+PTX").strip()
OUT_DIR = Path(os.environ.get("SPLAT_WHEEL_OUT_DIR", "/content/wheelhouse"))
SRC_DIR = Path(os.environ.get("SPLAT_WHEEL_SRC_DIR", "/content/gsplat-src"))


def main() -> int:
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    shutil.rmtree(SRC_DIR, ignore_errors=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    torch_ver = torch.__version__
    cuda_ver = torch.version.cuda or "unknown"
    print(f"ENV python={sys.version.split()[0]} torch={torch_ver} cuda={cuda_ver} arch={platform.machine()}", flush=True)
    print(f"Building gsplat=={GSPLAT_VERSION} AOT wheel for TORCH_CUDA_ARCH_LIST={CUDA_ARCH_LIST}", flush=True)

    subprocess.check_call(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            f"v{GSPLAT_VERSION}",
            "--recursive",
            "https://github.com/nerfstudio-project/gsplat.git",
            str(SRC_DIR),
        ]
    )

    # Patch v1.5.3 setup.py for CUDA 13.0 + PyTorch >=2.11 (C++20 required + CCCL include dir).
    setup_py = SRC_DIR / "setup.py"
    src_text = setup_py.read_text(encoding="utf-8")
    src_text = src_text.replace('"-std=c++17"', '"-std=c++20"')
    src_text = src_text.replace(
        'extra_compile_args = {"cxx": ["-O3"]}',
        'extra_compile_args = {"cxx": ["-O3", "-std=c++20"]}',
    )
    cccl_dirs: list[str] = []
    if CUDA_HOME and os.path.isdir(os.path.join(CUDA_HOME, "targets")):
        for arch in os.listdir(os.path.join(CUDA_HOME, "targets")):
            for sub in ("include", os.path.join("include", "cccl")):
                cand = os.path.join(CUDA_HOME, "targets", arch, sub)
                if os.path.isdir(cand):
                    cccl_dirs.append(cand)
    if cccl_dirs:
        src_text = src_text.replace(
            'include_dirs = [glm_path, osp.join(current_dir, "gsplat", "cuda", "include")]',
            f'include_dirs = [glm_path, osp.join(current_dir, "gsplat", "cuda", "include")] + {cccl_dirs!r}',
        )
    setup_py.write_text(src_text, encoding="utf-8")

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ninja", "wheel", "setuptools"])

    env = dict(os.environ)
    env["BUILD_NO_CUDA"] = "0"
    env["TORCH_CUDA_ARCH_LIST"] = CUDA_ARCH_LIST
    env["MAX_JOBS"] = str(max(1, min(4, os.cpu_count() or 2)))

    t0 = time.monotonic()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--wheel-dir",
            str(OUT_DIR),
            str(SRC_DIR),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    build_seconds = round(time.monotonic() - t0, 1)
    if proc.returncode != 0:
        lines = proc.stdout.splitlines()
        err_lines = [ln for ln in lines if re.search(r"error:|FAILED:|fatal error|killed", ln, re.IGNORECASE)]
        print("\n".join(err_lines[:60] or lines[-60:]), flush=True)
        return proc.returncode

    wheels = sorted(OUT_DIR.glob("gsplat-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected 1 built wheel, found {wheels}")
    whl = wheels[0]

    # Verify clean zero-JIT import and GPU rasterization forward+backward.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "gsplat"], check=False)
    shutil.rmtree(Path.home() / ".cache" / "torch_extensions", ignore_errors=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", str(whl)])

    verify_code = """
import time, torch
t0 = time.monotonic()
from gsplat.cuda._backend import _C
from gsplat import rasterization
t_imp = time.monotonic() - t0
assert _C is not None and "torch_extensions" not in (getattr(_C, "__file__", "") or "")
means = torch.tensor([[0.0, 0.0, 3.0]], device="cuda", requires_grad=True)
quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda", requires_grad=True)
scales = torch.tensor([[0.2, 0.2, 0.2]], device="cuda", requires_grad=True)
opacs = torch.tensor([0.9], device="cuda", requires_grad=True)
colors = torch.tensor([[0.8, 0.4, 0.2]], device="cuda", requires_grad=True)
viewmats = torch.eye(4, device="cuda")[None]
Ks = torch.tensor([[[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]]], device="cuda")
ren, _, _ = rasterization(means, quats, scales, opacs, colors, viewmats, Ks, 64, 64, packed=True)
ren.sum().backward()
assert means.grad is not None and torch.isfinite(means.grad).all()
print(f"VERIFY_OK import={t_imp:.3f}s total={time.monotonic()-t0:.3f}s csrc={getattr(_C, '__file__', 'builtin')}")
"""
    verify_out = subprocess.check_output([sys.executable, "-c", verify_code], text=True).strip()
    print(verify_out, flush=True)

    meta = {
        "gsplatVersion": GSPLAT_VERSION,
        "pythonVersion": py_ver,
        "pythonTag": py_tag,
        "torchVersion": torch_ver,
        "cudaVersion": cuda_ver,
        "cudaArches": CUDA_ARCH_LIST.split(";"),
        "wheelFilename": whl.name,
        "wheelBytes": whl.stat().st_size,
        "wheelSha256": hashlib.sha256(whl.read_bytes()).hexdigest(),
        "buildSeconds": build_seconds,
        "verifyOutput": verify_out,
    }
    (OUT_DIR / "wheel_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("WHEEL_MANIFEST_JSON:" + json.dumps(meta), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
