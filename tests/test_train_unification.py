"""CPU-only unit tests verifying unified training undistortion, maxResolution, and disk streaming."""

from __future__ import annotations

import json
import math
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from splat_compute_worker import cuda_train, remote_payload
from splat_compute_worker.runners import LocalCUDARunner
from splat_compute_worker.store import JobStore


class _FakeArray:
    """Minimal numpy-like array supporting shape, indexing, arithmetic, and astype."""

    def __init__(self, data: Any):
        self._data = data
        if isinstance(data, list):
            rows = len(data)
            cols = len(data[0]) if rows and isinstance(data[0], list) else 0
            self.shape = (rows, cols) if cols else (rows,)
        else:
            self.shape = ()

    def __mul__(self, other: float) -> _FakeArray:
        return _FakeArray(self._data)

    def __sub__(self, other: float) -> _FakeArray:
        return _FakeArray(self._data)

    def __truediv__(self, other: float) -> _FakeArray:
        return _FakeArray(self._data)


class _FakeTensor:
    """Minimal tensor mock recording K/resize/device values without real torch/CUDA."""

    def __init__(self, data: Any = None, shape: tuple[int, ...] = (1,), device: str = "cpu"):
        self.data = data
        self.shape = shape
        self.device = device
        self.dtype = "float32"

    def to(self, device: Any = None, dtype: Any = None) -> _FakeTensor:
        if isinstance(device, str):
            self.device = device
        return self

    def float(self) -> _FakeTensor:
        return self

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> Any:
        return self.data

    def clone(self) -> _FakeTensor:
        return _FakeTensor(self.data, self.shape, self.device)

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return self

    def repeat(self, *args: int) -> _FakeTensor:
        return self

    def clamp(self, lo: float = 0.0, hi: float = 1.0) -> _FakeTensor:
        return self

    def permute(self, *args: int) -> _FakeTensor:
        return self

    def mean(self, dim: int | None = None) -> _FakeTensor:
        return _FakeTensor(0.01, (), self.device)

    def median(self) -> _FakeTensor:
        return _FakeTensor(1.0, (), self.device)

    def max(self) -> _FakeTensor:
        return _FakeTensor(2.0, (), self.device)

    def norm(self, dim: int = -1) -> _FakeTensor:
        return _FakeTensor(1.0, (1,), self.device)

    def item(self) -> float:
        return float(self.data) if isinstance(self.data, (int, float)) else 0.01

    def backward(self) -> None:
        return None

    def __float__(self) -> float:
        return self.item()

    def __getitem__(self, idx: Any) -> _FakeTensor:
        return self

    def __setitem__(self, idx: Any, value: Any) -> None:
        return None

    def __sub__(self, other: Any) -> _FakeTensor:
        return _FakeTensor(0.05, self.shape, self.device)

    def __rsub__(self, other: Any) -> _FakeTensor:
        return _FakeTensor(0.05, self.shape, self.device)

    def __add__(self, other: Any) -> _FakeTensor:
        return _FakeTensor(0.05, self.shape, self.device)

    def __mul__(self, other: Any) -> _FakeTensor:
        return _FakeTensor(0.05, self.shape, self.device)

    def __rmul__(self, other: Any) -> _FakeTensor:
        return _FakeTensor(0.05, self.shape, self.device)

    def __truediv__(self, other: Any) -> _FakeTensor:
        return _FakeTensor(0.05, self.shape, self.device)

    def __pow__(self, other: Any) -> _FakeTensor:
        return _FakeTensor(0.01, self.shape, self.device)

    def __neg__(self) -> _FakeTensor:
        return self

    def __matmul__(self, other: Any) -> _FakeTensor:
        return _FakeTensor([0.0, 0.0, 0.0], (3,), self.device)

    @property
    def T(self) -> _FakeTensor:
        return self


def _install_fake_training_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    frame_names: list[str],
    orig_size: tuple[int, int] = (2000, 1000),
    initial_model: str = "SIMPLE_RADIAL",
    has_undistort: bool = True,
) -> dict[str, Any]:
    """Install mocked numpy, torch, PIL, pycolmap, gsplat, and pytorch_msssim modules."""
    trace: dict[str, Any] = {
        "undistort_calls": [],
        "open_paths": [],
        "decoded_paths": [],
        "resized_calls": [],
        "raster_calls": [],
        "export_calls": [],
    }

    # numpy
    fake_np = types.ModuleType("numpy")
    fake_np.uint8 = "uint8"
    fake_np.float32 = "float32"
    fake_np.array = lambda data, dtype=None: _FakeArray(data if isinstance(data, list) else [])
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    # torch + nn + nn.functional + optim
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.uint8 = "uint8"
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        get_device_capability=lambda idx=0: (8, 9),
    )
    fake_torch.tensor = lambda data, dtype=None, device="cpu": _FakeTensor(data, device=str(device))
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr, getattr(arr, "shape", (1,)))
    fake_torch.eye = lambda n, dtype=None, device="cpu": _FakeTensor([[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)], (n, n), str(device))
    fake_torch.full = lambda shape, val, device="cpu": _FakeTensor(val, tuple(shape), str(device))
    fake_torch.zeros = lambda shape, device="cpu": _FakeTensor(0.0, tuple(shape), str(device))
    fake_torch.stack = lambda seq: _FakeTensor(seq, (len(seq), 3))
    fake_torch.cat = lambda seq, dim=-1: seq[0]
    fake_torch.exp = lambda t: t
    fake_torch.sigmoid = lambda t: t
    fake_torch.log10 = lambda t: _FakeTensor(1.0, ())

    class _FakeParameter(_FakeTensor):
        def __init__(self, t: _FakeTensor):
            super().__init__(t.data, t.shape, t.device)

    class _FakeParamDict(dict):
        pass

    class _FakeAdam:
        def __init__(self, params: list[Any], lr: float = 1e-3):
            self.param_groups = [{"lr": lr}]

        def step(self) -> None:
            return None

        def zero_grad(self, set_to_none: bool = True) -> None:
            return None

    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Parameter = _FakeParameter
    fake_nn.ParameterDict = _FakeParamDict
    fake_F = types.ModuleType("torch.nn.functional")
    fake_F.normalize = lambda t, dim=-1: t
    fake_F.l1_loss = lambda a, b: _FakeTensor(0.05, ())
    fake_optim = types.ModuleType("torch.optim")
    fake_optim.Adam = _FakeAdam
    fake_torch.nn = fake_nn
    fake_torch.optim = fake_optim
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_F)
    monkeypatch.setitem(sys.modules, "torch.optim", fake_optim)

    # PIL
    class _FakeImageObj:
        def __init__(self, path: Path, size: tuple[int, int]):
            self.path = path
            self.size = size
            self.width, self.height = size

        def __enter__(self) -> _FakeImageObj:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def convert(self, mode: str) -> _FakeImageObj:
            trace["decoded_paths"].append(self.path.name)
            return self

        def resize(self, new_size: tuple[int, int], resample: Any = None) -> _FakeImageObj:
            trace["resized_calls"].append((self.path.name, new_size))
            return _FakeImageObj(self.path, new_size)

        def thumbnail(self, max_size: tuple[int, int]) -> None:
            return None

        def save(self, out_path: Path, quality: int = 85) -> None:
            Path(out_path).write_bytes(b"fake-jpg")

    fake_pil = types.ModuleType("PIL")
    fake_image_mod = types.SimpleNamespace(
        BILINEAR=2,
        open=lambda p: (trace["open_paths"].append(Path(p).name) or _FakeImageObj(Path(p), orig_size)),
        fromarray=lambda arr: _FakeImageObj(Path("render.jpg"), (64, 64)),
    )
    fake_pil.Image = fake_image_mod
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_mod)

    # pycolmap
    class _FakePose:
        rotation = types.SimpleNamespace(matrix=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        translation = [0.0, 0.0, 1.0]

    class _FakeCam:
        def __init__(self, model: str, params: list[float]):
            self.model = model
            self.params = params

    class _FakeImg:
        def __init__(self, name: str):
            self.name = name
            self.camera_id = 1

        def cam_from_world(self) -> _FakePose:
            return _FakePose()

    class _FakePt:
        xyz = [0.1, 0.2, 0.3]
        color = [128, 128, 128]

    class _FakeReconstruction:
        def __init__(self, model_name: str, params: list[float]):
            self.cameras = {1: _FakeCam(model_name, params)}
            self.images = {i + 1: _FakeImg(nm) for i, nm in enumerate(frame_names)}
            self.points3D = {1: _FakePt(), 2: _FakePt()}

        def num_reg_images(self) -> int:
            return len(self.images)

        def num_points3D(self) -> int:
            return len(self.points3D)

    def _reconstruction(path: str) -> _FakeReconstruction:
        if "undistorted" in Path(path).parts:
            return _FakeReconstruction("PINHOLE", [1000.0, 1000.0, 1000.0, 500.0])
        if initial_model == "PINHOLE":
            return _FakeReconstruction("PINHOLE", [1000.0, 1000.0, 1000.0, 500.0])
        return _FakeReconstruction(initial_model, [1000.0, 1000.0, 500.0, -0.05])

    fake_pycolmap = types.ModuleType("pycolmap")
    fake_pycolmap.Reconstruction = _reconstruction
    if has_undistort:
        def _undistort_images(out_dir: str, sp_dir: str, im_dir: str) -> None:
            trace["undistort_calls"].append((out_dir, sp_dir, im_dir))
            out_p = Path(out_dir)
            (out_p / "sparse").mkdir(parents=True, exist_ok=True)
            (out_p / "sparse" / "cameras.bin").write_bytes(b"pinhole")
            (out_p / "images").mkdir(parents=True, exist_ok=True)
            for nm in frame_names:
                (out_p / "images" / nm).write_bytes(b"undistorted")

        fake_pycolmap.undistort_images = _undistort_images
    monkeypatch.setitem(sys.modules, "pycolmap", fake_pycolmap)

    # gsplat
    class _FakeStrategy:
        def __init__(self, **kwargs: Any):
            self.kwargs = kwargs

        def initialize_state(self) -> dict[str, Any]:
            return {}

        def step_pre_backward(self, *args: Any, **kwargs: Any) -> None:
            return None

        def step_post_backward(self, *args: Any, **kwargs: Any) -> None:
            return None

    def _rasterization(**kwargs: Any) -> tuple[_FakeTensor, _FakeTensor, dict[str, Any]]:
        k_t = kwargs["Ks"][0]
        trace["raster_calls"].append(
            {"width": kwargs["width"], "height": kwargs["height"], "K": k_t.data}
        )
        return _FakeTensor(0.5, (1, kwargs["height"], kwargs["width"], 3)), _FakeTensor(0.9), {}

    def _export_splats(*args: Any, save_to: str, **kwargs: Any) -> None:
        trace["export_calls"].append(save_to)
        Path(save_to).write_bytes(b"ply-out")

    fake_gsplat = types.ModuleType("gsplat")
    fake_gsplat.MCMCStrategy = _FakeStrategy
    fake_gsplat.rasterization = _rasterization
    fake_gsplat.export_splats = _export_splats
    monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)

    # pytorch_msssim
    fake_msssim = types.ModuleType("pytorch_msssim")
    fake_msssim.ssim = lambda a, b, data_range=1.0: _FakeTensor(0.95, ())
    monkeypatch.setitem(sys.modules, "pytorch_msssim", fake_msssim)

    return trace


def _seed_inputs(capture_dir: Path, sparse_dir: Path, frame_names: list[str]) -> None:
    capture_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    (sparse_dir / "cameras.bin").write_bytes(b"fake")
    for nm in frame_names:
        (capture_dir / nm).write_bytes(b"img")


def test_prepare_training_frames_undistorts_scales_and_never_preloads(tmp_path: Path, monkeypatch):
    names = [f"img_{i:03d}.jpg" for i in range(6)]
    trace = _install_fake_training_stack(monkeypatch, frame_names=names, orig_size=(2000, 1000))
    cap = tmp_path / "capture"
    sp = tmp_path / "sparse"
    _seed_inputs(cap, sp, names)

    import pycolmap

    frames, _, _, _ = cuda_train.prepare_training_frames(
        pycolmap=pycolmap,
        sparse_dir=sp,
        images_dir=cap,
        undistort_dir=tmp_path / "undistorted",
        max_res=1000,
        device="cpu",
    )
    assert len(trace["undistort_calls"]) == 1
    assert len(frames) == 6
    # Header-only inspection: zero pixel decodes during preparation!
    assert trace["decoded_paths"] == []
    for fr in frames:
        assert "img" not in fr
        assert fr["w"] == 1000 and fr["h"] == 500
        # Original fx=fy=1000, cx=1000, cy=500 scaled by 0.5 -> fx=fy=500, cx=500, cy=250.
        assert fr["K"].data == [[500.0, 0.0, 500.0], [0.0, 500.0, 250.0], [0.0, 0.0, 1.0]]
        assert str(fr["path"]).startswith(str(tmp_path / "undistorted"))


@pytest.mark.parametrize("runner_kind", ["local", "colab"])
def test_both_runners_undistort_scale_maxres_and_stream_from_disk(
    tmp_path: Path, monkeypatch, runner_kind: str
):
    names = [f"frame_{i:03d}.jpg" for i in range(6)]
    trace = _install_fake_training_stack(monkeypatch, frame_names=names, orig_size=(2000, 1000))
    monkeypatch.setattr(cuda_train, "export_compact_gsplat_preview_ply", lambda *a, **kw: 0)

    if runner_kind == "local":
        store = JobStore(tmp_path / "store")
        rec, _ = store.create_or_get_job(
            {
                "jobId": "train-unify-local",
                "stage": "train",
                "attemptId": "t1",
                "sourceCaptureId": "c1",
                "trainingConfig": {
                    "iterations": 3,
                    "maxSplats": 1000,
                    "maxResolution": 1000,
                    "previewIntervalSteps": 100,
                    "previewRenderIntervalSteps": 100,
                },
                "files": [],
            }
        )
        _seed_inputs(
            store.input_dir(rec.job_id, "capture"),
            store.input_dir(rec.job_id, "reconstruction") / "sparse" / "0",
            names,
        )
        runner = LocalCUDARunner(store)
        runner._run_train(rec, threading.Event())
        final_rec = store.get_job(rec.job_id)
        assert final_rec is not None and final_rec.state == "succeeded"
        events_text = store.events_log_path(rec.job_id).read_text(encoding="utf-8")
    else:
        in_dir = tmp_path / "inputs"
        out_dir = tmp_path / "out"
        _seed_inputs(in_dir / "capture", in_dir / "reconstruction" / "sparse" / "0", names)
        monkeypatch.setattr(remote_payload, "INPUT_DIR", in_dir)
        monkeypatch.setattr(remote_payload, "OUT_DIR", out_dir)
        monkeypatch.setattr(remote_payload, "EVENTS_PATH", out_dir / "events.jsonl")
        monkeypatch.setattr(remote_payload, "DONE_PATH", out_dir / "DONE")
        monkeypatch.setattr(remote_payload, "ensure_packages", lambda pkgs: None)
        monkeypatch.setattr(remote_payload, "_ensure_cuda_arch_env", lambda: None)
        remote_payload.run_train(
            {
                "stage": "train",
                "trainingConfig": {
                    "iterations": 3,
                    "maxSplats": 1000,
                    "maxResolution": 1000,
                    "previewIntervalSteps": 100,
                    "previewRenderIntervalSteps": 100,
                },
            }
        )
        events_text = (out_dir / "events.jsonl").read_text(encoding="utf-8")

    # 1. Distorted SIMPLE_RADIAL cameras were undistorted to PINHOLE before training.
    assert len(trace["undistort_calls"]) == 1
    assert any(json.loads(line).get("subphase") == "undistort" for line in events_text.splitlines() if line.strip())

    # 2. maxResolution=1000 scaled both image resize target and intrinsics K consistently.
    assert len(trace["raster_calls"]) == 3
    for rc in trace["raster_calls"]:
        assert rc["width"] == 1000 and rc["height"] == 500
        assert math.isclose(rc["K"][0][0], 500.0)
        assert math.isclose(rc["K"][0][2], 500.0)
        assert math.isclose(rc["K"][1][2], 250.0)

    # 3. On-demand disk streaming: only the 3 stepped frames were decoded/resized — frames 3..5 never loaded!
    assert trace["decoded_paths"] == ["frame_000.jpg", "frame_001.jpg", "frame_002.jpg"]
    assert trace["resized_calls"] == [
        ("frame_000.jpg", (1000, 500)),
        ("frame_001.jpg", (1000, 500)),
        ("frame_002.jpg", (1000, 500)),
    ]
    assert len(trace["export_calls"]) == 1


def test_local_train_respects_cancel_event(tmp_path: Path, monkeypatch):
    names = ["a.jpg", "b.jpg"]
    trace = _install_fake_training_stack(monkeypatch, frame_names=names, initial_model="PINHOLE")
    store = JobStore(tmp_path / "cancel-store")
    rec, _ = store.create_or_get_job(
        {
            "jobId": "train-cancel-1",
            "stage": "train",
            "attemptId": "c1",
            "sourceCaptureId": "s1",
            "trainingConfig": {"iterations": 10, "maxSplats": 500},
            "files": [],
        }
    )
    _seed_inputs(
        store.input_dir(rec.job_id, "capture"),
        store.input_dir(rec.job_id, "reconstruction") / "sparse" / "0",
        names,
    )
    cancel_ev = threading.Event()
    cancel_ev.set()
    LocalCUDARunner(store)._run_train(rec, cancel_ev)
    final_rec = store.get_job(rec.job_id)
    assert final_rec is not None and final_rec.state == "cancelled"
    assert trace["raster_calls"] == []
    assert trace["export_calls"] == []


def test_train_rejects_distorted_cameras_without_undistort_images(tmp_path: Path, monkeypatch):
    names = ["a.jpg"]
    _install_fake_training_stack(monkeypatch, frame_names=names, initial_model="OPENCV", has_undistort=False)
    cap = tmp_path / "capture"
    sp = tmp_path / "sparse"
    _seed_inputs(cap, sp, names)

    import pycolmap

    with pytest.raises(RuntimeError, match="undistort_images is unavailable"):
        cuda_train.prepare_training_frames(
            pycolmap=pycolmap,
            sparse_dir=sp,
            images_dir=cap,
            undistort_dir=tmp_path / "undistorted",
            max_res=0,
            device="cpu",
        )
