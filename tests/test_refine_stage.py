"""Comprehensive tests for HTTP v1 stage='refine', safe splat storage, Colab packaging, and pure-math helpers."""

from __future__ import annotations

import io
import json
import math
import struct
import subprocess
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from splat_compute_worker import remote_payload
from splat_compute_worker.colab_bridge import ColabBridgeConfig, ColabBridgeRunner
from splat_compute_worker.preview import write_sh0_preview_ply
from splat_compute_worker.protocol import (
    redact_secrets,
    redact_secrets_in_obj,
    sha256_bytes,
    validate_job_submission,
)
from splat_compute_worker.refine import (
    DIFIX_REF_HF_REVISION,
    DifixRefEnhancer,
    build_fill_angles_trajectories,
    build_repair_candidate_cameras,
    camera_center_from_w2c,
    compute_alpha_void_fraction,
    execute_sequential_refine_rounds,
    get_difix_pipeline_class,
    is_cuda_enhancer_installed,
    mask_points_in_surface_obb,
    matrix_to_quat_xyzw,
    parse_ply_header,
    point_in_surface_obb,
    quat_slerp_xyzw,
    quat_xyzw_to_matrix,
    reconcile_matched_holdout_eval,
    resolve_difix_ref_revision,
    run_with_oom_resolution_backoff,
    select_distill_view_step,
    should_use_real_view,
    split_holdout_indices,
    validate_rigid_w2c_matrix,
    validate_splat_ply_file,
    w2c_from_rotation_and_center,
)
from splat_compute_worker.runners import (
    JobRunner,
    LocalCUDARunner,
    MockRunner,
    _camera_intrinsics,
    _undistort_colmap_to_pinhole,
)
from splat_compute_worker.server import SplatComputeHTTPServer
from splat_compute_worker.store import JobStore, StorageQuotaError


def _make_valid_ply_bytes(count: int = 8) -> bytes:
    """Build a valid binary little-endian SH0 3DGS PLY in memory."""
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    pack = struct.Struct("<14f").pack
    rows = b"".join(
        pack(float(i), 0.5 * i, -0.25 * i, 0.1, 0.2, 0.3, 2.0, -3.0, -3.0, -3.0, 1.0, 0.0, 0.0, 0.0)
        for i in range(count)
    )
    return header + rows


def _identity_w2c(tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, tx],
        [0.0, 1.0, 0.0, ty],
        [0.0, 0.0, 1.0, tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _make_target_pin(cam_id: str, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> dict[str, Any]:
    return {
        "id": cam_id,
        "worldToCamera": _identity_w2c(tx, ty, tz),
        "width": 1280,
        "height": 720,
        "fx": 1000.0,
        "fy": 1000.0,
        "cx": 640.0,
        "cy": 360.0,
    }


def _request(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def _parse_sse(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.decode("utf-8").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        cur_type = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                cur_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((cur_type, json.loads("\n".join(data_lines))))
    return events


@pytest.fixture
def refine_server(tmp_path: Path):
    store = JobStore(tmp_path / "refine-data")
    runner = MockRunner(store, step_delay_seconds=0.01, enabled_refine_models=("mock", "difix_ref"))
    server = SplatComputeHTTPServer(
        ("127.0.0.1", 0),
        store=store,
        runner=runner,
        bearer_token="refine-secret-token",
        heartbeat_interval_seconds=0.2,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    try:
        yield base_url, "refine-secret-token", store, runner
    finally:
        runner.shutdown()
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 1. Legacy Idempotency & Health Capabilities
# ---------------------------------------------------------------------------


def test_legacy_submission_normalization_has_no_refine_config():
    legacy_recon = validate_job_submission(
        {
            "jobId": "legacy-r1",
            "stage": "reconstruct",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "files": [],
        }
    )
    assert "refineConfig" not in legacy_recon
    assert set(legacy_recon.keys()) == {
        "jobId",
        "stage",
        "attemptId",
        "sourceCaptureId",
        "componentId",
        "captureSessionId",
        "runsProductLoop",
        "reuseCachedCapture",
        "reconstructionConfig",
        "trainingConfig",
        "files",
    }

    legacy_train = validate_job_submission(
        {
            "jobId": "legacy-t1",
            "stage": "train",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "refineConfig": {"ignored": True},
            "files": [],
        }
    )
    assert "refineConfig" not in legacy_train

    # role='splat' is rejected for legacy stages.
    ply = _make_valid_ply_bytes(4)
    with pytest.raises(ValueError, match="only supported for stage='refine'"):
        validate_job_submission(
            {
                "stage": "train",
                "attemptId": "a1",
                "sourceCaptureId": "c1",
                "files": [
                    {"role": "splat", "relativePath": "p.ply", "byteCount": len(ply), "sha256": sha256_bytes(ply)}
                ],
            }
        )


def test_health_only_advertises_enabled_refine_models(tmp_path: Path, monkeypatch):
    from splat_compute_worker import colab_bridge, runners

    monkeypatch.delenv("SPLAT_REFINE_MODELS", raising=False)
    monkeypatch.delenv("SPLAT_ENABLE_DIFIX_REF", raising=False)
    monkeypatch.delenv("SPLAT_ENABLE_GENFUSION", raising=False)

    store = JobStore(tmp_path / "health-data")
    cuda_runner = LocalCUDARunner(store)
    h_cuda = cuda_runner.health_metadata()
    assert h_cuda["capabilities"]["refine"] == []
    assert h_cuda["refineModels"] == []

    # Without installed runtime deps, even explicitly opted-in CUDA models MUST NOT be advertised.
    monkeypatch.setattr(runners, "is_cuda_enhancer_installed", lambda _m: False)
    cuda_uninstalled = LocalCUDARunner(store, enabled_refine_models=("difix_ref", "genfusion"))
    assert cuda_uninstalled.health_metadata()["capabilities"]["refine"] == []
    assert cuda_uninstalled.health_metadata()["refineModels"] == []

    # Only models that are both opted-in AND actually installed in runtime are advertised.
    monkeypatch.setattr(runners, "is_cuda_enhancer_installed", lambda m: m in ("difix_ref", "genfusion"))
    cuda_opt_in = LocalCUDARunner(store, enabled_refine_models=("difix_ref", "genfusion"))
    h_opt = cuda_opt_in.health_metadata()
    assert h_opt["capabilities"]["refine"] == ["difix_ref", "genfusion"]
    by_id = {m["id"]: m for m in h_opt["refineModels"]}
    assert by_id["difix_ref"]["license"] == "non-commercial"
    assert by_id["difix_ref"]["requiresReferenceFrames"] is True
    assert by_id["difix_ref"]["requiresReconstruction"] is True
    assert by_id["genfusion"]["license"] == "commercial"

    mock_runner = MockRunner(store)
    h_mock = mock_runner.health_metadata()
    assert h_mock["capabilities"]["refine"] == ["mock"]
    assert [m["id"] for m in h_mock["refineModels"]] == ["mock"]

    # ColabBridgeRunner advertises [] when CLI missing or not opted in, and ONLY difix_ref (never unimplemented genfusion).
    monkeypatch.setattr(colab_bridge, "resolve_colab_binary", lambda b="colab": None)
    cb_missing = ColabBridgeRunner(store, config=ColabBridgeConfig(enabled_refine_models=("difix_ref",)))
    assert cb_missing.health_metadata()["capabilities"]["refine"] == []

    monkeypatch.setattr(colab_bridge, "resolve_colab_binary", lambda b="colab": "/usr/local/bin/colab")
    cb_default = ColabBridgeRunner(store)
    assert cb_default.health_metadata()["capabilities"]["refine"] == []
    cb_opted = ColabBridgeRunner(
        store, config=ColabBridgeConfig(enabled_refine_models=("difix_ref", "genfusion"))
    )
    assert cb_opted.health_metadata()["capabilities"]["refine"] == ["difix_ref"]
    assert [m["id"] for m in cb_opted.health_metadata()["refineModels"]] == ["difix_ref"]
    assert cb_opted.health_metadata()["refineModels"][0]["license"] == "non-commercial"


# ---------------------------------------------------------------------------
# 2. Strict refineConfig Validation
# ---------------------------------------------------------------------------


def test_refine_validation_rejects_bad_inputs():
    ply = _make_valid_ply_bytes(4)
    splat_file = {"role": "splat", "relativePath": "parent.ply", "byteCount": len(ply), "sha256": sha256_bytes(ply)}
    cap_file = {"role": "capture", "relativePath": "frame_001.jpg", "byteCount": 10, "sha256": sha256_bytes(b"0123456789")}
    recon_file = {"role": "reconstruction", "relativePath": "sparse.tar", "byteCount": 10, "sha256": sha256_bytes(b"abcdefghij")}

    def _base(**overrides):
        sub = {
            "stage": "refine",
            "attemptId": "att-1",
            "sourceCaptureId": "cap-1",
            "files": [splat_file, cap_file, recon_file],
            "refineConfig": {
                "mode": "repair_artifacts",
                "model": "difix_ref",
                "strength": "balanced",
                "distillSteps": 1000,
                "anchorRealViewWeight": 0.7,
                "previewIntervalSteps": 250,
                "coordinateSpace": "parent-ply-v1",
            },
        }
        sub.update(overrides)
        return sub

    # Valid baseline passes.
    ok = validate_job_submission(_base(), allowed_refine_models=("difix_ref",))
    assert ok["refineConfig"]["model"] == "difix_ref"

    # Rejects unadvertised model.
    with pytest.raises(ValueError, match="not enabled"):
        validate_job_submission(_base(), allowed_refine_models=("mock",))

    # Rejects missing PLY, 2 PLYs, non-.ply extension.
    with pytest.raises(ValueError, match="exactly 1"):
        validate_job_submission(_base(files=[cap_file, recon_file]))
    with pytest.raises(ValueError, match="exactly 1"):
        validate_job_submission(
            _base(
                files=[
                    splat_file,
                    {**splat_file, "relativePath": "second.ply"},
                    cap_file,
                    recon_file,
                ]
            )
        )
    with pytest.raises(ValueError, match=r"\.ply"):
        validate_job_submission(
            _base(files=[{**splat_file, "relativePath": "parent.sog"}, cap_file, recon_file])
        )

    # Rejects duplicate canonical manifest keys.
    with pytest.raises(ValueError, match="Duplicate file manifest"):
        validate_job_submission(
            _base(files=[splat_file, cap_file, {**cap_file, "relativePath": "./frame_001.jpg"}, recon_file])
        )

    # Rejects missing reference frames or reconstruction for difix_ref.
    with pytest.raises(ValueError, match="reference frame"):
        validate_job_submission(_base(files=[splat_file, recon_file]))
    with pytest.raises(ValueError, match="solved reconstruction"):
        validate_job_submission(_base(files=[splat_file, cap_file]))

    # Rejects uncalibrated surfaceConstraints (missing metersPerSourceUnit).
    bad_uncal = _base()
    bad_uncal["refineConfig"]["surfaceConstraints"] = [
        {
            "kind": "water",
            "center": [0.0, 0.0, 0.0],
            "rotationXYZW": [0.0, 0.0, 0.0, 1.0],
            "halfExtentsXZ": [2.0, 3.0],
            "thicknessMeters": 0.3,
        }
    ]
    with pytest.raises(ValueError, match="metersPerSourceUnit is required"):
        validate_job_submission(bad_uncal)

    # Rejects bad non-unit quaternion in surfaceConstraints.
    bad_quat = _base()
    bad_quat["refineConfig"]["metersPerSourceUnit"] = 1.0
    bad_quat["refineConfig"]["surfaceConstraints"] = [
        {
            "kind": "glass",
            "center": [0.0, 0.0, 0.0],
            "rotationXYZW": [0.0, 0.0, 0.0, 0.0],
            "halfExtentsXZ": [2.0, 3.0],
            "thicknessMeters": 0.2,
        }
    ]
    with pytest.raises(ValueError, match="normalized unit quaternion"):
        validate_job_submission(bad_quat)

    # Rejects fill_angles with < 3 or > 12 targetCameras.
    bad_fill_few = _base()
    bad_fill_few["refineConfig"]["mode"] = "fill_angles"
    bad_fill_few["refineConfig"]["targetCameras"] = [_make_target_pin("p1"), _make_target_pin("p2")]
    with pytest.raises(ValueError, match="3..12"):
        validate_job_submission(bad_fill_few)

    bad_fill_many = _base()
    bad_fill_many["refineConfig"]["mode"] = "fill_angles"
    bad_fill_many["refineConfig"]["targetCameras"] = [_make_target_pin(f"p{i}") for i in range(13)]
    with pytest.raises(ValueError, match="3..12"):
        validate_job_submission(bad_fill_many)

    # Rejects reflection (det=-1) and bad bottom row in targetCameras worldToCamera.
    bad_refl = _base()
    bad_refl["refineConfig"]["mode"] = "fill_angles"
    refl_pin = _make_target_pin("p1")
    refl_pin["worldToCamera"][0][0] = -1.0  # det = -1
    bad_refl["refineConfig"]["targetCameras"] = [refl_pin, _make_target_pin("p2"), _make_target_pin("p3")]
    with pytest.raises(ValueError, match="proper rotation"):
        validate_job_submission(bad_refl)

    bad_bottom = _base()
    bad_bottom["refineConfig"]["mode"] = "fill_angles"
    b_pin = _make_target_pin("p1")
    b_pin["worldToCamera"][3] = [0.0, 0.0, 1.0, 1.0]
    bad_bottom["refineConfig"]["targetCameras"] = [b_pin, _make_target_pin("p2"), _make_target_pin("p3")]
    with pytest.raises(ValueError, match="bottom row"):
        validate_job_submission(bad_bottom)

    # Rejects invalid coordinateSpace & boolean distillSteps.
    bad_cs = _base()
    bad_cs["refineConfig"]["coordinateSpace"] = "unknown-space"
    with pytest.raises(ValueError, match="coordinateSpace"):
        validate_job_submission(bad_cs)

    bad_bool = _base()
    bad_bool["refineConfig"]["distillSteps"] = True
    with pytest.raises(ValueError, match="must be an integer"):
        validate_job_submission(bad_bool)


# ---------------------------------------------------------------------------
# 3. Safe Splat Storage (inputs/splat, holes/retries, PLY validation, quota, symlinks)
# ---------------------------------------------------------------------------


def test_store_splat_role_explicit_and_rejects_holes_inconsistent_retries_corrupt_ply(tmp_path: Path):
    store = JobStore(tmp_path / "splat-store", max_splat_file_bytes=4096)

    # Unknown role MUST raise (never fall back to reconstruction).
    with pytest.raises(ValueError, match="Unsupported file role"):
        store.input_dir("any-job", "unknown-role")
    assert store.input_dir("any-job", "splat").name == "splat"

    # Per-file bound enforced on creation.
    oversized = _make_valid_ply_bytes(100)  # > 4096 bytes
    assert len(oversized) > 4096
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        store.create_or_get_job(
            {
                "stage": "refine",
                "attemptId": "a1",
                "sourceCaptureId": "c1",
                "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
                "files": [
                    {
                        "role": "splat",
                        "relativePath": "big.ply",
                        "byteCount": len(oversized),
                        "sha256": sha256_bytes(oversized),
                    }
                ],
            }
        )

    # Valid PLY chunked upload + hole rejection + inconsistent retry rejection + idempotent retry.
    ply_bytes = _make_valid_ply_bytes(12)
    ply_sha = sha256_bytes(ply_bytes)
    rec, created = store.create_or_get_job(
        {
            "jobId": "refine-store-1",
            "stage": "refine",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
            "files": [
                {"role": "splat", "relativePath": "scene.ply", "byteCount": len(ply_bytes), "sha256": ply_sha}
            ],
        }
    )
    assert created is True

    # Hole rejected (offset 64 when 0 received).
    with pytest.raises(ValueError, match="leaves a hole"):
        store.receive_file_chunk(
            job_id=rec.job_id,
            role="splat",
            relative_path="scene.ply",
            offset=64,
            total_bytes=len(ply_bytes),
            expected_sha256=ply_sha,
            is_final=False,
            data=ply_bytes[64:128],
        )

    # Upload first half.
    mid = len(ply_bytes) // 2
    r1 = store.receive_file_chunk(
        job_id=rec.job_id,
        role="splat",
        relative_path="scene.ply",
        offset=0,
        total_bytes=len(ply_bytes),
        expected_sha256=ply_sha,
        is_final=False,
        data=ply_bytes[:mid],
    )
    assert r1["complete"] is False and r1["receivedBytes"] == mid

    # Inconsistent retry at offset 0 rejected.
    corrupted_prefix = bytes([ply_bytes[0] ^ 0xFF]) + ply_bytes[1:mid]
    with pytest.raises(ValueError, match="Inconsistent retry"):
        store.receive_file_chunk(
            job_id=rec.job_id,
            role="splat",
            relative_path="scene.ply",
            offset=0,
            total_bytes=len(ply_bytes),
            expected_sha256=ply_sha,
            is_final=False,
            data=corrupted_prefix,
        )

    # Identical retry of first half succeeds idempotently.
    r1_retry = store.receive_file_chunk(
        job_id=rec.job_id,
        role="splat",
        relative_path="scene.ply",
        offset=0,
        total_bytes=len(ply_bytes),
        expected_sha256=ply_sha,
        is_final=False,
        data=ply_bytes[:mid],
    )
    assert r1_retry["receivedBytes"] == mid

    # Upload second half -> SHA + binary PLY header validation passes and lands in inputs/splat.
    r2 = store.receive_file_chunk(
        job_id=rec.job_id,
        role="splat",
        relative_path="scene.ply",
        offset=mid,
        total_bytes=len(ply_bytes),
        expected_sha256=ply_sha,
        is_final=True,
        data=ply_bytes[mid:],
    )
    assert r2["complete"] is True and r2["sha256Verified"] is True
    saved = store.input_dir(rec.job_id, "splat") / "scene.ply"
    assert saved.is_file() and saved.read_bytes() == ply_bytes

    # Corrupt PLY (ASCII format or NaN float) rejected even when SHA-256 matches!
    ascii_ply = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n0.0\n"
    rec_bad, _ = store.create_or_get_job(
        {
            "jobId": "refine-bad-ply",
            "stage": "refine",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
            "files": [
                {
                    "role": "splat",
                    "relativePath": "ascii.ply",
                    "byteCount": len(ascii_ply),
                    "sha256": sha256_bytes(ascii_ply),
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="binary_little_endian"):
        store.receive_file_chunk(
            job_id=rec_bad.job_id,
            role="splat",
            relative_path="ascii.ply",
            offset=0,
            total_bytes=len(ascii_ply),
            expected_sha256=sha256_bytes(ascii_ply),
            is_final=True,
            data=ascii_ply,
        )
    assert not (store.input_dir(rec_bad.job_id, "splat") / "ascii.ply").exists()

    # PLY containing NaN float rejected.
    nan_header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    nan_ply = nan_header + struct.pack(
        "<14f", float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0
    )
    nan_file = tmp_path / "nan.ply"
    nan_file.write_bytes(nan_ply)
    with pytest.raises(ValueError, match="non-finite"):
        validate_splat_ply_file(nan_file)


def test_store_rejects_symlink_and_quota_exceeded(tmp_path: Path):
    store = JobStore(tmp_path / "quota-store", max_job_upload_bytes=512)
    ply = _make_valid_ply_bytes(16)  # > 512 bytes
    with pytest.raises(StorageQuotaError, match="aggregate quota"):
        store.create_or_get_job(
            {
                "stage": "refine",
                "attemptId": "a1",
                "sourceCaptureId": "c1",
                "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
                "files": [
                    {"role": "splat", "relativePath": "s.ply", "byteCount": len(ply), "sha256": sha256_bytes(ply)}
                ],
            }
        )

    # Symlink planted under inputs/splat must be rejected.
    store2 = JobStore(tmp_path / "sym-store")
    small_ply = _make_valid_ply_bytes(2)
    rec, _ = store2.create_or_get_job(
        {
            "jobId": "sym-job",
            "stage": "refine",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
            "files": [
                {
                    "role": "splat",
                    "relativePath": "sub/scene.ply",
                    "byteCount": len(small_ply),
                    "sha256": sha256_bytes(small_ply),
                }
            ],
        }
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    (store2.input_dir(rec.job_id, "splat") / "sub").symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink"):
        store2.receive_file_chunk(
            job_id=rec.job_id,
            role="splat",
            relative_path="sub/scene.ply",
            offset=0,
            total_bytes=len(small_ply),
            expected_sha256=sha256_bytes(small_ply),
            is_final=True,
            data=small_ply,
        )


# ---------------------------------------------------------------------------
# 4. MockRunner Full HTTP v1 Refine Lifecycle + SSE Replay + Range Download + Legacy Query Hiding
# ---------------------------------------------------------------------------


def test_http_v1_mock_refine_lifecycle_sse_replay_range_and_query_hiding(refine_server):
    base_url, token, _, _ = refine_server

    # Health advertises enabled refine models + descriptors.
    status, _, body = _request(f"{base_url}/v1/health")
    assert status == 200
    health = json.loads(body)
    assert set(health["capabilities"]["refine"]) == {"mock", "difix_ref"}
    assert len(health["refineModels"]) == 2

    # Create a legacy train job alongside a refine job on the same attemptId.
    status, _, _ = _request(
        f"{base_url}/v1/jobs",
        method="POST",
        token=token,
        json_body={
            "jobId": "train-same-attempt",
            "stage": "train",
            "attemptId": "attempt-dam",
            "sourceCaptureId": "cap-dam",
            "files": [],
        },
    )
    assert status == 201

    ply_bytes = _make_valid_ply_bytes(16)
    ply_sha = sha256_bytes(ply_bytes)
    status, _, ref_body = _request(
        f"{base_url}/v1/jobs",
        method="POST",
        token=token,
        json_body={
            "jobId": "refine-dam-1",
            "stage": "refine",
            "attemptId": "attempt-dam",
            "sourceCaptureId": "cap-dam",
            "refineConfig": {
                "mode": "water_reflective",
                "model": "mock",
                "strength": "balanced",
                "distillSteps": 400,
                "anchorRealViewWeight": 0.75,
                "previewIntervalSteps": 200,
                "coordinateSpace": "parent-ply-v1",
                "metersPerSourceUnit": 1.0,
                "surfaceConstraints": [
                    {
                        "kind": "water",
                        "center": [0.0, 0.0, 0.0],
                        "rotationXYZW": [0.0, 0.0, 0.0, 1.0],
                        "halfExtentsXZ": [5.0, 5.0],
                        "thicknessMeters": 0.35,
                    }
                ],
            },
            "files": [
                {"role": "splat", "relativePath": "dam.ply", "byteCount": len(ply_bytes), "sha256": ply_sha}
            ],
        },
    )
    assert status == 201
    created = json.loads(ref_body)
    assert created["stage"] == "refine"
    assert [f["role"] for f in created["missingFiles"]] == ["splat"]

    # Legacy unfiltered GET /v1/jobs MUST hide refine jobs.
    status, _, q_legacy = _request(f"{base_url}/v1/jobs?attemptId=attempt-dam", token=token)
    assert status == 200
    assert [j["jobId"] for j in json.loads(q_legacy)["jobs"]] == ["train-same-attempt"]

    # Explicit ?stage=refine returns only refine jobs.
    status, _, q_refine = _request(f"{base_url}/v1/jobs?attemptId=attempt-dam&stage=refine", token=token)
    assert status == 200
    assert [j["jobId"] for j in json.loads(q_refine)["jobs"]] == ["refine-dam-1"]

    # Explicit ?includeRefine=true returns both.
    status, _, q_all = _request(f"{base_url}/v1/jobs?attemptId=attempt-dam&includeRefine=true", token=token)
    assert status == 200
    assert {j["jobId"] for j in json.loads(q_all)["jobs"]} == {"train-same-attempt", "refine-dam-1"}

    # Upload PLY in 2 chunks via X-Splat-Role: splat.
    split = len(ply_bytes) // 2
    for offset, chunk, final in ((0, ply_bytes[:split], "false"), (split, ply_bytes[split:], "true")):
        status, _, resp_b = _request(
            f"{base_url}/v1/jobs/refine-dam-1/files",
            method="PUT",
            token=token,
            raw_body=chunk,
            headers={
                "X-Splat-Role": "splat",
                "X-Splat-Relative-Path": "dam.ply",
                "X-Splat-Offset": str(offset),
                "X-Splat-Total-Bytes": str(len(ply_bytes)),
                "X-Splat-File-SHA256": ply_sha,
                "X-Splat-Is-Final": final,
            },
        )
        assert status == 200
        assert json.loads(resp_b)["complete"] == (final == "true")

    # Start refine job and stream SSE events to completion.
    status, _, _ = _request(f"{base_url}/v1/jobs/refine-dam-1/start", method="POST", token=token)
    assert status == 200

    status, _, sse_raw = _request(f"{base_url}/v1/jobs/refine-dam-1/events?after=0", token=token)
    assert status == 200
    events = [ev for kind, ev in _parse_sse(sse_raw) if kind == "job_event"]
    assert [ev["sequence"] for ev in events] == list(range(1, len(events) + 1))
    assert events[0]["kind"] == "started" and events[0]["phase"] == "refining"
    event_kinds = [ev["kind"] for ev in events]
    assert "progress" in event_kinds
    assert "eval" in event_kinds
    assert events[-1]["kind"] == "finished"

    artifacts = [ev["artifact"] for ev in events if ev["kind"] == "artifact"]
    assert {"preview-splat", "preview-render", "splat-ply"} <= {a["kind"] for a in artifacts}

    # SSE replay with ?after=3 returns strictly sequence > 3.
    status, _, replay_raw = _request(f"{base_url}/v1/jobs/refine-dam-1/events?after=3", token=token)
    assert status == 200
    replayed = [ev for kind, ev in _parse_sse(replay_raw) if kind == "job_event"]
    assert len(replayed) == len(events) - 3
    assert all(ev["sequence"] > 3 for ev in replayed)

    # Range download of final splat-ply artifact preserves valid binary PLY + refine comment tag.
    final_art = next(a for a in artifacts if a["kind"] == "splat-ply")
    art_url = f"{base_url}/v1/jobs/refine-dam-1/artifacts/{final_art['id']}"
    status, hdrs, p1 = _request(art_url, token=token, headers={"Range": "bytes=0-127"})
    assert status == 206 and len(p1) == 128
    assert hdrs.get("X-Splat-SHA256") == final_art["sha256"]
    status, _, p2 = _request(art_url, token=token, headers={"Range": "bytes=128-"})
    assert status == 206
    full_out = p1 + p2
    assert sha256_bytes(full_out) == final_art["sha256"]
    assert b"comment splat_refine mode=water_reflective model=mock" in full_out
    # Exact vertex binary payload preserved verbatim after header.
    in_payload = ply_bytes.split(b"end_header\n", 1)[1]
    out_payload = full_out.split(b"end_header\n", 1)[1]
    assert out_payload == in_payload


# ---------------------------------------------------------------------------
# 5. Colab Bridge Tar Packaging of inputs/splat + Remote Payload Explicit Dispatch
# ---------------------------------------------------------------------------


def test_colab_bridge_packages_inputs_splat_and_stops_vm(tmp_path: Path):
    store = JobStore(tmp_path / "colab-refine")
    ply_bytes = _make_valid_ply_bytes(6)
    cap_bytes = b"fake-jpeg-frame"
    recon_bytes = b"fake-sparse-bundle"
    rec, _ = store.create_or_get_job(
        {
            "jobId": "colab-refine-1",
            "stage": "refine",
            "attemptId": "att-r",
            "sourceCaptureId": "cap-r",
            "refineConfig": {"mode": "repair_artifacts", "model": "difix_ref"},
            "files": [
                {"role": "splat", "relativePath": "parent.ply", "byteCount": len(ply_bytes), "sha256": sha256_bytes(ply_bytes)},
                {"role": "capture", "relativePath": "img_001.jpg", "byteCount": len(cap_bytes), "sha256": sha256_bytes(cap_bytes)},
                {"role": "reconstruction", "relativePath": "sparse.tar", "byteCount": len(recon_bytes), "sha256": sha256_bytes(recon_bytes)},
            ],
        },
        allowed_refine_models=("difix_ref",),
    )
    store.receive_file_chunk(
        job_id=rec.job_id, role="splat", relative_path="parent.ply", offset=0,
        total_bytes=len(ply_bytes), expected_sha256=sha256_bytes(ply_bytes), is_final=True, data=ply_bytes,
    )
    store.receive_file_chunk(
        job_id=rec.job_id, role="capture", relative_path="img_001.jpg", offset=0,
        total_bytes=len(cap_bytes), expected_sha256=sha256_bytes(cap_bytes), is_final=True, data=cap_bytes,
    )
    store.receive_file_chunk(
        job_id=rec.job_id, role="reconstruction", relative_path="sparse.tar", offset=0,
        total_bytes=len(recon_bytes), expected_sha256=sha256_bytes(recon_bytes), is_final=True, data=recon_bytes,
    )

    uploaded_parts: list[bytes] = []
    commands: list[list[str]] = []

    def fake_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands.append(list(args))
        sub = args[1] if len(args) > 1 else ""
        if sub == "upload" and "inputs.tar.part-" in args[-1]:
            uploaded_parts.append(Path(args[-2]).read_bytes())
        if sub == "exec" and "_colab_poll.py" in args[-1]:
            return subprocess.CompletedProcess(
                args,
                0,
                'SPLAT_POLL_JSON:{"events":[{"kind":"finished","phase":"completed","detail":"Refined on L4"}],"finished":true}',
                "",
            )
        return subprocess.CompletedProcess(args, 0, "OK", "")

    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01, enabled_refine_models=("difix_ref",)),
        command_runner=fake_colab,
    )
    runner.start("colab-refine-1")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur = store.get_job("colab-refine-1")
        if cur and cur.state in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.02)

    cur = store.get_job("colab-refine-1")
    assert cur is not None and cur.state == "succeeded"
    assert any(cmd[1:3] == ["stop", "-s"] for cmd in commands), "colab stop MUST always run"

    # Verify uploaded tar contains splat/parent.ply + capture + reconstruction + submission.json.
    assert uploaded_parts
    tar_blob = b"".join(uploaded_parts)
    with tarfile.open(fileobj=io.BytesIO(tar_blob), mode="r:*") as tar:
        names = set(tar.getnames())
        assert "splat/parent.ply" in names
        assert "capture/img_001.jpg" in names
        assert "reconstruction/sparse.tar" in names
        assert "submission.json" in names
        sub_json = json.loads(tar.extractfile("submission.json").read().decode("utf-8"))
        assert sub_json["stage"] == "refine"
        assert sub_json["refineConfig"]["model"] == "difix_ref"


def test_remote_payload_explicit_refine_dispatch(tmp_path: Path, monkeypatch):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    monkeypatch.setattr(remote_payload, "INPUT_DIR", in_dir)
    monkeypatch.setattr(remote_payload, "OUT_DIR", out_dir)
    monkeypatch.setattr(remote_payload, "EVENTS_PATH", out_dir / "events.jsonl")
    monkeypatch.setattr(remote_payload, "DONE_PATH", out_dir / "DONE")

    called: list[str] = []
    monkeypatch.setattr(remote_payload, "run_reconstruct", lambda sub: called.append("reconstruct"))
    monkeypatch.setattr(remote_payload, "run_train", lambda sub: called.append("train"))
    monkeypatch.setattr(remote_payload, "run_refine", lambda sub: called.append("refine"))

    (in_dir / "submission.json").write_text(json.dumps({"stage": "refine"}), encoding="utf-8")
    remote_payload.main()
    assert called == ["refine"]
    assert (out_dir / "DONE").exists()

    # Unknown stage must fail explicitly rather than falling through to train, exiting cleanly without raw raise!
    (in_dir / "submission.json").write_text(json.dumps({"stage": "bogus"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        remote_payload.main()
    assert exit_info.value.code == 1
    assert called == ["refine"]
    ev_lines = [json.loads(ln) for ln in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(ev.get("kind") == "failed" and "Unsupported job stage" in ev.get("detail", "") for ev in ev_lines)


# ---------------------------------------------------------------------------
# 6. Pure-Math Unit Tests: SLERP Trajectories, Finite OBB Masking, Alpha Void, Sequential Phases
# ---------------------------------------------------------------------------


def test_slerp_trajectory_generation_fill_angles():
    # Source camera 0 at origin facing +Z; source camera 1 at (10, 0, 0) rotated 90 deg about Y.
    src_cam_0 = {
        "name": "cam0.jpg",
        "worldToCamera": _identity_w2c(0.0, 0.0, 0.0),
        "width": 1280,
        "height": 720,
        "fx": 900.0,
        "fy": 900.0,
        "cx": 640.0,
        "cy": 360.0,
    }
    r_y90 = [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ]
    src_cam_1 = {
        "name": "cam1.jpg",
        "worldToCamera": w2c_from_rotation_and_center(r_y90, (10.0, 0.0, 0.0)),
        "width": 1280,
        "height": 720,
        "fx": 900.0,
        "fy": 900.0,
        "cx": 640.0,
        "cy": 360.0,
    }

    # Target pin at (0, 3, 0) rotated 90 deg about X (closest to src_cam_0).
    r_x90 = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ]
    tgt_0 = {
        "id": "elevated-1",
        "worldToCamera": w2c_from_rotation_and_center(r_x90, (0.0, 3.0, 0.0)),
        "width": 1024,
        "height": 768,
        "fx": 800.0,
        "fy": 800.0,
        "cx": 512.0,
        "cy": 384.0,
    }

    rounds = build_fill_angles_trajectories([src_cam_0, src_cam_1], [tgt_0], rounds=(1.0 / 3.0, 2.0 / 3.0, 1.0))
    assert len(rounds) == 3

    expected_y = [1.0, 2.0, 3.0]
    expected_angles_deg = [30.0, 60.0, 90.0]
    for r_idx, (round_cams, exp_y, exp_deg) in enumerate(zip(rounds, expected_y, expected_angles_deg)):
        assert len(round_cams) == 1
        c = round_cams[0]
        assert c["nearestRefIndex"] == 0
        # Every intermediate pose must be a valid orthonormal right-handed OpenCV w2c matrix.
        w2c = validate_rigid_w2c_matrix(c["worldToCamera"])
        center = camera_center_from_w2c(w2c)
        assert center == pytest.approx((0.0, exp_y, 0.0), abs=1e-5)

        # Verify geodesic rotation angle from identity matches SLERP fraction.
        r = [w2c[i][:3] for i in range(3)]
        trace = r[0][0] + r[1][1] + r[2][2]
        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) * 0.5))))
        assert angle_deg == pytest.approx(exp_deg, abs=1e-3)

    # Shortest-arc SLERP handles antipodal-sign quaternions (-q represents same rotation).
    q_id = (0.0, 0.0, 0.0, 1.0)
    q_neg_id = (0.0, 0.0, 0.0, -1.0)
    q_mid = quat_slerp_xyzw(q_id, q_neg_id, 0.5)
    r_mid = quat_xyzw_to_matrix(q_mid)
    assert r_mid[0][0] == pytest.approx(1.0, abs=1e-6)
    assert r_mid[1][1] == pytest.approx(1.0, abs=1e-6)
    assert r_mid[2][2] == pytest.approx(1.0, abs=1e-6)

    # Repair candidate builder produces valid poses including surface constraint views.
    surface_cands = build_repair_candidate_cameras(
        [src_cam_0, src_cam_1],
        surface_constraints=[
            {
                "kind": "water",
                "center": [2.0, 0.0, 2.0],
                "rotationXYZW": [0.0, 0.0, 0.0, 1.0],
                "halfExtentsXZ": [3.0, 3.0],
                "thicknessMeters": 0.4,
            }
        ],
    )
    assert any(c["id"].startswith("surface_") for c in surface_cands)
    for cand in surface_cands:
        validate_rigid_w2c_matrix(cand["worldToCamera"])


def test_finite_obb_surface_constraint_masking():
    # Rotate OBB by 90 degrees around Z so local +Y maps to world (-1, 0, 0) and local +X maps to world (0, 1, 0).
    angle = math.pi / 2.0
    q_z90 = [0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)]
    constraint = {
        "kind": "glass",
        "center": [10.0, 2.0, 0.0],
        "rotationXYZW": q_z90,
        "halfExtentsXZ": [2.0, 3.0],  # local X in [-2, 2], local Z in [-3, 3]
        "thicknessMeters": 0.5,  # with metersPerSourceUnit=0.5 -> ±1.0 source units along local Y
    }
    meters_per_unit = 0.5

    pts = [
        (10.0, 2.0, 0.0),      # exact center -> inside, signed_y = 0
        (9.4, 3.5, 2.5),       # local_y = +0.6 (<=1.0), local_x = +1.5 (<=2.0), local_z = 2.5 (<=3.0) -> inside
        (10.0, 5.0, 0.0),      # on plane (local_y=0), but local_x = +3.0 (>2.0) -> OUTSIDE finite footprint!
        (10.0, 2.0, 4.0),      # on plane (local_y=0), but local_z = +4.0 (>3.0) -> OUTSIDE finite footprint!
        (8.5, 2.0, 0.0),       # inside XZ, but local_y = +1.5 (>1.0 thickness band) -> OUTSIDE!
    ]
    mask, signed_y = mask_points_in_surface_obb(pts, constraint, meters_per_unit)
    assert mask == [True, True, False, False, False]
    assert signed_y[0] == pytest.approx(0.0, abs=1e-6)
    assert signed_y[1] == pytest.approx(0.6, abs=1e-6)
    assert signed_y[4] == pytest.approx(1.5, abs=1e-6)

    # Directly verify single-point helper rejects invalid calibration.
    with pytest.raises(ValueError, match="metersPerSourceUnit"):
        point_in_surface_obb((0.0, 0.0, 0.0), constraint, 0.0)


def test_alpha_void_detection_and_holdout_split():
    # Opaque pixels (alpha=1.0) are NOT voids even if RGB were pure black.
    assert compute_alpha_void_fraction([1.0, 0.95, 0.8, 0.5]) == pytest.approx(0.0)
    # Only accumulated alpha < 0.5 counts as missing geometry.
    assert compute_alpha_void_fraction([0.0, 0.25, 0.49, 0.5, 1.0]) == pytest.approx(0.6)

    train_idx, holdout_idx = split_holdout_indices(16, holdout_stride=8)
    assert holdout_idx == [0, 8]
    assert set(train_idx).isdisjoint(set(holdout_idx))
    assert sorted(train_idx + holdout_idx) == list(range(16))


def test_sequential_phase_dispatch_enforces_no_co_residency_and_oom_backoff():
    trace: list[str] = []
    enhancer_loaded = {"active": False}

    def render_phase(round_idx: int, cands: Any) -> list[dict[str, Any]]:
        assert not enhancer_loaded["active"], "Enhancer must NEVER be loaded during Phase A Render"
        trace.append(f"r{round_idx}:render")
        return list(cands)

    def enhance_phase(round_idx: int, rendered: list[dict[str, Any]]) -> list[dict[str, Any]]:
        enhancer_loaded["active"] = True
        trace.append(f"r{round_idx}:enhance_load")
        trace.append(f"r{round_idx}:enhance_run")
        enhancer_loaded["active"] = False
        trace.append(f"r{round_idx}:enhance_unload")
        return rendered

    def distill_phase(round_idx: int, enhanced: list[dict[str, Any]]) -> dict[str, Any]:
        assert not enhancer_loaded["active"], "Enhancer must NEVER be loaded during Phase C Distill"
        trace.append(f"r{round_idx}:distill")
        return {"round": round_idx, "count": len(enhanced)}

    def clear_cache() -> None:
        trace.append("clear_vram")

    summaries = execute_sequential_refine_rounds(
        rounds_candidates=[[{"id": "a"}], [{"id": "b"}], [{"id": "c"}]],
        render_phase=render_phase,
        enhance_phase=enhance_phase,
        distill_phase=distill_phase,
        clear_cache=clear_cache,
    )
    assert len(summaries) == 3
    assert trace == [
        "r0:render", "clear_vram", "r0:enhance_load", "r0:enhance_run", "r0:enhance_unload", "clear_vram", "r0:distill", "clear_vram",
        "r1:render", "clear_vram", "r1:enhance_load", "r1:enhance_run", "r1:enhance_unload", "clear_vram", "r1:distill", "clear_vram",
        "r2:render", "clear_vram", "r2:enhance_load", "r2:enhance_run", "r2:enhance_unload", "clear_vram", "r2:distill", "clear_vram",
    ]

    # OOM backoff halves resolution before succeeding.
    tried_res: list[int] = []
    backoffs: list[tuple[int, int]] = []

    def _oom_until_800(res: int) -> str:
        tried_res.append(res)
        if res > 800:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return f"ok@{res}"

    out, final_res = run_with_oom_resolution_backoff(
        _oom_until_800,
        initial_resolution=1600,
        min_resolution=512,
        on_backoff=lambda old, new: backoffs.append((old, new)),
        clear_cache=lambda: None,
    )
    assert out == "ok@800" and final_res == 800
    assert tried_res == [1600, 800]
    assert backoffs == [(1600, 800)]

    # Persistent OOM at min_resolution fails cleanly without truncating parent splats.
    with pytest.raises(RuntimeError, match="without truncating parent splats"):
        run_with_oom_resolution_backoff(
            lambda res: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
            initial_resolution=1024,
            min_resolution=512,
            clear_cache=lambda: None,
        )


def test_http_507_on_low_disk_space_and_fill_angles_flat_matrix(refine_server, monkeypatch):
    import shutil
    from collections import namedtuple

    base_url, token, _, _ = refine_server
    ply = _make_valid_ply_bytes(6)
    ply_sha = sha256_bytes(ply)

    # Flat 16-element row-major worldToCamera accepted & normalized to 4x4.
    flat_pin = lambda cid, tz: {
        "id": cid,
        "worldToCamera": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, tz, 0, 0, 0, 1],
        "width": 1280,
        "height": 720,
        "fx": 900.0,
        "fy": 900.0,
        "cx": 640.0,
        "cy": 360.0,
    }
    status, _, body = _request(
        f"{base_url}/v1/jobs",
        method="POST",
        token=token,
        json_body={
            "jobId": "refine-fill-flat",
            "stage": "refine",
            "attemptId": "att-fill",
            "sourceCaptureId": "cap-fill",
            "refineConfig": {
                "mode": "fill_angles",
                "model": "mock",
                "targetCameras": [flat_pin("p1", -1.0), flat_pin("p2", -2.0), flat_pin("p3", -3.0)],
            },
            "files": [
                {"role": "splat", "relativePath": "bridge.ply", "byteCount": len(ply), "sha256": ply_sha}
            ],
        },
    )
    assert status == 201 and json.loads(body)["stage"] == "refine"

    # Low free disk space returns HTTP 507 insufficientStorage.
    Usage = namedtuple("Usage", ["total", "used", "free"])
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: Usage(1024, 1024, 0))
    status_507, _, err_body = _request(
        f"{base_url}/v1/jobs",
        method="POST",
        token=token,
        json_body={
            "jobId": "refine-disk-full",
            "stage": "refine",
            "attemptId": "att-full",
            "sourceCaptureId": "cap-full",
            "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
            "files": [
                {"role": "splat", "relativePath": "bridge.ply", "byteCount": len(ply), "sha256": ply_sha}
            ],
        },
    )
    assert status_507 == 507
    assert json.loads(err_body)["error"] == "insufficientStorage"


# ---------------------------------------------------------------------------
# 7. Astra Round 1 Security, Validation, GPU Residency, Undistortion, P1/P2 Regressions
# ---------------------------------------------------------------------------


def test_camera_id_sanitization_and_sequential_filenames(tmp_path: Path):
    ply = _make_valid_ply_bytes(4)
    splat_file = {"role": "splat", "relativePath": "parent.ply", "byteCount": len(ply), "sha256": sha256_bytes(ply)}

    for bad_id in ("../../escape", "a/b", r"a\b", "..", ".hidden", "x" * 65, "", "bad id!"):
        with pytest.raises(ValueError, match=r"targetCameras\[0\]\.id"):
            validate_job_submission(
                {
                    "stage": "refine",
                    "attemptId": "a1",
                    "sourceCaptureId": "c1",
                    "files": [splat_file],
                    "refineConfig": {
                        "mode": "fill_angles",
                        "model": "mock",
                        "targetCameras": [
                            _make_target_pin(bad_id),
                            _make_target_pin("p2"),
                            _make_target_pin("p3"),
                        ],
                    },
                },
                allowed_refine_models=("mock",),
            )

    # Verify neither runners.py, remote_payload.py, nor shared cuda_refine.py interpolates camera id into render/enhanced file paths.
    pkg_root = Path(__file__).resolve().parent.parent / "src/splat_compute_worker"
    runners_src = (pkg_root / "runners.py").read_text(encoding="utf-8")
    payload_src = (pkg_root / "remote_payload.py").read_text(encoding="utf-8")
    cuda_refine_src = (pkg_root / "cuda_refine.py").read_text(encoding="utf-8")
    for src in (runners_src, payload_src, cuda_refine_src):
        assert 'f"{cand[\'id\']}.png"' not in src
        assert 'f"{cand[\'id\']}_alpha.npy"' not in src
        assert 'f"{item[\'id\']}.png"' not in src
    assert "render_{cand_idx:04d}.png" in cuda_refine_src
    assert "render_{cand_idx:04d}_alpha.npy" in cuda_refine_src
    assert "enhanced_{cand_idx:04d}.png" in cuda_refine_src


def test_store_rejects_role_root_and_part_symlinks(tmp_path: Path):
    import shutil

    store = JobStore(tmp_path / "role-sym-store")
    ply = _make_valid_ply_bytes(4)
    ply_sha = sha256_bytes(ply)
    rec, _ = store.create_or_get_job(
        {
            "jobId": "role-sym-job",
            "stage": "refine",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
            "files": [
                {"role": "splat", "relativePath": "scene.ply", "byteCount": len(ply), "sha256": ply_sha}
            ],
        }
    )

    outside = tmp_path / "outside_tmp"
    outside.mkdir()

    # Case 1: Replace inputs/splat itself with a symlink to an external directory -> MUST be rejected!
    splat_root = store.job_dir(rec.job_id) / "inputs" / "splat"
    shutil.rmtree(splat_root)
    splat_root.symlink_to(outside)

    with pytest.raises(ValueError, match="Symlink"):
        store.receive_file_chunk(
            job_id=rec.job_id,
            role="splat",
            relative_path="scene.ply",
            offset=0,
            total_bytes=len(ply),
            expected_sha256=ply_sha,
            is_final=True,
            data=ply,
        )
    assert list(outside.iterdir()) == []

    # Case 1b: Replace inputs/splat itself with a symlink to /tmp -> MUST be rejected!
    splat_root.unlink()
    splat_root.symlink_to(Path("/tmp"))
    with pytest.raises(ValueError, match="Symlink"):
        store.receive_file_chunk(
            job_id=rec.job_id,
            role="splat",
            relative_path="scene.ply",
            offset=0,
            total_bytes=len(ply),
            expected_sha256=ply_sha,
            is_final=True,
            data=ply,
        )

    # Case 2: Replace `inputs` itself with a symlink -> MUST be rejected!
    inputs_root = store.job_dir(rec.job_id) / "inputs"
    shutil.rmtree(inputs_root)
    inputs_root.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink"):
        store.receive_file_chunk(
            job_id=rec.job_id,
            role="splat",
            relative_path="scene.ply",
            offset=0,
            total_bytes=len(ply),
            expected_sha256=ply_sha,
            is_final=True,
            data=ply,
        )
    assert list(outside.iterdir()) == []

    # Case 3: Restore normal inputs/splat and plant a symlink at `scene.ply.part` -> MUST be rejected!
    inputs_root.unlink()
    (inputs_root / "splat").mkdir(parents=True)
    outside_target = outside / "victim.txt"
    outside_target.write_bytes(b"untouched")
    (inputs_root / "splat" / "scene.ply.part").symlink_to(outside_target)
    with pytest.raises(ValueError, match="Symlink"):
        store.receive_file_chunk(
            job_id=rec.job_id,
            role="splat",
            relative_path="scene.ply",
            offset=0,
            total_bytes=len(ply),
            expected_sha256=ply_sha,
            is_final=True,
            data=ply,
        )
    assert outside_target.read_bytes() == b"untouched"


def test_unified_strict_ply_validation_astra_regressions(tmp_path: Path):
    def _validate_both(p: Path):
        info1 = validate_splat_ply_file(p)
        info2 = remote_payload._validate_splat_ply_file(p)
        return info1, info2

    def _assert_both_reject(p: Path, pattern: str):
        with pytest.raises(ValueError, match=pattern):
            validate_splat_ply_file(p)
        with pytest.raises(ValueError, match=pattern):
            remote_payload._validate_splat_ply_file(p)

    # Astra Case 1: NaN position at vertex index 1 of 32,768 -> MUST be rejected by BOTH validators!
    n_verts = 32_768
    hdr_32k = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n_verts}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    good_row = struct.pack("<14f", 1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0)
    nan_pos_row = struct.pack("<14f", float("nan"), 2.0, 3.0, 0.1, 0.2, 0.3, 1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0)
    p_nan_32k = tmp_path / "nan_idx1_of_32768.ply"
    p_nan_32k.write_bytes(hdr_32k + good_row + nan_pos_row + good_row * (n_verts - 2))
    _assert_both_reject(p_nan_32k, "non-finite")

    # Astra Case 2: NaN f_rest_0 in a single-vertex SH3 file -> MUST be rejected by BOTH validators!
    sh3_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        + "".join(f"property float f_rest_{i}\n" for i in range(45))
        + "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    sh3_vals_bad = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3] + [float("nan")] + [0.0] * 44 + [1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0]
    p_nan_sh3 = tmp_path / "nan_f_rest_0_sh3.ply"
    p_nan_sh3.write_bytes(sh3_hdr + struct.pack("<59f", *sh3_vals_bad))
    _assert_both_reject(p_nan_sh3, "non-finite")

    # Valid SH3 passes BOTH validators with sh_degree == 3.
    sh3_vals_ok = [0.0, 0.0, 0.0, 0.1, 0.2, 0.3] + [0.0] * 45 + [1.0, -2.0, -2.0, -2.0, 1.0, 0.0, 0.0, 0.0]
    p_ok_sh3 = tmp_path / "valid_sh3.ply"
    p_ok_sh3.write_bytes(sh3_hdr + struct.pack("<59f", *sh3_vals_ok))
    i1, i2 = _validate_both(p_ok_sh3)
    assert i1.sh_degree == 3 and i2["sh_degree"] == 3

    # Duplicate property name rejected by BOTH.
    dup_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    p_dup = tmp_path / "dup_prop.ply"
    p_dup.write_bytes(dup_hdr + struct.pack("<15f", *([0.0] * 15)))
    _assert_both_reject(p_dup, "Duplicate PLY property")

    # Non-float32 vertex property rejected by BOTH.
    dbl_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property double x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    p_dbl = tmp_path / "double_prop.ply"
    p_dbl.write_bytes(dbl_hdr + struct.pack("<d13f", *([0.0] * 14)))
    _assert_both_reject(p_dbl, "float/float32")

    # Multiple elements rejected by BOTH.
    multi_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "element extra 1\nproperty float foo\n"
        "end_header\n"
    ).encode("ascii")
    p_multi = tmp_path / "multi_elem.ply"
    p_multi.write_bytes(multi_hdr + struct.pack("<15f", *([0.0] * 15)))
    _assert_both_reject(p_multi, "Unsupported PLY element")

    # Invalid f_rest_* count (6) and non-contiguous f_rest_* indices rejected by BOTH.
    bad_cnt_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        + "".join(f"property float f_rest_{i}\n" for i in range(6))
        + "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    p_bad_cnt = tmp_path / "bad_rest_count.ply"
    p_bad_cnt.write_bytes(bad_cnt_hdr + struct.pack("<20f", *([0.0] * 20)))
    _assert_both_reject(p_bad_cnt, r"Unsupported f_rest_\* count")

    non_contig_hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        + "".join(f"property float f_rest_{i}\n" for i in (0, 1, 2, 3, 4, 5, 6, 7, 99))
        + "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    p_non_contig = tmp_path / "non_contig_rest.ply"
    p_non_contig.write_bytes(non_contig_hdr + struct.pack("<23f", *([0.0] * 23)))
    _assert_both_reject(p_non_contig, "Non-contiguous")


def test_oom_backoff_smaller_active_region_fallback_both_runners():
    # Both refine.run_with_oom_resolution_backoff and remote_payload._run_with_oom_backoff
    # must halve down to 512px and then invoke the chunked-camera/smaller-active-region fallback.
    for backoff_fn in (run_with_oom_resolution_backoff, remote_payload._run_with_oom_backoff):
        tried: list[int] = []
        fallback_calls: list[int] = []
        warned_fallback: list[int] = []

        def _always_oom(res: int) -> str:
            tried.append(res)
            raise RuntimeError("CUDA out of memory")

        def _fallback_ok(res: int) -> str:
            fallback_calls.append(res)
            return f"fallback@{res}"

        kwargs: dict[str, Any] = {
            "initial_resolution": 1600,
            "min_resolution": 512,
            "fallback_fn": _fallback_ok,
            "on_fallback": lambda r: warned_fallback.append(r),
        }
        if backoff_fn is run_with_oom_resolution_backoff:
            kwargs["clear_cache"] = lambda: None

        out, final_res = backoff_fn(_always_oom, **kwargs)
        assert out == "fallback@512"
        assert final_res == 512
        assert tried == [1600, 800, 512]
        assert fallback_calls == [512]
        assert warned_fallback == [512]

        # If fallback also OOMs, fails cleanly mentioning fallback and never truncating parent splats.
        with pytest.raises(RuntimeError, match="smaller-active-region/chunked-camera fallback"):
            backoff_fn(
                _always_oom,
                initial_resolution=512,
                min_resolution=512,
                fallback_fn=lambda r: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
            )


def test_raw_exceptions_and_remote_events_redact_secrets(tmp_path: Path, monkeypatch, capsys):
    # 1. JobRunner._run_wrapper redacts secrets from uncaught execute() exceptions.
    store = JobStore(tmp_path / "redact-runner")
    rec, _ = store.create_or_get_job(
        {
            "jobId": "redact-job-1",
            "stage": "train",
            "attemptId": "att-1",
            "sourceCaptureId": "cap-1",
            "files": [],
        }
    )

    class ExplodingRunner(JobRunner):
        provider_name = "test-exploder"

        def execute(self, rec, cancel_ev):
            raise RuntimeError(
                "Proxy error https://x.colab/?colab-runtime-proxy-token=SECRET_JWT "
                "with Authorization: Bearer SECRET_TOKEN"
            )

    runner = ExplodingRunner(store)
    runner.start(rec.job_id)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        cur = store.get_job(rec.job_id)
        if cur and cur.state == "failed":
            break
        time.sleep(0.02)

    cur = store.get_job(rec.job_id)
    assert cur is not None and cur.state == "failed"
    assert "SECRET_JWT" not in (cur.message or "")
    assert "SECRET_TOKEN" not in (cur.message or "")
    assert "[REDACTED]" in (cur.message or "")
    assert cur.result is not None
    assert "SECRET_JWT" not in cur.result["message"]
    assert "SECRET_TOKEN" not in cur.result["message"]
    events_text = store.events_log_path(rec.job_id).read_text(encoding="utf-8")
    assert "SECRET_JWT" not in events_text
    assert "SECRET_TOKEN" not in events_text
    assert "[REDACTED]" in events_text

    # 2. remote_payload.main() redacts secrets from caught exceptions before emitting failed event.
    in_dir = tmp_path / "rp_in"
    out_dir = tmp_path / "rp_out"
    in_dir.mkdir()
    out_dir.mkdir()
    monkeypatch.setattr(remote_payload, "INPUT_DIR", in_dir)
    monkeypatch.setattr(remote_payload, "OUT_DIR", out_dir)
    monkeypatch.setattr(remote_payload, "EVENTS_PATH", out_dir / "events.jsonl")
    monkeypatch.setattr(remote_payload, "DONE_PATH", out_dir / "DONE")
    monkeypatch.setattr(
        remote_payload,
        "run_train",
        lambda _sub: (_ for _ in ()).throw(
            RuntimeError("Failed https://h/?colab-runtime-proxy-token=SECRET_JWT Bearer SECRET_TOKEN")
        ),
    )
    (in_dir / "submission.json").write_text(json.dumps({"stage": "train"}), encoding="utf-8")
    with pytest.raises(SystemExit) as exit_info:
        remote_payload.main()
    assert exit_info.value.code == 1
    captured = capsys.readouterr()
    assert "SECRET_JWT" not in captured.out and "SECRET_TOKEN" not in captured.out
    assert "SECRET_JWT" not in captured.err and "SECRET_TOKEN" not in captured.err
    assert "[REDACTED]" in captured.err
    assert "[REDACTED]]" not in captured.err
    rp_events = (out_dir / "events.jsonl").read_text(encoding="utf-8")
    assert "SECRET_JWT" not in rp_events
    assert "SECRET_TOKEN" not in rp_events
    assert "[REDACTED]]" not in rp_events
    assert rp_events.count("[REDACTED]") >= 2

    # 3. ColabBridgeRunner redacts secrets in forwarded remote failed events too.
    store_cb = JobStore(tmp_path / "redact-cb")
    rec_cb, _ = store_cb.create_or_get_job(
        {
            "jobId": "redact-cb-1",
            "stage": "train",
            "attemptId": "att-cb",
            "sourceCaptureId": "cap-cb",
            "files": [],
        }
    )

    def fake_colab_secret(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        if len(args) > 1 and args[1] == "exec" and "_colab_poll.py" in args[-1]:
            ev = {
                "kind": "failed",
                "phase": "failed",
                "detail": "Remote error ?colab-runtime-proxy-token=SECRET_JWT Bearer SECRET_TOKEN",
            }
            return subprocess.CompletedProcess(
                args, 0, "SPLAT_POLL_JSON:" + json.dumps({"events": [ev], "finished": True}), ""
            )
        return subprocess.CompletedProcess(args, 0, "OK", "")

    cb_runner = ColabBridgeRunner(
        store_cb,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01),
        command_runner=fake_colab_secret,
    )
    cb_runner.start(rec_cb.job_id)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur_cb = store_cb.get_job(rec_cb.job_id)
        if cur_cb and cur_cb.state == "failed":
            break
        time.sleep(0.02)

    cur_cb = store_cb.get_job(rec_cb.job_id)
    assert cur_cb is not None and cur_cb.state == "failed"
    assert "SECRET_JWT" not in (cur_cb.message or "")
    assert "SECRET_TOKEN" not in (cur_cb.message or "")
    cb_events = store_cb.events_log_path(rec_cb.job_id).read_text(encoding="utf-8")
    assert "SECRET_JWT" not in cb_events
    assert "SECRET_TOKEN" not in cb_events
    assert "[REDACTED]" in cb_events


def test_distorted_cameras_undistorted_to_pinhole_or_rejected(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(remote_payload, "OUT_DIR", tmp_path / "rp_out")
    monkeypatch.setattr(remote_payload, "EVENTS_PATH", tmp_path / "rp_out" / "events.jsonl")

    class FakeCamera:
        def __init__(self, model: str, params: list[float]):
            self.model = model
            self.params = params

    class FakeImage:
        def __init__(self, name: str, camera_id: int = 1):
            self.name = name
            self.camera_id = camera_id

    class FakeReconstruction:
        def __init__(self, cams: dict[int, FakeCamera], imgs: dict[int, FakeImage]):
            self.cameras = cams
            self.images = imgs

        def num_reg_images(self) -> int:
            return len(self.images)

    # Strict pinhole intrinsics rejects SIMPLE_RADIAL directly.
    rad_cam = FakeCamera("SIMPLE_RADIAL", [1000.0, 640.0, 360.0, -0.05])
    with pytest.raises(ValueError, match="must be undistorted to PINHOLE"):
        _camera_intrinsics(rad_cam, 1280, 720, strict_pinhole=True)
    with pytest.raises(ValueError, match="must be undistorted to PINHOLE"):
        remote_payload._cam_intr_pinhole(rad_cam, 1280, 720)

    # Setup fake capture + sparse dir.
    images_dir = tmp_path / "capture"
    sparse_dir = tmp_path / "sparse"
    images_dir.mkdir()
    sparse_dir.mkdir()
    (images_dir / "img_001.jpg").write_bytes(b"fake")
    (sparse_dir / "cameras.bin").write_bytes(b"fake")

    undistort_called: list[tuple[str, str, str]] = []

    class FakePycolmapOK:
        def Reconstruction(self, path: str):
            if "undistorted" in path:
                return FakeReconstruction(
                    {1: FakeCamera("PINHOLE", [1000.0, 1000.0, 640.0, 360.0])},
                    {1: FakeImage("img_001.jpg", 1)},
                )
            return FakeReconstruction(
                {1: FakeCamera("SIMPLE_RADIAL", [1000.0, 640.0, 360.0, -0.05])},
                {1: FakeImage("img_001.jpg", 1)},
            )

        def undistort_images(self, out_dir: str, sp_dir: str, im_dir: str):
            undistort_called.append((out_dir, sp_dir, im_dir))
            out_p = Path(out_dir)
            (out_p / "sparse").mkdir(parents=True, exist_ok=True)
            (out_p / "sparse" / "cameras.bin").write_bytes(b"pinhole")
            (out_p / "images").mkdir(parents=True, exist_ok=True)
            (out_p / "images" / "img_001.jpg").write_bytes(b"undistorted")

    # Both runners.py and remote_payload.py undistort SIMPLE_RADIAL -> PINHOLE.
    m1, d1 = _undistort_colmap_to_pinhole(
        FakePycolmapOK(), sparse_dir, images_dir, tmp_path / "undistorted_1"
    )
    assert str(m1.cameras[1].model) == "PINHOLE"
    assert d1 == tmp_path / "undistorted_1" / "images"

    m2, d2 = remote_payload._undistort_colmap_to_pinhole(
        FakePycolmapOK(), sparse_dir, images_dir, tmp_path / "undistorted_2"
    )
    assert str(m2.cameras[1].model) == "PINHOLE"
    assert d2 == tmp_path / "undistorted_2" / "images"
    assert len(undistort_called) == 2

    # When undistort_images fails or is unavailable, BOTH fail clearly instead of treating distorted cameras as pinhole.
    class FakePycolmapNoUndistort:
        def Reconstruction(self, _path: str):
            return FakeReconstruction(
                {1: FakeCamera("OPENCV", [1000.0, 1000.0, 640.0, 360.0, -0.1, 0.01, 0.0, 0.0])},
                {1: FakeImage("img_001.jpg", 1)},
            )

    with pytest.raises(RuntimeError, match="undistort_images is unavailable"):
        _undistort_colmap_to_pinhole(
            FakePycolmapNoUndistort(), sparse_dir, images_dir, tmp_path / "und_fail_1"
        )
    with pytest.raises(RuntimeError, match="undistort_images is unavailable"):
        remote_payload._undistort_colmap_to_pinhole(
            FakePycolmapNoUndistort(), sparse_dir, images_dir, tmp_path / "und_fail_2"
        )


def test_short_round_bresenham_schedule_uses_enhanced_every_round():
    # 3 rounds x 50 steps at anchorRealViewWeight=0.7 -> 35 real (70%) and 15 enhanced (30%) in EVERY round!
    for sched_fn in (should_use_real_view, remote_payload._should_use_real_view):
        global_step = 0
        for round_idx in range(3):
            real_count = 0
            enh_count = 0
            for local_step in range(50):
                if sched_fn(global_step + local_step, 0.7, has_enhanced_views=True):
                    real_count += 1
                else:
                    enh_count += 1
            global_step += 50
            assert real_count == 35, f"round {round_idx}: expected 35 real steps, got {real_count}"
            assert enh_count == 15, f"round {round_idx}: expected 15 enhanced steps, got {enh_count}"

        # Edge cases: weight=0.0 -> all enhanced; weight=1.0 -> all real; no enhanced views -> all real.
        assert all(not sched_fn(k, 0.0, has_enhanced_views=True) for k in range(20))
        assert all(sched_fn(k, 1.0, has_enhanced_views=True) for k in range(20))
        assert all(sched_fn(k, 0.5, has_enhanced_views=False) for k in range(20))


def test_colab_stop_failure_emits_warning_and_records_unresolved(tmp_path: Path):
    from splat_compute_worker.colab_bridge import load_owned_sessions

    store = JobStore(tmp_path / "stop-fail")
    rec, _ = store.create_or_get_job(
        {
            "jobId": "stop-fail-job",
            "stage": "train",
            "attemptId": "att-sf",
            "sourceCaptureId": "cap-sf",
            "files": [],
        }
    )
    logged: list[dict[str, Any]] = []

    def fake_colab_stop_fails(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        sub = args[1] if len(args) > 1 else ""
        if sub == "exec" and "_colab_poll.py" in args[-1]:
            return subprocess.CompletedProcess(
                args,
                0,
                'SPLAT_POLL_JSON:{"events":[{"kind":"finished","phase":"completed","detail":"Done"}],"finished":true}',
                "",
            )
        if sub == "stop":
            return subprocess.CompletedProcess(args, 1, "", "503 backend unavailable")
        if sub == "sessions":
            # Session is still alive on server -> must remain unresolved!
            sess = next(iter(load_owned_sessions(store.data_dir).keys()), "splat-unknown")
            return subprocess.CompletedProcess(args, 0, f"Active sessions:\n  {sess} (L4)\n", "")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01),
        command_runner=fake_colab_stop_fails,
    )
    runner.log_event = logged.append
    runner.start(rec.job_id)

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur = store.get_job(rec.job_id)
        if cur and cur.state in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.02)

    cur = store.get_job(rec.job_id)
    assert cur is not None and cur.state == "succeeded"

    # Explicit warning event emitted BEFORE terminal finished event.
    events = store.read_events_after(rec.job_id, 0)
    warn_evs = [e for e in events if e.get("kind") == "warning" and e.get("subphase") == "colab:stop_failed"]
    assert len(warn_evs) == 1
    assert "unresolved" in warn_evs[0]["detail"]
    assert "colab stop -s" in warn_evs[0]["detail"]
    assert warn_evs[0]["sequence"] < events[-1]["sequence"]

    # Structured log event recorded.
    assert any(ev.get("event") == "colab_stop_failed" and ev.get("unresolved") is True for ev in logged)

    # owned_sessions.json retains the unresolved session.
    owned = load_owned_sessions(store.data_dir)
    assert len(owned) == 1
    only_entry = next(iter(owned.values()))
    assert only_entry["state"] == "unresolved"
    assert only_entry["jobId"] == rec.job_id


def test_legacy_numeric_string_byte_count_coercion_vs_strict_refine(tmp_path: Path):
    store = JobStore(tmp_path / "legacy-coerce")
    blob = b"hello-world"
    sha = sha256_bytes(blob)

    # Create legacy train job with integer byteCount, then resubmit with numeric string "11" -> idempotent match!
    rec1, created1 = store.create_or_get_job(
        {
            "jobId": "legacy-coerce-1",
            "stage": "train",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "files": [{"role": "capture", "relativePath": "f.jpg", "byteCount": 11, "sha256": sha}],
        }
    )
    assert created1 is True
    rec2, created2 = store.create_or_get_job(
        {
            "jobId": "legacy-coerce-1",
            "stage": "train",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "files": [{"role": "capture", "relativePath": "f.jpg", "byteCount": "11", "sha256": sha}],
        }
    )
    assert created2 is False and rec2.job_id == rec1.job_id

    # stage='refine' MUST strictly reject string byteCount!
    ply = _make_valid_ply_bytes(4)
    with pytest.raises(ValueError, match="byteCount must be an integer"):
        validate_job_submission(
            {
                "stage": "refine",
                "attemptId": "a1",
                "sourceCaptureId": "c1",
                "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
                "files": [
                    {
                        "role": "splat",
                        "relativePath": "p.ply",
                        "byteCount": str(len(ply)),
                        "sha256": sha256_bytes(ply),
                    }
                ],
            }
        )


def test_difix_ref_revision_pin_and_runtime_revalidation(tmp_path: Path, monkeypatch):
    from splat_compute_worker import runners

    # Default revision is a pinned 40-hex commit SHA.
    monkeypatch.delenv("SPLAT_DIFIX_REF_REVISION", raising=False)
    assert len(DIFIX_REF_HF_REVISION) == 40
    assert all(ch in "0123456789abcdef" for ch in DIFIX_REF_HF_REVISION)
    assert DifixRefEnhancer().hf_revision == DIFIX_REF_HF_REVISION
    assert remote_payload.DIFIX_REF_HF_REVISION == DIFIX_REF_HF_REVISION

    # Env override and explicit override work.
    monkeypatch.setenv("SPLAT_DIFIX_REF_REVISION", "deadbeef" * 5)
    assert resolve_difix_ref_revision() == "deadbeef" * 5
    assert DifixRefEnhancer().hf_revision == "deadbeef" * 5
    assert DifixRefEnhancer(hf_revision="12345678" * 5).hf_revision == "12345678" * 5

    # Verify DifixRefEnhancer.load() forwards pinned revision and enables low_vram slicing when requested.
    import sys
    import types

    recorded_load: dict[str, Any] = {"slicing": []}

    class FakePipe:
        def to(self, dev: str) -> None:
            recorded_load["device"] = dev

        def enable_attention_slicing(self) -> None:
            recorded_load["slicing"].append("attention")

        def enable_vae_slicing(self) -> None:
            recorded_load["slicing"].append("vae_slicing")

        def enable_vae_tiling(self) -> None:
            recorded_load["slicing"].append("vae_tiling")

        def set_progress_bar_config(self, disable: bool = True) -> None:
            recorded_load["progress_disabled"] = disable

    class FakeDiffusionPipeline:
        @classmethod
        def from_pretrained(cls, repo_id: str, **kwargs: Any) -> FakePipe:
            recorded_load["cls"] = cls
            recorded_load["repo_id"] = repo_id
            recorded_load["kwargs"] = kwargs
            return FakePipe()

    class FakeVaeImageProcessor:
        def __init__(self, vae_scale_factor: int = 8) -> None:
            self.vae_scale_factor = vae_scale_factor

    class FakeDDPMScheduler:
        pass

    class FakeCLIPTextModel:
        pass

    class FakeCLIPTokenizer:
        pass

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    fake_diffusers = types.SimpleNamespace(
        DiffusionPipeline=FakeDiffusionPipeline,
        DDPMScheduler=FakeDDPMScheduler,
        VaeImageProcessor=FakeVaeImageProcessor,
    )
    fake_transformers = types.SimpleNamespace(
        CLIPTextModel=FakeCLIPTextModel,
        CLIPTokenizer=FakeCLIPTokenizer,
    )
    fake_peft = types.SimpleNamespace(LoraConfig=object)
    fake_einops = types.SimpleNamespace(rearrange=lambda x, *a, **kw: x)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unet_2d_condition", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unet_2d_blocks", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "einops", fake_einops)

    enh = DifixRefEnhancer(hf_revision=DIFIX_REF_HF_REVISION)
    enh.load(device="cuda", dtype="bfloat16", low_vram=True)
    assert recorded_load["cls"].__name__ == "DifixPipeline"
    assert recorded_load["cls"] is not FakeDiffusionPipeline
    assert recorded_load["repo_id"] == "nvidia/difix_ref"
    assert recorded_load["kwargs"]["revision"] == DIFIX_REF_HF_REVISION
    assert recorded_load["kwargs"]["trust_remote_code"] is True
    assert recorded_load["slicing"] == ["attention", "vae_slicing", "vae_tiling"]
    enh.unload()

    # LocalCUDARunner revalidates enhancer availability at job start.
    store = JobStore(tmp_path / "reval-cuda")
    ply = _make_valid_ply_bytes(4)
    rec, _ = store.create_or_get_job(
        {
            "jobId": "reval-1",
            "stage": "refine",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "refineConfig": {"mode": "repair_artifacts", "model": "difix_ref"},
            "files": [
                {"role": "splat", "relativePath": "p.ply", "byteCount": len(ply), "sha256": sha256_bytes(ply)},
                {"role": "capture", "relativePath": "img.jpg", "byteCount": 4, "sha256": sha256_bytes(b"1234")},
                {"role": "reconstruction", "relativePath": "r.tar", "byteCount": 4, "sha256": sha256_bytes(b"5678")},
            ],
        },
        allowed_refine_models=("difix_ref",),
    )
    monkeypatch.setattr(runners, "is_cuda_enhancer_installed", lambda _m: False)
    cuda_runner = LocalCUDARunner(store, enabled_refine_models=("difix_ref",))
    with pytest.raises(RuntimeError, match="not available on this CUDA worker"):
        cuda_runner._run_refine(rec, threading.Event())

    # ColabBridgeRunner rejects unimplemented 'genfusion' BEFORE calling `colab new`.
    rec_gf, _ = store.create_or_get_job(
        {
            "jobId": "reval-gf",
            "stage": "refine",
            "attemptId": "a2",
            "sourceCaptureId": "c2",
            "refineConfig": {"mode": "repair_artifacts", "model": "genfusion"},
            "files": [
                {"role": "splat", "relativePath": "p.ply", "byteCount": len(ply), "sha256": sha256_bytes(ply)},
                {"role": "capture", "relativePath": "img.jpg", "byteCount": 4, "sha256": sha256_bytes(b"1234")},
                {"role": "reconstruction", "relativePath": "r.tar", "byteCount": 4, "sha256": sha256_bytes(b"5678")},
            ],
        },
        allowed_refine_models=("genfusion",),
    )
    colab_called = {"n": 0}
    cb_runner = ColabBridgeRunner(
        store,
        command_runner=lambda args, timeout: (
            colab_called.__setitem__("n", colab_called["n"] + 1)
            or subprocess.CompletedProcess(args, 0, "OK", "")
        ),
    )
    with pytest.raises(RuntimeError, match="not implemented on Colab runtime"):
        cb_runner.execute(rec_gf, threading.Event())
    assert colab_called["n"] == 0


def test_http_v1_spec_difix_ref_doc_example_matches_validation():
    import re

    spec_path = Path(__file__).resolve().parent.parent / "docs/http-v1-spec.md"
    text = spec_path.read_text(encoding="utf-8")
    section = text.split('#### `stage: "refine"` Submission', 1)[1]
    match = re.search(r"```json\s*(\{.*?\})\s*```", section, re.DOTALL)
    assert match is not None, "Expected refine JSON example in docs/http-v1-spec.md"
    example = json.loads(match.group(1))
    for f in example["files"]:
        if f["sha256"] == "...":
            f["sha256"] = "0" * 64
    normalized = validate_job_submission(example, allowed_refine_models=("difix_ref",))
    roles = {f["role"] for f in normalized["files"]}
    assert roles == {"splat", "capture", "reconstruction"}
    assert normalized["refineConfig"]["model"] == "difix_ref"


# ---------------------------------------------------------------------------
# 8. Astra Round 2 Regression Tests (All 6 Findings)
# ---------------------------------------------------------------------------


def test_difix_pipeline_loader_invocation_and_capability_gate(monkeypatch):
    import contextlib
    import sys
    import types

    # Lightweight fake tensor supporting concat, indexing, arithmetic, and .to().
    class FakeTensor:
        def __init__(self, rows: list[list[float]]) -> None:
            self.rows = [list(r) for r in rows]

        @property
        def shape(self) -> tuple[int, int]:
            return (len(self.rows), len(self.rows[0]) if self.rows else 0)

        def to(self, *args: Any, **kwargs: Any) -> "FakeTensor":
            return self

        def __mul__(self, scalar: float) -> "FakeTensor":
            return FakeTensor([[v * scalar for v in r] for r in self.rows])

        def __truediv__(self, scalar: float) -> "FakeTensor":
            return FakeTensor([[v / scalar for v in r] for r in self.rows])

        def __getitem__(self, sl: Any) -> "FakeTensor":
            res = self.rows[sl]
            return FakeTensor(res if isinstance(res, list) and res and isinstance(res[0], list) else [res])

    def _fake_cat(tensors: list[FakeTensor], dim: int = 0) -> FakeTensor:
        assert dim == 0
        merged: list[list[float]] = []
        for t in tensors:
            merged.extend(t.rows)
        return FakeTensor(merged)

    recorded: dict[str, Any] = {}

    class FakeDiffusionPipeline:
        @classmethod
        def from_pretrained(cls, repo_id: str, **kwargs: Any) -> Any:
            # Generic DiffusionPipeline.from_pretrained would crash on unknown _class_name="DifixPipeline"!
            if cls is FakeDiffusionPipeline:
                raise AttributeError("module 'diffusers' has no attribute 'DifixPipeline'")
            recorded["from_pretrained_cls"] = cls
            recorded["repo_id"] = repo_id
            recorded["kwargs"] = kwargs
            return cls(
                vae=fake_vae,
                text_encoder=fake_text_encoder,
                tokenizer=fake_tokenizer,
                unet=fake_unet,
                scheduler=fake_scheduler,
            )

        def to(self, device: str) -> Any:
            self._execution_device = device
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            recorded["progress_disabled"] = disable

    class FakeVaeImageProcessor:
        def __init__(self, vae_scale_factor: int = 8) -> None:
            self.vae_scale_factor = vae_scale_factor

        def preprocess(self, image: Any) -> FakeTensor:
            return FakeTensor([[float(image)]])

        def postprocess(self, tensor: FakeTensor, output_type: str = "pil", do_denormalize: Any = None) -> list[str]:
            recorded["postprocess_batch"] = tensor.shape[0]
            return [f"enhanced:{r[0]:.2f}" for r in tensor.rows]

    class FakeDDPMScheduler:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(steps_offset=1, clip_sample=False)
            self.timesteps: list[int] = []

        def set_timesteps(self, timesteps: list[int] | None = None, device: Any = None, **kw: Any) -> None:
            self.timesteps = list(timesteps or [199])

        def scale_model_input(self, latents: FakeTensor, t: int) -> FakeTensor:
            return latents

        def step(self, noise_pred: FakeTensor, t: int, latents: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
            recorded["sched_step_batch"] = latents.shape[0]
            recorded["sched_timestep"] = t
            return (latents,)

    class FakeVAE:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(block_out_channels=(128, 256, 512, 512), scaling_factor=0.5)
            self.dtype = "fp32"
            self.encoder = types.SimpleNamespace(current_down_blocks=[])
            self.decoder = types.SimpleNamespace(incoming_skip_acts=None)

        def encode(self, x: FakeTensor) -> Any:
            recorded["vae_encode_batch"] = x.shape[0]
            # Store 2-item down blocks matching concat([image, ref_image])
            self.encoder.current_down_blocks = [FakeTensor([[10.0], [20.0]])]
            return types.SimpleNamespace(latents=x)

        def decode(self, z: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
            recorded["vae_decode_batch"] = z.shape[0]
            recorded["decoder_skip_batches"] = [b.shape[0] for b in self.decoder.incoming_skip_acts]
            return (z,)

    class FakeUNet:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(sample_size=64)
            self.dtype = "bf16"
            self.device = "cuda"

        def __call__(self, latents: FakeTensor, t: int, encoder_hidden_states: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
            recorded["unet_latent_batch"] = latents.shape[0]
            recorded["unet_prompt_batch"] = encoder_hidden_states.shape[0]
            return (latents,)

    class FakeTokenizer:
        model_max_length = 77

        def __call__(self, prompts: Any, **kw: Any) -> Any:
            return types.SimpleNamespace(input_ids=FakeTensor([[1.0]]))

    fake_vae = FakeVAE()
    fake_unet = FakeUNet()
    fake_scheduler = FakeDDPMScheduler()
    fake_text_encoder = lambda ids: (FakeTensor([[1.0]]),)
    fake_tokenizer = FakeTokenizer()

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cat=_fake_cat,
        tensor=lambda vals, **kw: list(vals),
        inference_mode=lambda: contextlib.nullcontext(),
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None),
    )
    fake_gsplat = types.SimpleNamespace(rasterization=lambda **kw: None)
    fake_transformers = types.SimpleNamespace(CLIPTextModel=type("CLIPTextModel", (), {}), CLIPTokenizer=type("CLIPTokenizer", (), {}))
    fake_peft = types.SimpleNamespace(LoraConfig=type("LoraConfig", (), {}))
    fake_diffusers_full = types.SimpleNamespace(
        DiffusionPipeline=FakeDiffusionPipeline,
        DDPMScheduler=FakeDDPMScheduler,
        VaeImageProcessor=FakeVaeImageProcessor,
    )

    # 1. Incomplete diffusers (ONLY DiffusionPipeline, missing VaeImageProcessor/DDPMScheduler) -> False!
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "gsplat", fake_gsplat)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "diffusers", types.SimpleNamespace(DiffusionPipeline=FakeDiffusionPipeline))
    assert is_cuda_enhancer_installed("difix_ref") is False

    # 2. Missing peft -> False!
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers_full)
    monkeypatch.delitem(sys.modules, "peft", raising=False)
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace())
    assert is_cuda_enhancer_installed("difix_ref") is False

    # 3. Missing transformers CLIPTokenizer -> False!
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(CLIPTextModel=object))
    assert is_cuda_enhancer_installed("difix_ref") is False

    # 4. CUDA unavailable -> False!
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(fake_torch.cuda, "is_available", lambda: False)
    assert is_cuda_enhancer_installed("difix_ref") is False

    # 4b. Incompatible diffusers lacking both legacy and modern UNet blocks modules -> False!
    monkeypatch.setattr(fake_torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "einops", types.SimpleNamespace(rearrange=lambda x, *a, **kw: x))
    monkeypatch.delitem(sys.modules, "diffusers.models.unet_2d_condition", raising=False)
    monkeypatch.delitem(sys.modules, "diffusers.models.unet_2d_blocks", raising=False)
    monkeypatch.delitem(sys.modules, "diffusers.models.unets.unet_2d_blocks", raising=False)
    assert is_cuda_enhancer_installed("difix_ref") is False

    # 4c. Missing einops -> False!
    monkeypatch.setitem(sys.modules, "diffusers.models", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unet_2d_condition", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "diffusers.models.unet_2d_blocks", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "einops", None)
    assert is_cuda_enhancer_installed("difix_ref") is False

    # 5. All components + legacy diffusers UNet modules + einops + CUDA available -> True, and register_modules checks __module__!
    monkeypatch.setitem(sys.modules, "einops", types.SimpleNamespace(rearrange=lambda x, *a, **kw: x))

    def _strict_register(self: Any, **kwargs: Any) -> None:
        for name, mod in kwargs.items():
            if mod is not None:
                # Real diffusers inspects module.__module__ / type(module).__module__!
                assert hasattr(mod, "__module__") and isinstance(mod.__module__, str), f"{name} missing __module__"
            setattr(self, name, mod)

    monkeypatch.setattr(FakeDiffusionPipeline, "register_modules", _strict_register, raising=False)
    assert is_cuda_enhancer_installed("difix_ref") is True

    # Confirm both refine.get_difix_pipeline_class and remote_payload._get_difix_pipeline_class return DifixPipeline.
    assert get_difix_pipeline_class().__name__ == "DifixPipeline"
    assert remote_payload._get_difix_pipeline_class().__name__ == "DifixPipeline"

    enh = DifixRefEnhancer()
    enh.load(device="cuda", dtype="bfloat16")
    assert recorded["from_pretrained_cls"].__name__ == "DifixPipeline"
    assert recorded["from_pretrained_cls"] is not FakeDiffusionPipeline
    result = enh.enhance_view(rendered_image=7.0, reference_image=9.0, strength="balanced")
    assert result == "enhanced:7.00"
    assert recorded["vae_encode_batch"] == 2
    assert recorded["unet_latent_batch"] == 2
    assert recorded["unet_prompt_batch"] == 2
    assert recorded["sched_timestep"] == 199
    assert recorded["vae_decode_batch"] == 1
    assert recorded["decoder_skip_batches"] == [1]
    assert recorded["postprocess_batch"] == 1
    enh.unload()

    # Also verify remote_payload DifixPipeline __call__ directly.
    rp_cls = remote_payload._get_difix_pipeline_class()
    rp_pipe = rp_cls.from_pretrained("nvidia/difix_ref", revision=DIFIX_REF_HF_REVISION, trust_remote_code=True)
    rp_out = rp_pipe(prompt="remove degradation", image=3.0, ref_image=5.0, num_inference_steps=1, timesteps=[199], guidance_scale=0.0)
    assert rp_out.images == ["enhanced:3.00"]


def test_oom_backoff_weakref_zero_live_refs_before_retry_and_fallback():
    import weakref

    class TrackedGPUTensor:
        def __init__(self, tag: str) -> None:
            self.tag = tag

    for backoff_fn in (run_with_oom_resolution_backoff, remote_payload._run_with_oom_backoff):
        refs: list[weakref.ReferenceType[TrackedGPUTensor]] = []
        live_at_retry_start: list[tuple[str, int]] = []

        def _failing_phase(res: int) -> str:
            # Verify ALL previous failed attempts' objects have 0 live references BEFORE this retry executes!
            live_count = sum(1 for r in refs if r() is not None)
            live_at_retry_start.append((f"main@{res}", live_count))
            gpu_buf = TrackedGPUTensor(f"main@{res}")
            refs.append(weakref.ref(gpu_buf))
            raise RuntimeError("CUDA out of memory")

        def _fallback_phase(res: int) -> str:
            live_count = sum(1 for r in refs if r() is not None)
            live_at_retry_start.append((f"fallback@{res}", live_count))
            fb_buf = TrackedGPUTensor(f"fallback@{res}")
            refs.append(weakref.ref(fb_buf))
            return f"ok@{res}"

        out, final_res = backoff_fn(
            _failing_phase,
            initial_resolution=1600,
            min_resolution=512,
            fallback_fn=_fallback_phase,
        )
        assert out == "ok@512"
        assert final_res == 512
        assert live_at_retry_start == [
            ("main@1600", 0),
            ("main@800", 0),
            ("main@512", 0),
            ("fallback@512", 0),
        ]
        assert sum(1 for r in refs if r() is not None) == 0

        # Even if fallback also OOMs, its locals must have 0 live references once the final RuntimeError is raised.
        fb_refs: list[weakref.ReferenceType[TrackedGPUTensor]] = []

        def _oom_fallback(res: int) -> str:
            t = TrackedGPUTensor(f"fb_oom@{res}")
            fb_refs.append(weakref.ref(t))
            raise RuntimeError("CUDA out of memory")

        with pytest.raises(RuntimeError, match="smaller-active-region/chunked-camera fallback"):
            backoff_fn(
                _failing_phase,
                initial_resolution=512,
                min_resolution=512,
                fallback_fn=_oom_fallback,
            )
        assert sum(1 for r in fb_refs if r() is not None) == 0


def test_phase_a_render_fallback_uses_chunked_splats_and_lower_res(tmp_path: Path, monkeypatch):
    import contextlib
    import sys
    import types
    from splat_compute_worker import runners

    # Minimal pure-Python tensor supporting indexing, matmul, comparisons, clamping, and compositing.
    class MiniTensor:
        def __init__(self, data: Any) -> None:
            self.data = data

        @property
        def dtype(self) -> str:
            return "float32"

        @property
        def ndim(self) -> int:
            d = self.data
            n = 0
            while isinstance(d, list):
                n += 1
                if not d:
                    break
                d = d[0]
            return n

        @property
        def shape(self) -> tuple[int, ...]:
            dims: list[int] = []
            cur = self.data
            while isinstance(cur, list):
                dims.append(len(cur))
                if not cur:
                    break
                cur = cur[0]
            return tuple(dims)

        def numel(self) -> int:
            prod = 1
            for s in self.shape:
                prod *= s
            return prod

        def to(self, *args: Any, **kwargs: Any) -> "MiniTensor":
            return self

        def detach(self) -> "MiniTensor":
            return self

        def cpu(self) -> "MiniTensor":
            return self

        def numpy(self) -> Any:
            return self.data

        def float(self) -> "MiniTensor":
            return self

        @property
        def T(self) -> "MiniTensor":
            rows = self.data
            return MiniTensor([[rows[r][c] for r in range(len(rows))] for c in range(len(rows[0]))])

        def __matmul__(self, other: "MiniTensor") -> "MiniTensor":
            out = []
            for row in self.data:
                out.append([sum(row[k] * other.data[k][j] for k in range(len(row))) for j in range(len(other.data[0]))])
            return MiniTensor(out)

        def _map(self, other: Any, op: Any) -> "MiniTensor":
            def rec(a: Any, b: Any) -> Any:
                if isinstance(a, list):
                    if isinstance(b, list):
                        if len(b) == 1 and len(a) > 1:
                            return [rec(x, b[0]) for x in a]
                        if len(a) == 1 and len(b) > 1:
                            return [rec(a[0], y) for y in b]
                        return [rec(x, y) for x, y in zip(a, b)]
                    return [rec(x, b) for x in a]
                return op(a, b)

            b_val = other.data if isinstance(other, MiniTensor) else other
            return MiniTensor(rec(self.data, b_val))

        def __add__(self, other: Any) -> "MiniTensor":
            if isinstance(other, MiniTensor) and self.ndim == 2 and other.ndim == 1:
                return MiniTensor([[r[j] + other.data[j] for j in range(len(r))] for r in self.data])
            return self._map(other, lambda a, b: a + b)

        def __rsub__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: b - a)

        def __mul__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a * b)

        def __rmul__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: b * a)

        def __truediv__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a / b)

        def __gt__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a > b)

        def __ge__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a >= b)

        def __le__(self, other: Any) -> "MiniTensor":
            return self._map(other, lambda a, b: a <= b)

        def __and__(self, other: "MiniTensor") -> "MiniTensor":
            return self._map(other, lambda a, b: bool(a) and bool(b))

        def clamp(self, min: float | None = None, max: float | None = None) -> "MiniTensor":
            def c(v: float) -> float:
                if min is not None and v < min:
                    v = min
                if max is not None and v > max:
                    v = max
                return v

            return self._map(0.0, lambda a, _: c(a))

        def reshape(self, *shape: int) -> "MiniTensor":
            if shape == (-1,):
                flat: list[Any] = []
                def _f(x: Any) -> None:
                    if isinstance(x, list):
                        for item in x:
                            _f(item)
                    else:
                        flat.append(x)
                _f(self.data)
                return MiniTensor(flat)
            return self

        def unsqueeze(self, dim: int) -> "MiniTensor":
            if dim == -1:
                return MiniTensor([[[v] for v in row] for row in self.data])
            return self

        def squeeze(self, dim: int = -1) -> "MiniTensor":
            if dim == -1 and self.ndim == 3 and self.shape[2] == 1:
                return MiniTensor([[cell[0] for cell in row] for row in self.data])
            return self

        def __getitem__(self, idx: Any) -> "MiniTensor":
            if idx is None:
                return MiniTensor([self.data])
            if isinstance(idx, MiniTensor):
                return MiniTensor([self.data[int(i)] for i in idx.data])
            if isinstance(idx, tuple):
                r_idx, c_idx = idx
                rows = self.data[r_idx] if isinstance(r_idx, slice) else [self.data[r_idx]]
                if isinstance(c_idx, slice):
                    out = [r[c_idx] for r in rows]
                else:
                    out = [r[c_idx] for r in rows]
                return MiniTensor(out if isinstance(r_idx, slice) else out[0])
            return MiniTensor(self.data[idx])

    def _zeros(shape: tuple[int, ...], dtype: Any = None) -> MiniTensor:
        def build(dims: tuple[int, ...]) -> Any:
            if len(dims) == 1:
                return [0.0] * dims[0]
            return [build(dims[1:]) for _ in range(dims[0])]
        return MiniTensor(build(shape))

    def _ones(shape: tuple[int, ...], dtype: Any = None) -> MiniTensor:
        def build(dims: tuple[int, ...]) -> Any:
            if len(dims) == 1:
                return [1.0] * dims[0]
            return [build(dims[1:]) for _ in range(dims[0])]
        return MiniTensor(build(shape))

    fake_F = types.SimpleNamespace(normalize=lambda t, dim=-1: t)
    fake_torch = types.SimpleNamespace(
        float32="float32",
        uint8="uint8",
        nn=types.SimpleNamespace(functional=fake_F),
        tensor=lambda d, **kw: MiniTensor(d),
        zeros=_zeros,
        ones=_ones,
        nonzero=lambda mask, as_tuple=False: MiniTensor([[i] for i, v in enumerate(mask.data) if v]),
        argsort=lambda t, descending=False: MiniTensor(
            sorted(range(len(t.data)), key=lambda i: t.data[i], reverse=descending)
        ),
        exp=lambda t: t,
        sigmoid=lambda t: t,
        cat=lambda ts, dim=1: ts[0],
        no_grad=lambda: contextlib.nullcontext(),
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
    )

    rast_calls: list[dict[str, Any]] = []

    def _fake_rasterization(*, means: MiniTensor, width: int, height: int, **kw: Any) -> tuple[MiniTensor, MiniTensor, dict]:
        zs = [row[2] for row in means.data]
        rast_calls.append({"n": means.shape[0], "width": width, "height": height, "zs": zs})
        # Chunk with near depth (mean z < 5.5) outputs premultiplied red 0.4, alpha 0.5;
        # far chunk outputs premultiplied green 0.8, alpha 0.5.
        is_near = (sum(zs) / len(zs)) < 5.5
        rgb_pix = [0.4, 0.0, 0.0] if is_near else [0.0, 0.8, 0.0]
        ren = MiniTensor([[[list(rgb_pix) for _ in range(width)] for _ in range(height)]])
        alp = MiniTensor([[[[0.5] for _ in range(width)] for _ in range(height)]])
        return ren, alp, {}

    class FakeArr:
        def __init__(self, data: Any) -> None:
            self.data = data

        def astype(self, _dt: Any) -> "FakeArr":
            return self

        def __lt__(self, thresh: float) -> "FakeArr":
            flat = [v < thresh for row in self.data for v in row]
            return FakeArr(flat)

        def mean(self) -> float:
            return sum(1.0 for x in self.data if x) / max(1, len(self.data))

    class FakePILImg:
        def save(self, path: Path) -> None:
            Path(path).write_bytes(b"fake-png")

    fake_np = types.SimpleNamespace(
        float32="f32",
        save=lambda p, arr: Path(p).write_bytes(b"fake-npy"),
    )
    fake_pil = types.SimpleNamespace(Image=types.SimpleNamespace(fromarray=lambda arr: FakePILImg()))

    # Wrap MiniTensor.numpy so alpha_np supports `.astype(... ) < 0.5` `.mean()`.
    orig_numpy = MiniTensor.numpy
    monkeypatch.setattr(MiniTensor, "numpy", lambda self: FakeArr(orig_numpy(self)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_F)
    monkeypatch.setitem(sys.modules, "gsplat", types.SimpleNamespace(rasterization=_fake_rasterization))
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)

    # 10 splats in front of camera at depths z=1..10 (unsorted order).
    depths = [9.0, 2.0, 7.0, 1.0, 10.0, 4.0, 8.0, 3.0, 6.0, 5.0]
    cpu_params = {
        "means": MiniTensor([[0.0, 0.0, z] for z in depths]),
        "quats": MiniTensor([[1.0, 0.0, 0.0, 0.0] for _ in depths]),
        "scales": MiniTensor([[0.0, 0.0, 0.0] for _ in depths]),
        "opacities": MiniTensor([0.5 for _ in depths]),
        "sh0": MiniTensor([[[0.5, 0.5, 0.5]] for _ in depths]),
        "shN": MiniTensor([[] for _ in depths]),
    }
    cand = {
        "id": "c0",
        "worldToCamera": _identity_w2c(),
        "width": 512,
        "height": 32,
        "fx": 500.0,
        "fy": 500.0,
        "cx": 256.0,
        "cy": 16.0,
    }

    # Test BOTH runners._cuda_phase_a_render_helper and remote_payload._refine_phase_a_render in fallback mode!
    for label, fn in (
        ("runners", lambda d: runners._cuda_phase_a_render_helper(cpu_params, [cand], 0, d, 512, threading.Event(), chunked_camera=True, device="cpu")),
        ("remote", lambda d: remote_payload._refine_phase_a_render(cpu_params, [cand], 0, d, 512, chunked_camera=True, device="cpu")),
    ):
        rast_calls.clear()
        out_dir = tmp_path / f"phase_a_{label}"
        out_dir.mkdir()
        items, voids = fn(out_dir)
        assert len(items) == 1
        # Must split 10 splats into 2 depth-ordered chunks of 5 (NEVER uploading all 10 at once!)
        assert len(rast_calls) == 2
        assert all(c["n"] == 5 for c in rast_calls)
        assert rast_calls[0]["zs"] == [1.0, 2.0, 3.0, 4.0, 5.0]
        assert rast_calls[1]["zs"] == [6.0, 7.0, 8.0, 9.0, 10.0]
        # Must reduce render resolution from 512px -> 256px on fallback!
        assert all(c["width"] == 256 and c["height"] == 16 for c in rast_calls)
        # Accumulated alpha = 0.5 + (1 - 0.5) * 0.5 = 0.75 (>= 0.5), so void fraction = 0.0!
        assert voids == [0.0]

    # Direct front-to-back compositing math check: near red=0.4 (a=0.5) + far green=0.8 (a=0.5) -> [0.4, 0.4, 0.0], alpha=0.75.
    rgb_c, alp_c = runners._rasterize_camera_chunked_splats(
        cpu_params, _identity_w2c(), fx=500.0, fy=500.0, cx=2.0, cy=2.0, rw=4, rh=4, sh_degree=0, device="cpu"
    )
    assert math.isclose(rgb_c.data[0][0][0], 0.4, abs_tol=1e-6)
    assert math.isclose(rgb_c.data[0][0][1], 0.4, abs_tol=1e-6)
    assert math.isclose(alp_c.data[0][0][0], 0.75, abs_tol=1e-6)


def test_unbiased_target_pin_supervision_500_steps_70_percent():
    # Verify BOTH refine.select_distill_view_step and remote_payload._select_distill_view_step
    # over 500 steps at anchorRealViewWeight=0.7 with 5 target pins: every pin hit EXACTLY 30 times!
    for label, sel_fn in (
        (
            "refine",
            lambda g, r, e: select_distill_view_step(
                g, r, e, num_real_views=20, num_enhanced_views=5, anchor_real_view_weight=0.7
            ),
        ),
        (
            "remote_payload",
            lambda g, r, e: remote_payload._select_distill_view_step(
                g, r, e, num_real_views=20, num_enhanced_views=5, anchor_weight=0.7
            ),
        ),
    ):
        real_idx = 0
        enh_idx = 0
        enh_hits = {i: 0 for i in range(5)}
        real_hits = {i: 0 for i in range(20)}

        for step in range(500):
            use_real, view_idx, real_idx, enh_idx = sel_fn(step, real_idx, enh_idx)
            if use_real:
                real_hits[view_idx] += 1
            else:
                enh_hits[view_idx] += 1

        assert real_idx == 350, f"{label}: expected 350 real steps, got {real_idx}"
        assert enh_idx == 150, f"{label}: expected 150 enhanced steps, got {enh_idx}"
        assert enh_hits == {0: 30, 1: 30, 2: 30, 3: 30, 4: 30}, f"{label}: biased target hits {enh_hits}"
        # Real views also get near-uniform coverage (350 / 20 -> 17 or 18 each).
        assert min(real_hits.values()) == 17 and max(real_hits.values()) == 18

        # Multi-round continuity (3 rounds: 166 + 166 + 168 = 500 steps) preserves exact 30 hits per pin!
        g_cursor = 0
        r_cursor = 0
        e_cursor = 0
        multi_enh_hits = {i: 0 for i in range(5)}
        for r_steps in (166, 166, 168):
            r_local = r_cursor
            e_local = e_cursor
            for lstep in range(r_steps):
                use_real, view_idx, r_local, e_local = sel_fn(g_cursor + lstep, r_local, e_local)
                if not use_real:
                    multi_enh_hits[view_idx] += 1
            g_cursor += r_steps
            r_cursor = r_local
            e_cursor = e_local
        assert multi_enh_hits == {0: 30, 1: 30, 2: 30, 3: 30, 4: 30}


def test_matched_baseline_and_post_refine_holdout_eval_after_oom_backoff():
    for label, reconcile_fn in (
        ("refine", reconcile_matched_holdout_eval),
        ("remote_payload", remote_payload._reconcile_matched_holdout_eval),
    ):
        # 1. Matching configs -> baseline is NOT re-evaluated.
        reeval_calls: list[tuple[int, bool]] = []
        b1, r1, cfg1 = reconcile_fn(
            baseline_psnr=25.0,
            baseline_config=(1600, False),
            eval_post=lambda res, ch: (27.5, (1600, False)),
            eval_baseline_at=lambda res, ch: (reeval_calls.append((res, ch)) or 25.0, (res, ch)),
        )
        assert (b1, r1, cfg1) == (25.0, 27.5, (1600, False))
        assert reeval_calls == []

        # 2. Post-refine OOM backs off from (1600, False) to (512, True) -> baseline MUST be re-evaluated at (512, True)!
        reeval_notice: list[tuple[tuple[int, bool], tuple[int, bool]]] = []
        b2, r2, cfg2 = reconcile_fn(
            baseline_psnr=25.0,  # measured at 1600px, 8 views
            baseline_config=(1600, False),
            eval_post=lambda res, ch: (31.0, (512, True)),  # OOM backed off to 512px chunked 4 views
            eval_baseline_at=lambda res, ch: (reeval_calls.append((res, ch)) or 29.5, (res, ch)),
            on_reeval_baseline=lambda old_c, new_c: reeval_notice.append((old_c, new_c)),
        )
        assert reeval_calls == [(512, True)], f"{label}: expected baseline re-eval at (512, True)"
        assert reeval_notice == [((1600, False), (512, True))]
        assert (b2, r2, cfg2) == (29.5, 31.0, (512, True))
        assert round(r2 - b2, 2) == 1.5  # apples-to-apples delta, NOT spurious +6.0 dB!

        # 3. If baseline re-eval itself OOMs from (800, False) -> (512, True), post-refine re-evaluates at (512, True) too!
        post_calls: list[tuple[int, bool]] = []

        def _post_eval(res: int, ch: bool) -> tuple[float, tuple[int, bool]]:
            post_calls.append((res, ch))
            if not ch:
                return (28.0, (800, False))
            return (30.2, (512, True))

        b3, r3, cfg3 = reconcile_fn(
            baseline_psnr=25.0,
            baseline_config=(1600, False),
            eval_post=_post_eval,
            eval_baseline_at=lambda res, ch: (29.0, (512, True)),
        )
        assert post_calls == [(1600, False), (512, True)]
        assert (b3, r3, cfg3) == (29.0, 30.2, (512, True))


def test_structured_secret_redaction_and_remote_traceback_hygiene(tmp_path: Path, monkeypatch, capsys):
    raw_jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c2VyMTIzNCJ9.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    payload = {
        "token": "tok_plain_123",
        "authorization": "Bearer bearer_secret_456",
        "api_key": "sk-apikey-789",
        "apiKey": "sk-camel-000",
        "proxy_token": "prox_abc",
        "proxyToken": "prox_camel",
        "secret": "my_super_secret",
        "jwt": raw_jwt,
        "password": "hunter2_password",
        "nested": {
            "headers": {"Authorization": f"Bearer {raw_jwt}", "X-API-Key": "xkey_999"},
            "items": [f"raw jwt inside list: {raw_jwt}", "safe status text"],
        },
        "safeCount": 42,
    }

    for fn_str, fn_obj in (
        (redact_secrets, redact_secrets_in_obj),
        (remote_payload.redact_secrets, remote_payload._redact_obj),
    ):
        cleaned = fn_obj(payload)
        dumped = json.dumps(cleaned)
        for leak in (
            "tok_plain_123",
            "bearer_secret_456",
            "sk-apikey-789",
            "sk-camel-000",
            "prox_abc",
            "prox_camel",
            "my_super_secret",
            raw_jwt,
            "hunter2_password",
            "xkey_999",
        ):
            assert leak not in dumped, f"leaked secret {leak!r} in {dumped}"
        assert cleaned["safeCount"] == 42
        assert "safe status text" in dumped

        # Traceback formatting with dict repr, Bearer, api_key, and raw JWT must be cleanly & idempotently redacted.
        tb_sample = (
            "Traceback (most recent call last):\n"
            f"  RuntimeError: headers={{'Authorization': 'Bearer b_tok_1', 'api_key': 'k_2', 'password': 'p_3'}} "
            f"url=https://colab/?colab-runtime-proxy-token=pt_4 jwt={raw_jwt}\n"
        )
        redacted_tb = fn_str(tb_sample)
        for leak in ("b_tok_1", "k_2", "p_3", "pt_4", raw_jwt):
            assert leak not in redacted_tb
        assert "[REDACTED]]" not in redacted_tb
        assert fn_str(redacted_tb) == redacted_tb  # idempotent

    # remote_payload.main() must NEVER bare-raise raw secrets into stdout/stderr; emits failed event + redacted stderr + exit(1).
    in_dir = tmp_path / "rp_tb_in"
    out_dir = tmp_path / "rp_tb_out"
    in_dir.mkdir()
    out_dir.mkdir()
    monkeypatch.setattr(remote_payload, "INPUT_DIR", in_dir)
    monkeypatch.setattr(remote_payload, "OUT_DIR", out_dir)
    monkeypatch.setattr(remote_payload, "EVENTS_PATH", out_dir / "events.jsonl")
    monkeypatch.setattr(remote_payload, "DONE_PATH", out_dir / "DONE")

    def _boom_with_secrets(_sub: dict[str, Any]) -> None:
        raise RuntimeError(f"Auth failed Authorization: Bearer secret_b99 api_key=sk_99 {raw_jwt}")

    monkeypatch.setattr(remote_payload, "run_train", _boom_with_secrets)
    (in_dir / "submission.json").write_text(json.dumps({"stage": "train"}), encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        remote_payload.main()
    assert exit_info.value.code == 1
    assert (out_dir / "DONE").exists()
    captured = capsys.readouterr()
    events_raw = (out_dir / "events.jsonl").read_text(encoding="utf-8")
    for text in (captured.out, captured.err, events_raw):
        for leak in ("secret_b99", "sk_99", raw_jwt):
            assert leak not in text
    assert "[REDACTED]" in captured.err
    assert "[REDACTED]" in events_raw

    # colab_bridge._write_start_trigger opens stdout.log with 0o600 permissions.
    store_cb = JobStore(tmp_path / "cb_trigger")
    runner_cb = ColabBridgeRunner(store_cb)
    rec_cb, _ = store_cb.create_or_get_job(
        {"jobId": "cb-trig-1", "stage": "train", "attemptId": "a1", "sourceCaptureId": "c1", "files": []}
    )
    trig_src = runner_cb._write_start_trigger(rec_cb.job_id).read_text(encoding="utf-8")
    assert "0o600" in trig_src


def test_legacy_duplicate_manifest_idempotency_vs_strict_new_and_refine(tmp_path: Path):
    from splat_compute_worker.store import JobConflictError

    data_dir = tmp_path / "legacy-dup-data"
    dup_file = {
        "role": "capture",
        "relativePath": "frame_001.jpg",
        "byteCount": 4,
        "sha256": sha256_bytes(b"1234"),
    }

    # 1. Brand-new legacy train/reconstruct jobs MUST reject duplicate manifests.
    store = JobStore(data_dir)
    for stage in ("reconstruct", "train"):
        with pytest.raises(ValueError, match="Duplicate file manifest"):
            store.create_or_get_job(
                {
                    "jobId": f"new-dup-{stage}",
                    "stage": stage,
                    "attemptId": "att-1",
                    "sourceCaptureId": "cap-1",
                    "files": [dup_file, dict(dup_file)],
                }
            )

    # 2. Historical persisted legacy train & reconstruct jobs with duplicate manifests succeed idempotently on retry!
    for stage in ("reconstruct", "train"):
        jid = f"hist-dup-{stage}"
        hist_sub = validate_job_submission(
            {
                "jobId": jid,
                "stage": stage,
                "attemptId": "att-hist",
                "sourceCaptureId": "cap-hist",
                "files": [dup_file, dict(dup_file)],
            },
            allow_duplicate_manifests=True,
        )
        jdir = data_dir / "jobs" / jid
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "job.json").write_text(
            json.dumps({"jobId": jid, "submission": hist_sub, "state": "uploading"}),
            encoding="utf-8",
        )

    reloaded = JobStore(data_dir)
    for stage in ("reconstruct", "train"):
        jid = f"hist-dup-{stage}"
        rec, created = reloaded.create_or_get_job(
            {
                "jobId": jid,
                "stage": stage,
                "attemptId": "att-hist",
                "sourceCaptureId": "cap-hist",
                "files": [dup_file, dict(dup_file)],
            }
        )
        assert created is False
        assert rec.job_id == jid

        # Conflicting retry payload for the same historical jobId still raises JobConflictError (409).
        with pytest.raises(JobConflictError):
            reloaded.create_or_get_job(
                {
                    "jobId": jid,
                    "stage": stage,
                    "attemptId": "att-different",
                    "sourceCaptureId": "cap-hist",
                    "files": [dup_file, dict(dup_file)],
                }
            )

    # 3. stage='refine' ALWAYS rejects duplicate manifests (even if allow_duplicate_manifests=True is passed).
    ply = _make_valid_ply_bytes(4)
    splat_f = {"role": "splat", "relativePath": "p.ply", "byteCount": len(ply), "sha256": sha256_bytes(ply)}
    with pytest.raises(ValueError, match="Duplicate file manifest"):
        validate_job_submission(
            {
                "stage": "refine",
                "attemptId": "a1",
                "sourceCaptureId": "c1",
                "refineConfig": {"mode": "repair_artifacts", "model": "mock"},
                "files": [splat_f, dup_file, dict(dup_file)],
            },
            allow_duplicate_manifests=True,
        )


def test_round3_holdout_suppression_redaction_and_camera_id_whitespace():
    # 1. Successive backoffs failing to converge suppress mismatched delta rather than returning mismatched PSNR.
    post_calls = iter([(22.5, (512, True)), (22.1, (256, True)), (22.0, (256, True)), (21.9, (128, True))])
    base_calls = iter([(23.0, (512, False)), (22.8, (256, False)), (22.7, (128, False))])
    b, r, cfg = reconcile_matched_holdout_eval(
        baseline_psnr=24.0,
        baseline_config=(1024, False),
        eval_post=lambda _res, _ch: next(post_calls),
        eval_baseline_at=lambda _res, _ch: next(base_calls),
    )
    assert b is None and r is None and cfg == (128, True)

    # 2. Quoted API-key assignments, proxy-token headers, and sensitive URL dict keys are redacted in both protocol and remote_payload.
    sample_text = (
        'api_key="SUPER_SECRET_KEY_1" token=\'SUPER_SECRET_KEY_2\' '
        'Proxy-Token: MY_PROXY_SECRET x-colab-runtime-proxy-token: "MY_PROXY_2"'
    )
    for fn in (redact_secrets, remote_payload.redact_secrets):
        scrubbed = fn(sample_text)
        for leak in ("SUPER_SECRET_KEY_1", "SUPER_SECRET_KEY_2", "MY_PROXY_SECRET", "MY_PROXY_2"):
            assert leak not in scrubbed

    url_key_obj = {
        "https://colab.example/upload?colab-runtime-proxy-token=LEAKED_URL_TOK": "ok",
        "nested": {"https://x/?token=LEAKED_NESTED_KEY": "ok"},
    }
    for obj_fn in (redact_secrets_in_obj, remote_payload._redact_obj):
        scrubbed_obj = obj_fn(url_key_obj)
        serialized = json.dumps(scrubbed_obj)
        assert "LEAKED_URL_TOK" not in serialized
        assert "LEAKED_NESTED_KEY" not in serialized

    # 3. Leading/trailing whitespace in targetCameras[*].id is rejected (exact parity with Swift).
    from splat_compute_worker.protocol import validate_refine_config

    with pytest.raises(ValueError, match="whitespace"):
        validate_refine_config(
            {
                "mode": "fill_angles",
                "model": "mock",
                "targetCameras": [
                    {
                        "id": " pin-1 ",
                        "worldToCamera": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                        "width": 512,
                        "height": 512,
                        "fx": 400.0,
                        "fy": 400.0,
                        "cx": 256.0,
                        "cy": 256.0,
                    }
                ]
                * 3,
            },
            files=[],
            allowed_refine_models=("mock",),
        )


def test_difix_modern_diffusers_043_compat_shims_and_ensure_packages_purge(tmp_path: Path, monkeypatch):
    """Regression test for live Colab L4 diffusers 0.43.0 + transformers 5.x findings."""
    import sys
    import types

    class FakeBasePipeline:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> Any:
            return cls()

    class FakeFromOriginalModelMixin:
        pass

    class FakePeftAdapterMixin:
        def add_adapter(self, cfg: Any, adapter_name: str = "default") -> str:
            return f"added:{adapter_name}"

    class FakeGLIGENProjection:
        pass

    fake_blocks_mod = types.SimpleNamespace(get_down_block=object, get_up_block=object)
    fake_loaders_mod = types.SimpleNamespace(
        FromOriginalModelMixin=FakeFromOriginalModelMixin,
        PeftAdapterMixin=FakePeftAdapterMixin,
    )
    fake_embeddings_mod = types.SimpleNamespace(
        GLIGENTextBoundingboxProjection=FakeGLIGENProjection,
    )
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        cuda=types.SimpleNamespace(is_available=lambda: True),
    )
    class FakeVaeImageProcessor:
        def __init__(self, vae_scale_factor: int = 8) -> None:
            self.vae_scale_factor = vae_scale_factor

    fake_diffusers = types.SimpleNamespace(
        DiffusionPipeline=FakeBasePipeline,
        DDPMScheduler=type("DDPMScheduler", (), {}),
        VaeImageProcessor=FakeVaeImageProcessor,
    )
    fake_transformers = types.SimpleNamespace(
        CLIPTextModel=type("CLIPTextModel", (), {}),
        CLIPTokenizer=type("CLIPTokenizer", (), {}),
    )
    fake_peft = types.SimpleNamespace(LoraConfig=type("LoraConfig", (), {}))
    fake_einops = types.SimpleNamespace(rearrange=lambda x, *a, **kw: x)

    for fn_name, builder in (
        ("refine", get_difix_pipeline_class),
        ("remote_payload", remote_payload._get_difix_pipeline_class),
    ):
        # Simulate fresh diffusers 0.43+ without legacy unet_2d_blocks, FromOriginalVAEMixin, or PositionNet.
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "gsplat", types.SimpleNamespace(rasterization=lambda **kw: None))
        monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
        monkeypatch.setitem(sys.modules, "diffusers.models", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "diffusers.models.unets", types.SimpleNamespace())
        monkeypatch.setitem(sys.modules, "diffusers.models.unets.unet_2d_blocks", fake_blocks_mod)
        monkeypatch.delitem(sys.modules, "diffusers.models.unet_2d_blocks", raising=False)
        monkeypatch.setitem(sys.modules, "diffusers.loaders", types.SimpleNamespace(
            FromOriginalModelMixin=FakeFromOriginalModelMixin,
            PeftAdapterMixin=FakePeftAdapterMixin,
        ))
        monkeypatch.setitem(sys.modules, "diffusers.models.embeddings", types.SimpleNamespace(
            GLIGENTextBoundingboxProjection=FakeGLIGENProjection,
        ))
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)
        monkeypatch.setitem(sys.modules, "einops", fake_einops)
        monkeypatch.delitem(sys.modules, "pipeline_difix", raising=False)
        monkeypatch.delitem(sys.modules, "difix.pipeline_difix", raising=False)

        cls = builder()
        assert cls.__name__ == "DifixPipeline", fn_name
        assert sys.modules["diffusers.models.unet_2d_blocks"] is fake_blocks_mod
        vae_mixin = getattr(sys.modules["diffusers.loaders"], "FromOriginalVAEMixin")
        assert issubclass(vae_mixin, FakeFromOriginalModelMixin)
        assert issubclass(vae_mixin, FakePeftAdapterMixin)
        assert vae_mixin().add_adapter(object(), adapter_name="vae_skip") == "added:vae_skip"
        assert getattr(sys.modules["diffusers.models.embeddings"], "PositionNet") is FakeGLIGENProjection
        if fn_name == "refine":
            assert is_cuda_enhancer_installed("difix_ref") is True

    # Verify ensure_packages purges stale sys.modules entries for newly installed packages.
    monkeypatch.setattr(remote_payload, "OUT_DIR", tmp_path / "job_out")
    monkeypatch.setattr(remote_payload, "EVENTS_PATH", tmp_path / "events.jsonl")
    monkeypatch.setitem(sys.modules, "fake_stale_pkg", None)
    monkeypatch.setitem(sys.modules, "fake_stale_pkg.submod", types.SimpleNamespace(old=True))
    pip_calls: list[list[str]] = []
    monkeypatch.setattr(remote_payload.subprocess, "check_call", lambda cmd: pip_calls.append(list(cmd)))
    remote_payload.ensure_packages(["fake-stale-pkg"])
    assert len(pip_calls) == 1
    assert "fake-stale-pkg" in pip_calls[0]
    assert "fake_stale_pkg" not in sys.modules
    assert "fake_stale_pkg.submod" not in sys.modules


def test_colab_bridge_retries_transient_upload_and_download_resets(tmp_path: Path):
    """Regression test: transient Colab proxy ConnectionResetError during upload/download retries cleanly."""
    import subprocess
    import threading

    store = JobStore(tmp_path / "retry-store")
    ply = _make_valid_ply_bytes(4)
    rec, _ = store.create_or_get_job(
        {
            "jobId": "retry-xfer-1",
            "stage": "refine",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "refineConfig": {"mode": "repair_artifacts", "model": "difix_ref"},
            "files": [
                {"role": "splat", "relativePath": "p.ply", "byteCount": len(ply), "sha256": sha256_bytes(ply)},
                {"role": "capture", "relativePath": "img.jpg", "byteCount": 4, "sha256": sha256_bytes(b"1234")},
                {"role": "reconstruction", "relativePath": "r.tar", "byteCount": 4, "sha256": sha256_bytes(b"5678")},
            ],
        },
        allowed_refine_models=("difix_ref",),
    )

    calls: list[list[str]] = []

    def _flaky_cmd(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        # Fail the first upload and first download with ConnectionResetError, succeed on retry.
        if cmd[1] == "upload" and sum(1 for c in calls if c[1] == "upload") == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="ConnectionResetError(54)", stderr="")
        if cmd[1] == "download" and sum(1 for c in calls if c[1] == "download") == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="ConnectionResetError(54)", stderr="")
        if cmd[1] == "download":
            Path(cmd[-1]).write_bytes(b"ok")
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01, enabled_refine_models=("difix_ref",)),
        command_runner=_flaky_cmd,
    )
    src = tmp_path / "payload.py"
    src.write_text("print(1)\n", encoding="utf-8")
    runner._colab_transfer_retry(
        rec.job_id, "sess-1", "upload", str(src), "/content/run_splat_job.py", attempts=3, cancel_ev=threading.Event()
    )
    dst = tmp_path / "downloaded.ply"
    runner._colab_transfer_retry(
        rec.job_id, "sess-1", "download", "/content/out.ply", str(dst), attempts=3, cancel_ev=threading.Event()
    )
    assert dst.read_bytes() == b"ok"
    assert sum(1 for c in calls if c[1] == "upload") == 2
    assert sum(1 for c in calls if c[1] == "download") == 2





