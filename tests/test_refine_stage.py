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
    sha256_bytes,
    validate_job_submission,
)
from splat_compute_worker.refine import (
    build_fill_angles_trajectories,
    build_repair_candidate_cameras,
    camera_center_from_w2c,
    compute_alpha_void_fraction,
    execute_sequential_refine_rounds,
    mask_points_in_surface_obb,
    matrix_to_quat_xyzw,
    parse_ply_header,
    point_in_surface_obb,
    quat_slerp_xyzw,
    quat_xyzw_to_matrix,
    run_with_oom_resolution_backoff,
    split_holdout_indices,
    validate_rigid_w2c_matrix,
    validate_splat_ply_file,
    w2c_from_rotation_and_center,
)
from splat_compute_worker.runners import LocalCUDARunner, MockRunner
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
    from splat_compute_worker import colab_bridge

    monkeypatch.delenv("SPLAT_REFINE_MODELS", raising=False)
    monkeypatch.delenv("SPLAT_ENABLE_DIFIX_REF", raising=False)
    monkeypatch.delenv("SPLAT_ENABLE_GENFUSION", raising=False)

    store = JobStore(tmp_path / "health-data")
    cuda_runner = LocalCUDARunner(store)
    h_cuda = cuda_runner.health_metadata()
    assert h_cuda["capabilities"]["refine"] == []
    assert h_cuda["refineModels"] == []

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

    # ColabBridgeRunner advertises [] when CLI missing or not opted in, and opt-in models when CLI present.
    monkeypatch.setattr(colab_bridge, "resolve_colab_binary", lambda b="colab": None)
    cb_missing = ColabBridgeRunner(store, config=ColabBridgeConfig(enabled_refine_models=("difix_ref",)))
    assert cb_missing.health_metadata()["capabilities"]["refine"] == []

    monkeypatch.setattr(colab_bridge, "resolve_colab_binary", lambda b="colab": "/usr/local/bin/colab")
    cb_default = ColabBridgeRunner(store)
    assert cb_default.health_metadata()["capabilities"]["refine"] == []
    cb_opted = ColabBridgeRunner(store, config=ColabBridgeConfig(enabled_refine_models=("difix_ref",)))
    assert cb_opted.health_metadata()["capabilities"]["refine"] == ["difix_ref"]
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

    # Unknown stage must fail explicitly rather than falling through to train!
    (in_dir / "submission.json").write_text(json.dumps({"stage": "bogus"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported job stage"):
        remote_payload.main()
    assert called == ["refine"]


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

