"""End-to-end tests for Splats Compute HTTP v1 server, resumable transfers, SSE, and previews."""

from __future__ import annotations

import json
import struct
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from splat_compute_worker.preview import write_sparse_points_as_splat_ply
from splat_compute_worker.protocol import sha256_bytes
from splat_compute_worker.runners import MockRunner
from splat_compute_worker.server import SplatComputeHTTPServer
from splat_compute_worker.store import JobStore


@pytest.fixture
def live_server(tmp_path: Path):
    store = JobStore(tmp_path / "worker-data")
    runner = MockRunner(store, step_delay_seconds=0.02)
    server = SplatComputeHTTPServer(
        ("127.0.0.1", 0),
        store=store,
        runner=runner,
        bearer_token="test-secret-token",
        heartbeat_interval_seconds=0.2,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    try:
        yield base_url, "test-secret-token", store, runner
    finally:
        runner.shutdown()
        server.shutdown()
        server.server_close()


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
    ev_type = "message"
    for block in raw.decode("utf-8").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        cur_type = ev_type
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                cur_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((cur_type, json.loads("\n".join(data_lines))))
    return events


def test_health_and_bearer_auth(live_server):
    base_url, token, _, _ = live_server

    status, _, body = _request(f"{base_url}/v1/health")
    assert status == 200
    health = json.loads(body)
    assert health["ok"] is True
    assert health["protocolVersion"] == 1
    assert health["capabilities"]["glomap"] is True
    assert health["capabilities"]["previewSplat"] is True

    status, _, _ = _request(f"{base_url}/v1/jobs")
    assert status == 401

    status, _, _ = _request(f"{base_url}/v1/jobs", token="wrong-token")
    assert status == 401

    status, _, body = _request(f"{base_url}/v1/jobs", token=token)
    assert status == 200
    assert json.loads(body) == {"jobs": []}


def test_path_traversal_and_bad_sha_rejected(live_server):
    base_url, token, _, _ = live_server

    # Path traversal in job creation must fail with 400.
    status, _, _ = _request(
        f"{base_url}/v1/jobs",
        method="POST",
        token=token,
        json_body={
            "stage": "reconstruct",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "files": [
                {
                    "role": "capture",
                    "relativePath": "../../etc/passwd",
                    "byteCount": 5,
                    "sha256": sha256_bytes(b"hello"),
                }
            ],
        },
    )
    assert status == 400

    # Bad SHA-256 on upload must be rejected.
    good_bytes = b"image-payload-bytes"
    status, _, body = _request(
        f"{base_url}/v1/jobs",
        method="POST",
        token=token,
        json_body={
            "stage": "reconstruct",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "files": [
                {
                    "role": "capture",
                    "relativePath": "img_001.jpg",
                    "byteCount": len(good_bytes),
                    "sha256": sha256_bytes(good_bytes),
                }
            ],
        },
    )
    assert status == 201
    job_id = json.loads(body)["jobId"]

    status, _, _ = _request(
        f"{base_url}/v1/jobs/{job_id}/files",
        method="PUT",
        token=token,
        raw_body=b"CORRUPTED-PAYL-BYTE",
        headers={
            "X-Splat-Role": "capture",
            "X-Splat-Relative-Path": "img_001.jpg",
            "X-Splat-Offset": "0",
            "X-Splat-Total-Bytes": str(len(good_bytes)),
            "X-Splat-File-SHA256": sha256_bytes(good_bytes),
            "X-Splat-Is-Final": "true",
        },
    )
    assert status == 400


def test_chunked_upload_cache_reuse_sse_replay_and_range_download(live_server):
    base_url, token, _, _ = live_server

    frame1 = b"JPEG-FRAME-001-" * 500
    frame2 = b"JPEG-FRAME-002-" * 500
    files = [
        {"role": "capture", "relativePath": "selected_00001.jpg", "byteCount": len(frame1), "sha256": sha256_bytes(frame1)},
        {"role": "capture", "relativePath": "selected_00002.jpg", "byteCount": len(frame2), "sha256": sha256_bytes(frame2)},
    ]

    # 1. Create reconstruct job.
    status, _, body = _request(
        f"{base_url}/v1/jobs",
        method="POST",
        token=token,
        json_body={
            "jobId": "job-recon-1",
            "stage": "reconstruct",
            "attemptId": "attempt-farm",
            "sourceCaptureId": "capture-farm",
            "reconstructionConfig": {"solver": "glomap", "matcher": "exhaustive"},
            "files": files,
        },
    )
    assert status == 201
    created = json.loads(body)
    assert len(created["missingFiles"]) == 2
    assert len(created["acceptedFiles"]) == 0

    # Starting before upload completes must fail with 409 Conflict.
    status, _, _ = _request(f"{base_url}/v1/jobs/job-recon-1/start", method="POST", token=token)
    assert status == 409

    # Upload frame1 in 2 chunks to exercise resumable chunking.
    split = len(frame1) // 2
    for offset, chunk, final in [(0, frame1[:split], "false"), (split, frame1[split:], "true")]:
        status, _, resp_b = _request(
            f"{base_url}/v1/jobs/job-recon-1/files",
            method="PUT",
            token=token,
            raw_body=chunk,
            headers={
                "X-Splat-Role": "capture",
                "X-Splat-Relative-Path": "selected_00001.jpg",
                "X-Splat-Offset": str(offset),
                "X-Splat-Total-Bytes": str(len(frame1)),
                "X-Splat-File-SHA256": sha256_bytes(frame1),
                "X-Splat-Is-Final": final,
            },
        )
        assert status == 200
        assert json.loads(resp_b)["complete"] == (final == "true")

    # Upload frame2 in 1 chunk.
    status, _, _ = _request(
        f"{base_url}/v1/jobs/job-recon-1/files",
        method="PUT",
        token=token,
        raw_body=frame2,
        headers={
            "X-Splat-Role": "capture",
            "X-Splat-Relative-Path": "selected_00002.jpg",
            "X-Splat-Offset": "0",
            "X-Splat-Total-Bytes": str(len(frame2)),
            "X-Splat-File-SHA256": sha256_bytes(frame2),
            "X-Splat-Is-Final": "true",
        },
    )
    assert status == 200

    # Start reconstruct job and stream SSE events to completion.
    status, _, _ = _request(f"{base_url}/v1/jobs/job-recon-1/start", method="POST", token=token)
    assert status == 200

    status, _, sse_raw = _request(f"{base_url}/v1/jobs/job-recon-1/events?after=0", token=token)
    assert status == 200
    events = [ev for kind, ev in _parse_sse(sse_raw) if kind == "job_event"]
    seqs = [ev["sequence"] for ev in events]
    assert seqs == list(range(1, len(events) + 1))
    assert events[-1]["kind"] == "finished"

    # Reconnect SSE replay with ?after=3 must return only sequence > 3.
    status, _, replay_raw = _request(f"{base_url}/v1/jobs/job-recon-1/events?after=3", token=token)
    assert status == 200
    replayed = [ev for kind, ev in _parse_sse(replay_raw) if kind == "job_event"]
    assert all(ev["sequence"] > 3 for ev in replayed)
    assert len(replayed) == len(events) - 3

    # 2. Now create a TRAIN job for the same sourceCaptureId + tiny Scene Prep metadata.
    # Capture JPEGs must be automatically accepted from cache with zero re-upload!
    scene_prep = b'{"orientation":[0,0,0,1],"crop":null}'
    status, _, train_body = _request(
        f"{base_url}/v1/jobs",
        method="POST",
        token=token,
        json_body={
            "jobId": "job-train-1",
            "stage": "train",
            "attemptId": "attempt-farm",
            "sourceCaptureId": "capture-farm",
            "trainingConfig": {"iterations": 400, "maxSplats": 50_000},
            "files": [
                *files,
                {
                    "role": "reconstruction",
                    "relativePath": "scene-prep.json",
                    "byteCount": len(scene_prep),
                    "sha256": sha256_bytes(scene_prep),
                },
            ],
        },
    )
    assert status == 201
    train_created = json.loads(train_body)
    assert len(train_created["acceptedFiles"]) == 2
    assert [m["relativePath"] for m in train_created["missingFiles"]] == ["scene-prep.json"]

    # Upload only the 37-byte scene-prep.json and start training.
    status, _, _ = _request(
        f"{base_url}/v1/jobs/job-train-1/files",
        method="PUT",
        token=token,
        raw_body=scene_prep,
        headers={
            "X-Splat-Role": "reconstruction",
            "X-Splat-Relative-Path": "scene-prep.json",
            "X-Splat-Offset": "0",
            "X-Splat-Total-Bytes": str(len(scene_prep)),
            "X-Splat-File-SHA256": sha256_bytes(scene_prep),
            "X-Splat-Is-Final": "true",
        },
    )
    assert status == 200
    status, _, _ = _request(f"{base_url}/v1/jobs/job-train-1/start", method="POST", token=token)
    assert status == 200

    status, _, sse_train = _request(f"{base_url}/v1/jobs/job-train-1/events?after=0", token=token)
    assert status == 200
    train_events = [ev for kind, ev in _parse_sse(sse_train) if kind == "job_event"]
    artifact_events = [ev["artifact"] for ev in train_events if ev["kind"] == "artifact"]
    kinds = {a["kind"] for a in artifact_events}
    assert {"preview-splat", "preview-render", "splat-ply"} <= kinds

    # Test Range download + SHA-256 verification on a preview-splat artifact.
    preview_art = next(a for a in artifact_events if a["kind"] == "preview-splat")
    art_url = f"{base_url}/v1/jobs/job-train-1/artifacts/{preview_art['id']}"
    status, hdrs, part1 = _request(art_url, token=token, headers={"Range": "bytes=0-127"})
    assert status == 206
    assert len(part1) == 128
    assert hdrs.get("Accept-Ranges") == "bytes"
    assert hdrs.get("X-Splat-SHA256") == preview_art["sha256"]

    status, _, part2 = _request(art_url, token=token, headers={"Range": "bytes=128-"})
    assert status == 206
    full_bytes = part1 + part2
    assert sha256_bytes(full_bytes) == preview_art["sha256"]
    assert full_bytes.startswith(b"ply\nformat binary_little_endian 1.0\n")

    # Verify exact-match job query finds both jobs.
    status, _, q_body = _request(
        f"{base_url}/v1/jobs?attemptId=attempt-farm&sourceCaptureId=capture-farm",
        token=token,
    )
    assert status == 200
    found_ids = {j["jobId"] for j in json.loads(q_body)["jobs"]}
    assert found_ids == {"job-recon-1", "job-train-1"}


def test_sparse_points_to_sh0_preview_ply(tmp_path: Path):
    out = tmp_path / "sparse.ply"
    pts = [(0.0, 0.0, 0.0, 255, 0, 0), (1.0, 2.0, 3.0, 0, 255, 128)]
    written = write_sparse_points_as_splat_ply(out, pts)
    assert written == 2
    raw = out.read_bytes()
    header_end = raw.index(b"end_header\n") + len(b"end_header\n")
    payload = raw[header_end:]
    assert len(payload) == 2 * 14 * 4
    first_vertex = struct.unpack("<14f", payload[:56])
    assert first_vertex[0:3] == (0.0, 0.0, 0.0)
    assert abs(first_vertex[10] - 1.0) < 1e-6  # unit quaternion w=1


class _FakePycolmap:
    """Minimal pycolmap stand-in asserting the 4.x reader_options call shape."""

    class CameraMode:
        SINGLE = 1
        AUTO = 2

    class ImageReaderOptions:
        def __init__(self, camera_model: str) -> None:
            self.camera_model = camera_model

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def extract_features(self, db, images, *, camera_mode, reader_options, **kwargs):
        self.calls.append(
            {"db": db, "images": images, "camera_mode": camera_mode, "reader_options": reader_options, **kwargs}
        )
        return "db"


def test_local_runner_extract_features_uses_image_reader_options():
    from splat_compute_worker.runners import extract_features_compat

    fake = _FakePycolmap()
    extract_features_compat(
        fake, Path("/work/db"), Path("/imgs"), camera_mode=fake.CameraMode.SINGLE, camera_model="SIMPLE_RADIAL"
    )
    call = fake.calls[0]
    assert call["db"] == "/work/db"
    assert call["images"] == "/imgs"
    assert isinstance(call["reader_options"], _FakePycolmap.ImageReaderOptions)
    assert call["reader_options"].camera_model == "SIMPLE_RADIAL"


def test_remote_payload_extract_features_compat_forwards_device():
    from splat_compute_worker import remote_payload

    fake = _FakePycolmap()
    remote_payload.extract_features_compat(
        fake, "/db", "/imgs", camera_mode=2, camera_model="OPENCV", device="cuda"
    )
    call = fake.calls[0]
    assert call["reader_options"].camera_model == "OPENCV"
    assert call["device"] == "cuda"

    remote_payload.extract_features_compat(fake, "/db", "/imgs", camera_mode=2, camera_model="PINHOLE")
    assert "device" not in fake.calls[1]


def test_remote_payload_ensure_packages_import_mapping(tmp_path: Path, monkeypatch):
    import sys
    import types

    from splat_compute_worker import remote_payload

    monkeypatch.setattr(remote_payload, "OUT_DIR", tmp_path / "job_out")
    monkeypatch.setattr(remote_payload, "EVENTS_PATH", tmp_path / "events.jsonl")
    install_calls: list[list[str]] = []
    monkeypatch.setattr(remote_payload.subprocess, "check_call", lambda cmd: install_calls.append(list(cmd)))
    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace())  # pycolmap-cuda12 satisfied
    monkeypatch.setitem(sys.modules, "PIL", types.SimpleNamespace())  # pillow satisfied
    monkeypatch.setitem(sys.modules, "pytorch_msssim", None)  # import of None raises ImportError

    remote_payload.ensure_packages(["pycolmap-cuda12", "pillow", "pytorch-msssim"])

    flat = [arg for call in install_calls for arg in call]
    assert "pytorch-msssim" in flat
    assert "pycolmap-cuda12" not in flat
    assert "pillow" not in flat
    events = remote_payload.EVENTS_PATH.read_text(encoding="utf-8").splitlines()
    assert any("gsplat CUDA kernels compile on first use" in line for line in events)
