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


def test_server_rejects_chunked_bad_cl_and_oversized_bodies(live_server):
    import http.client
    from urllib.parse import urlparse

    base_url, token, _, _ = live_server
    parsed = urlparse(base_url)

    def _raw_http(method: str, path: str, headers: list[tuple[str, str]], body: bytes = b"") -> tuple[int, bytes]:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
        try:
            conn.putrequest(method, path, skip_host=False, skip_accept_encoding=True)
            for k, v in headers:
                conn.putheader(k, v)
            conn.endheaders()
            if body:
                conn.send(body)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    auth = ("Authorization", f"Bearer {token}")
    cases = [
        ("POST", "/v1/jobs", [auth, ("Transfer-Encoding", "chunked")], b"0\r\n\r\n", 400, "unsupportedTransferEncoding"),
        ("GET", "/v1/health", [("Transfer-Encoding", "chunked")], b"", 400, "unsupportedTransferEncoding"),
        ("POST", "/v1/jobs", [auth, ("Content-Length", "2"), ("Content-Length", "2")], b"{}", 400, "invalidContentLength"),
        ("POST", "/v1/jobs", [auth, ("Content-Length", "+10")], b"", 400, "invalidContentLength"),
        ("POST", "/v1/jobs", [auth, ("Content-Length", str(1024 * 1024 + 1))], b"", 413, "payloadTooLarge"),
        ("PUT", "/v1/jobs/any-job/files", [auth, ("Content-Length", str(8 * 1024 * 1024 + 1))], b"", 413, "payloadTooLarge"),
    ]
    for method, path, headers, body, expected_code, expected_err in cases:
        code, resp_body = _raw_http(method, path, headers, body)
        assert code == expected_code and json.loads(resp_body)["error"] == expected_err


def test_keepalive_drains_body_on_start_and_cancel_and_sanitizes_500(live_server, monkeypatch):
    import http.client
    from urllib.parse import urlparse

    base_url, token, store, _ = live_server
    parsed = urlparse(base_url)

    sub = {"jobId": "job-keepalive", "stage": "reconstruct", "attemptId": "ka-1", "sourceCaptureId": "ka-cap", "files": []}
    assert _request(f"{base_url}/v1/jobs", method="POST", token=token, json_body=sub)[0] == 201

    status_conflict, _, conflict_body = _request(f"{base_url}/v1/jobs", method="POST", token=token, json_body={**sub, "stage": "train"})
    assert status_conflict == 409 and json.loads(conflict_body)["error"] == "jobConflict"

    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    try:
        conn.request("POST", "/v1/jobs/job-keepalive/cancel", body=b"{}", headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        r1 = conn.getresponse()
        assert r1.status == 200 and json.loads(r1.read().decode("utf-8"))["state"] == "cancelled"
        conn.request("GET", "/v1/health")
        r2 = conn.getresponse()
        assert r2.status == 200 and json.loads(r2.read().decode("utf-8"))["ok"] is True
    finally:
        conn.close()

    monkeypatch.setattr(store, "query_jobs", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("SECRET_INTERNAL_TRACE_12345")))
    code, _, err_body = _request(f"{base_url}/v1/jobs?secretQuery=shouldNotLog", token=token)
    assert code == 500 and b"SECRET_INTERNAL_TRACE_12345" not in err_body
    assert json.loads(err_body) == {"error": "internalError", "message": "Internal server error"}

    log_path = store.data_dir / "logs" / "bridge.jsonl"
    log_text = log_path.read_text(encoding="utf-8")
    assert token not in log_text and "Authorization" not in log_text and "shouldNotLog" not in log_text
    assert any(json.loads(line).get("event") == "http_request" and json.loads(line).get("path") == "/v1/jobs" for line in log_text.splitlines() if line.strip())


def test_store_terminal_event_atomicity_and_restart_interruption_recovery(tmp_path: Path):
    store = JobStore(tmp_path / "atom-data")
    rec, _ = store.create_or_get_job({"jobId": "job-atomic", "stage": "reconstruct", "attemptId": "a1", "sourceCaptureId": "c1", "files": []})
    store.mark_state(rec.job_id, "running")

    observed: dict[str, Any] = {}
    listener = threading.Thread(target=lambda: observed.update(zip(("events", "state"), store.wait_for_events(rec.job_id, 0, timeout=5.0))), daemon=True)
    listener.start()
    time.sleep(0.05)

    res = {"status": "succeeded", "message": "all good", "artifacts": []}
    store.finish_job(rec.job_id, "succeeded", message="all good", result=res, event_payload={"kind": "finished", "phase": "completed", "detail": "all good", "result": res})
    listener.join(timeout=3.0)
    assert observed["state"] == "succeeded" and len(observed["events"]) == 1 and observed["events"][0]["kind"] == "finished"

    for jid, state in (("job-was-running", "running"), ("job-was-queued", "queued")):
        store.create_or_get_job({"jobId": jid, "stage": "train", "attemptId": jid, "sourceCaptureId": jid, "files": []})
        store.mark_state(jid, state)

    restarted = JobStore(tmp_path / "atom-data")
    assert restarted.get_job("job-was-running").state == "interrupted"
    assert restarted.get_job("job-was-queued").state == "interrupted"
    assert restarted.get_job("job-atomic").state == "succeeded"
    assert any(ev["kind"] == "failed" for ev in restarted.read_events_after("job-was-running", 0))


def test_runner_serializes_concurrent_jobs_and_releases_refs(tmp_path: Path):
    from splat_compute_worker.runners import JobRunner

    store = JobStore(tmp_path / "conc-data")
    active, lock = {"now": 0, "max": 0}, threading.Lock()

    class _CountingRunner(JobRunner):
        provider_name = "counting"

        def execute(self, rec, cancel_ev):
            with lock:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
            time.sleep(0.08)
            with lock:
                active["now"] -= 1
            res = {"status": "succeeded", "message": "done", "artifacts": []}
            self.store.finish_job(rec.job_id, "succeeded", message="done", result=res, event_payload={"kind": "finished", "phase": "completed", "detail": "done", "result": res})

    runner = _CountingRunner(store)
    for jid in ("j1", "j2", "j3"):
        store.create_or_get_job({"jobId": jid, "stage": "train", "attemptId": jid, "sourceCaptureId": jid, "files": []})
        runner.start(jid)

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not all(store.get_job(j).state == "succeeded" for j in ("j1", "j2", "j3")):
        time.sleep(0.02)
    time.sleep(0.05)
    assert active["max"] == 1 and runner._threads == {} and runner._cancel_events == {}


def test_rotating_jsonl_logger_rotates_and_short_read_rejected(live_server, tmp_path: Path):
    import socket
    from urllib.parse import urlparse
    from splat_compute_worker.server import RotatingJSONLLogger

    log_file = tmp_path / "logs" / "bridge.jsonl"
    logger = RotatingJSONLLogger(log_file, max_bytes=1024, backup_count=2)
    for idx in range(40):
        logger.write({"event": "http_request", "method": "GET", "path": f"/v1/item/{idx}", "status": 200})
    assert log_file.is_file() and log_file.with_name("bridge.jsonl.1").is_file()

    base_url, token, _, _ = live_server
    parsed = urlparse(base_url)
    with socket.create_connection((parsed.hostname, parsed.port), timeout=5) as sock:
        sock.sendall(f"POST /v1/jobs HTTP/1.1\r\nHost: {parsed.hostname}:{parsed.port}\r\nAuthorization: Bearer {token}\r\nContent-Length: 100\r\n\r\nshort".encode("utf-8"))
        sock.shutdown(socket.SHUT_WR)
        resp = b"".join(iter(lambda: sock.recv(4096), b""))
    assert b"400" in resp.splitlines()[0] and b"incompleteBody" in resp


def test_prebuilt_gsplat_wheel_resolution_and_sha_verified_fallback(tmp_path: Path, monkeypatch):
    import io
    import sys
    import types

    from splat_compute_worker import remote_payload

    # 1. Exact ABI match for Colab cp313 + torch 2.14.x + CUDA 13.0 on Linux x86_64.
    spec = remote_payload._resolve_prebuilt_gsplat_wheel(
        python_tag="cp313",
        torch_version="2.14.1+cu130",
        cuda_version="13.0",
        machine="x86_64",
        system_name="Linux",
    )
    assert spec is not None
    assert spec["filename"] == "gsplat-1.5.3-cp313-cp313-linux_x86_64.whl"
    assert spec["url"].startswith("https://github.com/SplatsFactory/splat-compute-worker/releases/download/")
    assert len(spec["sha256"]) == 64

    # 2. Mismatched PyTorch/Python/OS or explicit opt-out returns None (safe JIT fallback).
    assert remote_payload._resolve_prebuilt_gsplat_wheel(
        python_tag="cp313", torch_version="2.15.0+cu130", cuda_version="13.0", machine="x86_64", system_name="Linux"
    ) is None
    assert remote_payload._resolve_prebuilt_gsplat_wheel(
        python_tag="cp312", torch_version="2.14.1+cu130", cuda_version="13.0", machine="x86_64", system_name="Linux"
    ) is None
    assert remote_payload._resolve_prebuilt_gsplat_wheel(
        python_tag="cp313", torch_version="2.14.1+cu130", cuda_version="13.0", machine="x86_64", system_name="Darwin"
    ) is None

    monkeypatch.setenv("SPLAT_DISABLE_PREBUILT_GSPLAT", "1")
    assert remote_payload._resolve_prebuilt_gsplat_wheel(
        python_tag="cp313", torch_version="2.14.1+cu130", cuda_version="13.0", machine="x86_64", system_name="Linux"
    ) is None
    monkeypatch.delenv("SPLAT_DISABLE_PREBUILT_GSPLAT")

    # 3. Happy path: verified wheel installs via pip without reinstalling gsplat from PyPI.
    wheel_bytes = b"fake-aot-gsplat-wheel-binary"
    wheel_sha = sha256_bytes(wheel_bytes)
    monkeypatch.setattr(remote_payload, "OUT_DIR", tmp_path / "job_out_ok")
    monkeypatch.setattr(remote_payload, "EVENTS_PATH", tmp_path / "events_ok.jsonl")
    monkeypatch.setattr(
        remote_payload,
        "_resolve_prebuilt_gsplat_wheel",
        lambda: {"filename": "gsplat-1.5.3-cp313-cp313-linux_x86_64.whl", "url": "https://example.test/g.whl", "sha256": wheel_sha},
    )

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(remote_payload.urllib.request, "urlopen", lambda req, timeout=120: _FakeResp(wheel_bytes))
    fake_site = tmp_path / "fake_site"
    pip_calls: list[list[str]] = []

    def _fake_pip(cmd: list[str]) -> None:
        pip_calls.append(list(cmd))
        if any(str(arg).endswith(".whl") for arg in cmd):
            # Materialize a real fake gsplat package on disk so _purge_modules + real import succeeds.
            pkg_dir = fake_site / "gsplat" / "cuda"
            pkg_dir.mkdir(parents=True, exist_ok=True)
            (fake_site / "gsplat" / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
            (pkg_dir / "_backend.py").write_text("_C = object()\n", encoding="utf-8")
            monkeypatch.syspath_prepend(str(fake_site))

    monkeypatch.setattr(remote_payload.subprocess, "check_call", _fake_pip)
    monkeypatch.setitem(sys.modules, "gsplat", None)
    monkeypatch.setitem(sys.modules, "pytorch_msssim", None)

    remote_payload.ensure_packages(["gsplat", "pytorch-msssim"])
    assert len(pip_calls) == 2
    assert pip_calls[0][-1].endswith("gsplat-1.5.3-cp313-cp313-linux_x86_64.whl")
    assert pip_calls[1][-1] == "pytorch-msssim"
    assert "gsplat" not in pip_calls[1]
    ok_events = remote_payload.EVENTS_PATH.read_text(encoding="utf-8")
    assert "prebuilt AOT CUDA gsplat wheel ready" in ok_events

    # 4. SHA-256 mismatch warns and falls back cleanly to standard PyPI gsplat.
    monkeypatch.setattr(remote_payload, "OUT_DIR", tmp_path / "job_out_fb")
    monkeypatch.setattr(remote_payload, "EVENTS_PATH", tmp_path / "events_fb.jsonl")
    monkeypatch.setattr(remote_payload.urllib.request, "urlopen", lambda req, timeout=120: _FakeResp(b"corrupted-bytes"))
    fb_calls: list[list[str]] = []
    monkeypatch.setattr(remote_payload.subprocess, "check_call", lambda cmd: fb_calls.append(list(cmd)))
    monkeypatch.setitem(sys.modules, "gsplat", None)
    monkeypatch.setitem(sys.modules, "pytorch_msssim", None)

    remote_payload.ensure_packages(["gsplat", "pytorch-msssim"])
    assert len(fb_calls) == 1
    assert "gsplat" in fb_calls[0] and "pytorch-msssim" in fb_calls[0]
    fb_events = remote_payload.EVENTS_PATH.read_text(encoding="utf-8")
    assert "SHA-256 mismatch" in fb_events and "falling back" in fb_events

