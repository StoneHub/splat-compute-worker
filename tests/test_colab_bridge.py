"""Unit tests for ColabBridgeRunner ensuring guaranteed `colab stop` on success, failure, and cancel."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from splat_compute_worker import cli
from splat_compute_worker.colab_bridge import (
    ColabBridgeConfig,
    ColabBridgeRunner,
    redact_secrets,
)
from splat_compute_worker.protocol import sha256_bytes
from splat_compute_worker.store import JobStore


def _make_job(store: JobStore, job_id: str) -> None:
    img = b"fake-jpeg-bytes"
    rec, _ = store.create_or_get_job(
        {
            "jobId": job_id,
            "stage": "train",
            "attemptId": "a1",
            "sourceCaptureId": "c1",
            "files": [
                {
                    "role": "capture",
                    "relativePath": "img_001.jpg",
                    "byteCount": len(img),
                    "sha256": sha256_bytes(img),
                }
            ],
        }
    )
    store.receive_file_chunk(
        job_id=rec.job_id,
        role="capture",
        relative_path="img_001.jpg",
        offset=0,
        total_bytes=len(img),
        expected_sha256=sha256_bytes(img),
        is_final=True,
        data=img,
    )


def test_colab_bridge_full_lifecycle_and_guaranteed_stop(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-data")
    _make_job(store, "colab-job-1")
    commands: list[list[str]] = []
    poll_count = {"n": 0}

    def fake_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        sub = args[1] if len(args) > 1 else ""
        if sub == "download":
            local_dest = Path(args[-1])
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            local_dest.write_bytes(b"ply\nformat binary_little_endian 1.0\nend_header\n")
            return subprocess.CompletedProcess(args, 0, "Downloaded", "")
        if sub == "exec" and "_colab_poll.py" in args[-1]:
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                payload = {
                    "events": [
                        {
                            "kind": "progress",
                            "phase": "training",
                            "detail": "Step 500 / 1000",
                            "current": 500,
                            "total": 1000,
                            "gpu": {"utilizationPercent": 96.0},
                        },
                        {
                            "kind": "artifact",
                            "phase": "training",
                            "detail": "Preview ready",
                            "remoteArtifact": {
                                "kind": "preview-splat",
                                "label": "preview_step_000500.ply",
                                "remotePath": "/content/job_out/preview_step_000500.ply",
                                "step": 500,
                            },
                        },
                    ],
                    "finished": False,
                }
            else:
                payload = {
                    "events": [
                        {
                            "kind": "finished",
                            "phase": "completed",
                            "detail": "Done on L4",
                        }
                    ],
                    "finished": True,
                }
            return subprocess.CompletedProcess(args, 0, "SPLAT_POLL_JSON:" + json.dumps(payload), "")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01),
        command_runner=fake_colab,
    )
    runner.start("colab-job-1")

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        rec = store.get_job("colab-job-1")
        if rec and rec.state in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.02)

    rec = store.get_job("colab-job-1")
    assert rec is not None
    assert rec.state == "succeeded"
    assert any(a["kind"] == "preview-splat" for a in rec.artifacts)
    assert any(cmd[1:3] == ["new", "-s"] and "--gpu" in cmd for cmd in commands)
    assert any(cmd[1:3] == ["stop", "-s"] for cmd in commands), "colab stop MUST always run"


def test_colab_bridge_stops_vm_on_failure(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-fail")
    _make_job(store, "colab-job-fail")
    commands: list[list[str]] = []

    def failing_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        if len(args) > 1 and args[1] == "upload":
            return subprocess.CompletedProcess(args, 1, "", "network drop")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01),
        command_runner=failing_colab,
    )
    runner.start("colab-job-fail")

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        rec = store.get_job("colab-job-fail")
        if rec and rec.state == "failed":
            break
        time.sleep(0.02)

    rec = store.get_job("colab-job-fail")
    assert rec is not None
    assert rec.state == "failed"
    assert any(cmd[1:3] == ["stop", "-s"] for cmd in commands), "colab stop MUST run even after failure"


def test_colab_bridge_stops_vm_on_cancel(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-cancel")
    _make_job(store, "colab-job-cancel")
    commands: list[list[str]] = []
    started_polling = threading.Event()

    def slow_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        if len(args) > 1 and args[1] == "exec" and "_colab_poll.py" in args[-1]:
            started_polling.set()
            return subprocess.CompletedProcess(
                args, 0, 'SPLAT_POLL_JSON:{"events":[],"finished":false}', ""
            )
        return subprocess.CompletedProcess(args, 0, "OK", "")

    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.05),
        command_runner=slow_colab,
    )
    runner.start("colab-job-cancel")
    assert started_polling.wait(timeout=3.0)
    runner.cancel("colab-job-cancel")

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        rec = store.get_job("colab-job-cancel")
        if rec and rec.state == "cancelled":
            break
        time.sleep(0.02)

    rec = store.get_job("colab-job-cancel")
    assert rec is not None
    assert rec.state == "cancelled"
    assert any(cmd[1:3] == ["stop", "-s"] for cmd in commands), "colab stop MUST run on cancel"


def _run_to_completion(store: JobStore, job_id: str, fake_colab, config: ColabBridgeConfig | None = None) -> object:
    runner = ColabBridgeRunner(
        store,
        config=config or ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01),
        command_runner=fake_colab,
    )
    runner.start(job_id)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        rec = store.get_job(job_id)
        if rec and rec.state in ("succeeded", "failed", "cancelled"):
            return rec
        time.sleep(0.02)
    return store.get_job(job_id)


def test_colab_upload_dir_created_before_parts(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-uploaddir")
    _make_job(store, "colab-job-updir")
    commands: list[list[str]] = []

    def fake_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands.append(list(args))
        if len(args) > 1 and args[1] == "exec" and "_colab_poll.py" in args[-1]:
            return subprocess.CompletedProcess(
                args, 0, 'SPLAT_POLL_JSON:{"events":[{"kind":"finished","phase":"completed","detail":"done"}],"finished":true}', ""
            )
        return subprocess.CompletedProcess(args, 0, "OK", "")

    rec = _run_to_completion(store, "colab-job-updir", fake_colab)
    assert rec is not None and rec.state == "succeeded"

    mkdir_idx: int | None = None
    first_part_upload: int | None = None
    for i, cmd in enumerate(commands):
        if cmd[1:2] == ["exec"] and Path(cmd[-1]).name == "_colab_mkdir_upload.py":
            assert 'makedirs("/content/upload"' in Path(cmd[-1]).read_text(encoding="utf-8")
            mkdir_idx = i
        elif cmd[1:2] == ["upload"] and "inputs.tar.part" in cmd[-1] and first_part_upload is None:
            first_part_upload = i
    assert mkdir_idx is not None, "/content/upload must be created before uploading parts"
    assert first_part_upload is not None
    assert mkdir_idx < first_part_upload
    for cmd in commands:
        if cmd[1:2] == ["upload"] and "inputs.tar.part" in cmd[-1]:
            assert cmd[-1].startswith("/content/upload/"), f"part uploaded to missing dir: {cmd[-1]}"


def test_colab_errors_are_scrubbed_of_tokens(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-redact")
    runner = ColabBridgeRunner(
        store,
        command_runner=lambda args, timeout: subprocess.CompletedProcess(
            args,
            1,
            "oauth url https://colab.google/x?access_token=ya29.TOPSECRET&x=1",
            "denied: colab-runtime-proxy-token=abc123 Authorization: Bearer sk-topsecret",
        ),
    )
    with pytest.raises(RuntimeError) as excinfo:
        runner._colab("new", "-s", "s1")
    message = str(excinfo.value)
    for secret in ("ya29.TOPSECRET", "abc123", "sk-topsecret"):
        assert secret not in message, f"leaked secret in error text: {message}"
    assert message.count("[REDACTED]") >= 3


def test_redact_secrets_helper():
    text = (
        "colab-runtime-proxy-token=abc Authorization: Bearer xyz "
        "access_token=ya29.q https://h?token=abc&page=2"
    )
    redacted = redact_secrets(text)
    assert "abc " not in redacted and "xyz" not in redacted and "ya29.q" not in redacted
    assert "page=2" in redacted  # unrelated query params survive


def test_colab_poll_survives_transient_timeout(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-to-recover")
    _make_job(store, "colab-job-to1")
    poll_calls = {"n": 0}

    def flaky_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        if len(args) > 1 and args[1] == "exec" and "_colab_poll.py" in args[-1]:
            poll_calls["n"] += 1
            if poll_calls["n"] == 1:
                raise subprocess.TimeoutExpired(cmd=args, timeout=90)
            return subprocess.CompletedProcess(
                args, 0, 'SPLAT_POLL_JSON:{"events":[{"kind":"finished","phase":"completed","detail":"done"}],"finished":true}', ""
            )
        return subprocess.CompletedProcess(args, 0, "OK", "")

    rec = _run_to_completion(store, "colab-job-to1", flaky_colab)
    assert rec is not None and rec.state == "succeeded"
    assert poll_calls["n"] == 2
    log = store.events_log_path("colab-job-to1").read_text(encoding="utf-8")
    assert '"kind":"warning"' in log or '"kind": "warning"' in log


def test_colab_poll_fails_after_consecutive_timeouts(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-to-fail")
    _make_job(store, "colab-job-to2")
    poll_calls = {"n": 0}
    commands: list[list[str]] = []

    def always_timeout(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands.append(list(args))
        if len(args) > 1 and args[1] == "exec" and "_colab_poll.py" in args[-1]:
            poll_calls["n"] += 1
            raise subprocess.TimeoutExpired(cmd=args, timeout=90)
        return subprocess.CompletedProcess(args, 0, "OK", "")

    rec = _run_to_completion(
        store,
        "colab-job-to2",
        always_timeout,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01, max_poll_timeouts=2),
    )
    assert rec is not None and rec.state == "failed"
    assert poll_calls["n"] == 3  # limit of 2 consecutive timeouts, then fail on the 3rd
    log = store.events_log_path("colab-job-to2").read_text(encoding="utf-8")
    assert log.count("Colab poll timed out") >= 2
    assert any(cmd[1:3] == ["stop", "-s"] for cmd in commands), "colab stop MUST run after poll failure"


def test_colab_scripts_are_per_job(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-iso")
    _make_job(store, "colab-job-iso")
    exec_scripts: list[Path] = []

    def fake_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        if len(args) > 1 and args[1] == "exec":
            exec_scripts.append(Path(args[-1]))
            if "_colab_poll.py" in args[-1]:
                return subprocess.CompletedProcess(
                    args, 0, 'SPLAT_POLL_JSON:{"events":[{"kind":"finished","phase":"completed","detail":"done"}],"finished":true}', ""
                )
        return subprocess.CompletedProcess(args, 0, "OK", "")

    rec = _run_to_completion(store, "colab-job-iso", fake_colab)
    assert rec is not None and rec.state == "succeeded"
    job_dir = store.job_dir("colab-job-iso").resolve()
    assert exec_scripts, "expected exec scripts to run"
    poll_scripts = [p for p in exec_scripts if p.name == "_colab_poll.py"]
    trigger_scripts = [p for p in exec_scripts if p.name == "_colab_start_trigger.py"]
    assert poll_scripts and trigger_scripts
    for script in poll_scripts + trigger_scripts:
        assert script.resolve().parent == job_dir, f"script escaped per-job dir: {script}"
    assert not (store.data_dir / "_colab_poll.py").exists()
    assert not (store.data_dir / "_colab_start_trigger.py").exists()


def test_colab_config_passed_before_subcommand(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-cfg")
    seen: list[list[str]] = []

    def fake(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        seen.append(list(args))
        return subprocess.CompletedProcess(args, 0, "OK", "")

    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(colab_config="/opt/colab.json"),
        command_runner=fake,
    )
    runner._colab("stop", "-s", "s1", timeout=5, check=False)
    assert seen[0] == ["colab", "--config", "/opt/colab.json", "stop", "-s", "s1"]


def test_cli_passes_colab_config(monkeypatch, tmp_path: Path):
    captured: dict[str, ColabBridgeRunner] = {}

    def fake_serve(host: str, port: int, data_dir: Path, token: str, runner: ColabBridgeRunner, banner: str) -> int:
        captured["runner"] = runner
        return 0

    monkeypatch.setattr(cli, "_serve", fake_serve)
    rc = cli.main_colab_bridge(
        ["--no-auth", "--data-dir", str(tmp_path / "cli-data"), "--colab-config", "/opt/colab.json"]
    )
    assert rc == 0
    assert captured["runner"].config.colab_config == "/opt/colab.json"


def test_redact_secrets_handles_json_and_uppercase_tokens():
    raw = (
        '{"access_token": "ya29.secret", "REFRESH_TOKEN": "1//ref", '
        '"msg": "Bearer eyJ.abc TOKEN=xyz colab-runtime-proxy-token=jwt.123"}'
    )
    cleaned = redact_secrets(raw)
    for secret in ("ya29.secret", "1//ref", "eyJ.abc", "xyz", "jwt.123"):
        assert secret not in cleaned
    assert "TOKEN=[REDACTED]" in cleaned


def test_colab_poll_fails_after_consecutive_nonzero_exits(tmp_path: Path):
    store = JobStore(tmp_path / "bridge-nz-fail")
    _make_job(store, "colab-job-nz")
    commands: list[list[str]] = []

    def bad_poll(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands.append(list(args))
        if len(args) > 1 and args[1] == "exec" and "_colab_poll.py" in args[-1]:
            return subprocess.CompletedProcess(args, 1, "", "session expired")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    rec = _run_to_completion(
        store,
        "colab-job-nz",
        bad_poll,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01, max_poll_timeouts=2),
    )
    assert rec is not None and rec.state == "failed"
    assert any(cmd[1:3] == ["stop", "-s"] for cmd in commands)


def test_sparse_snapshot_ply_initializes_identity_quaternion(tmp_path: Path):
    import struct
    from splat_compute_worker import remote_payload

    try:
        import numpy as np
    except ImportError:
        pytest.skip("numpy not installed in base venv")

    out = tmp_path / "sparse_preview.ply"
    pts = np.array([[1.0, 2.0, 3.0, 255.0, 128.0, 0.0]], dtype=np.float32)
    remote_payload.write_sparse_snapshot_ply(out, pts)
    raw = out.read_bytes()
    body = raw.split(b"end_header\n", 1)[1]
    vals = struct.unpack("<14f", body)
    assert vals[10:14] == (1.0, 0.0, 0.0, 0.0)


def test_safe_extract_tar_rejects_traversal_and_symlinks(tmp_path: Path):
    import io
    import tarfile
    from splat_compute_worker import remote_payload

    bad_tar = tmp_path / "evil.tar"
    with tarfile.open(bad_tar, "w") as tar:
        info = tarfile.TarInfo("../escape.txt")
        data = b"pwn"
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unsafe tar path"):
        remote_payload._safe_extract_tar(bad_tar, tmp_path / "out")

    link_tar = tmp_path / "link.tar"
    with tarfile.open(link_tar, "w") as tar:
        info = tarfile.TarInfo("sym")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
    with pytest.raises(ValueError, match="Unsupported tar entry"):
        remote_payload._safe_extract_tar(link_tar, tmp_path / "out2")


