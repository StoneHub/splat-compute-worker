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


def _make_job(
    store: JobStore,
    job_id: str,
    *,
    source_capture_id: str = "c1",
    filename: str = "img_001.jpg",
    blob: bytes = b"fake-jpeg-bytes",
) -> None:
    rec, _ = store.create_or_get_job(
        {
            "jobId": job_id,
            "stage": "train",
            "attemptId": f"att-{job_id}",
            "sourceCaptureId": source_capture_id,
            "files": [{"role": "capture", "relativePath": filename, "byteCount": len(blob), "sha256": sha256_bytes(blob)}],
        }
    )
    store.receive_file_chunk(
        job_id=rec.job_id, role="capture", relative_path=filename, offset=0,
        total_bytes=len(blob), expected_sha256=sha256_bytes(blob), is_final=True, data=blob,
    )


def _finish_job(store: JobStore, job_id: str, state: str = "succeeded", msg: str = "done") -> None:
    kind = "finished" if state == "succeeded" else state
    phase = "completed" if state == "succeeded" else state
    store.finish_job(
        job_id, state, message=msg,
        result={"status": state, "message": msg, "artifacts": []},
        event_payload={"kind": kind, "phase": phase, "detail": msg},
    )


_DONE_POLL_STDOUT = 'SPLAT_POLL_JSON:{"events":[{"kind":"finished","phase":"completed","detail":"done"}],"finished":true}'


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
    captured: dict[str, object] = {}

    def fake_serve(
        host: str,
        port: int,
        data_dir: Path,
        token: str,
        runner: ColabBridgeRunner,
        banner: str,
        **kwargs,
    ) -> int:
        captured["runner"] = runner
        captured["token"] = token
        captured["kwargs"] = kwargs
        return 0

    monkeypatch.setattr(cli, "_serve", fake_serve)
    token_file = tmp_path / "cfg" / "token"
    rc = cli.main_colab_bridge(
        [
            "--data-dir",
            str(tmp_path / "cli-data"),
            "--token-file",
            str(token_file),
            "--colab-config",
            "/opt/colab.json",
        ]
    )
    assert rc == 0
    assert isinstance(captured["runner"], ColabBridgeRunner)
    assert captured["runner"].config.colab_config == "/opt/colab.json"
    assert isinstance(captured["token"], str) and len(captured["token"]) >= 32
    assert token_file.exists()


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




def test_colab_bridge_enforces_loopback_and_auth(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("SPLAT_COLAB_BRIDGE_TOKEN", raising=False)
    token_file = tmp_path / "cfg" / "token"

    for bad_argv in (
        ["--host", "0.0.0.0", "--token-file", str(token_file)],
        ["--host", "192.168.1.10", "--token-file", str(token_file)],
        ["--no-auth", "--token-file", str(token_file)],
        ["--token", "", "--token-file", str(token_file)],
    ):
        with pytest.raises(SystemExit) as excinfo:
            cli.main_colab_bridge(bad_argv)
        assert excinfo.value.code == 2

    for bad_worker in (
        ["--no-auth", "--runner", "cuda", "--host", "127.0.0.1"],
        ["--no-auth", "--runner", "mock", "--host", "0.0.0.0"],
    ):
        with pytest.raises(SystemExit) as excinfo:
            cli.main_worker(bad_worker)
        assert excinfo.value.code == 2

    seen_hosts: list[str] = []
    monkeypatch.setattr(cli, "_serve", lambda host, *a, **kw: seen_hosts.append(host) or 0)
    for host in ("127.0.0.1", "localhost", "::1"):
        assert cli.main_colab_bridge(["--host", host, "--data-dir", str(tmp_path / "data"), "--token-file", str(token_file)]) == 0
    assert seen_hosts == ["127.0.0.1", "localhost", "::1"]


def test_persistent_0600_token_rotate_and_symlink_rejection(tmp_path: Path, capsys):
    import os, stat
    from splat_compute_worker.colab_bridge import inspect_token_file, load_or_create_token

    token_file = tmp_path / "private" / "token"
    tok1 = load_or_create_token(token_file)
    assert len(tok1) >= 40
    assert stat.S_IMODE(os.stat(token_file.parent).st_mode) == 0o700
    assert stat.S_IMODE(os.lstat(token_file).st_mode) == 0o600
    assert load_or_create_token(token_file) == tok1

    assert cli.main_colab_bridge(["token", "--token-file", str(token_file)]) == 0
    assert capsys.readouterr().out.strip() == tok1

    assert cli.main_colab_bridge(["token", "--rotate", "--token-file", str(token_file)]) == 0
    tok2 = capsys.readouterr().out.strip()
    assert tok2 != tok1 and len(tok2) >= 40
    assert stat.S_IMODE(os.lstat(token_file).st_mode) == 0o600

    real_target = tmp_path / "elsewhere.txt"
    real_target.write_text("fake\n", encoding="utf-8")
    sym_token = tmp_path / "sym-token"
    sym_token.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        load_or_create_token(sym_token)
    audit = inspect_token_file(sym_token)
    assert audit["ok"] is False and audit["status"] == "fail"


def test_owned_session_persistence_retry_and_unresolved_retention(tmp_path: Path):
    import re
    from splat_compute_worker.colab_bridge import load_owned_sessions, owned_sessions_path

    # 1. Random session name persisted BEFORE `colab new`; stop retried once and cleared.
    store = JobStore(tmp_path / "own-ok")
    _make_job(store, "job-own-1")
    seen_before_new: dict[str, dict] = {}
    stop_attempts = {"n": 0}

    def retry_once(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        sub = args[1] if len(args) > 1 else ""
        if sub == "new":
            seen_before_new.update(load_owned_sessions(store.data_dir))
        elif sub == "exec" and "_colab_poll.py" in args[-1]:
            return subprocess.CompletedProcess(args, 0, _DONE_POLL_STDOUT, "")
        elif sub == "stop":
            stop_attempts["n"] += 1
            return subprocess.CompletedProcess(args, 1 if stop_attempts["n"] == 1 else 0, "", "transient")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    assert _run_to_completion(store, "job-own-1", retry_once).state == "succeeded"
    assert len(seen_before_new) == 1 and re.fullmatch(r"splat-[0-9a-f]{12}", next(iter(seen_before_new)))
    assert stop_attempts["n"] == 2 and load_owned_sessions(store.data_dir) == {}

    # 2. Failed stop + session still listed -> retained on disk as unresolved (never calls `--all`).
    store2 = JobStore(tmp_path / "own-stuck")
    _make_job(store2, "job-own-2")
    commands2: list[list[str]] = []
    stuck = {"name": ""}

    def stuck_stop(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands2.append(list(args))
        sub = args[1] if len(args) > 1 else ""
        if sub == "new":
            stuck["name"] = args[3]
        elif sub == "exec" and "_colab_poll.py" in args[-1]:
            return subprocess.CompletedProcess(args, 0, _DONE_POLL_STDOUT, "")
        elif sub == "stop":
            return subprocess.CompletedProcess(args, 1, "", "API 503 colab-runtime-proxy-token=secret99")
        elif sub == "sessions":
            return subprocess.CompletedProcess(args, 0, f"Active: {stuck['name']} (L4)\n", "")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    assert _run_to_completion(store2, "job-own-2", stuck_stop).state == "succeeded"
    assert not any("--all" in cmd for cmd in commands2)
    persisted = load_owned_sessions(store2.data_dir)
    assert stuck["name"] in persisted and persisted[stuck["name"]]["state"] == "unresolved"
    assert "secret99" not in (persisted[stuck["name"]].get("lastStopError") or "")
    assert owned_sessions_path(store2.data_dir).is_file()

    # 3. Failed stop + `colab sessions` confirms empty -> clear ownership.
    store3 = JobStore(tmp_path / "own-gone")
    runner3 = ColabBridgeRunner(
        store3,
        command_runner=lambda args, timeout: (
            subprocess.CompletedProcess(args, 1, "", "not found")
            if args[1] == "stop"
            else subprocess.CompletedProcess(args, 0, "[colab] No active sessions found on server.\n", "")
        ),
    )
    runner3._record_owned_session("splat-deadbeef1234", "job-gone")
    assert runner3.stop_session("splat-deadbeef1234") is True
    assert load_owned_sessions(store3.data_dir) == {}


def test_resolve_colab_binary_prefers_sys_executable_dir(monkeypatch, tmp_path: Path):
    import sys
    from splat_compute_worker import colab_bridge

    def _mk_exe(p: Path) -> Path:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("#!/bin/sh\n", encoding="utf-8")
        p.chmod(0o755)
        return p

    fake_py = _mk_exe(tmp_path / "venv" / "bin" / "python3")
    venv_colab = _mk_exe(tmp_path / "venv" / "bin" / "colab")
    local_colab = _mk_exe(tmp_path / "home" / ".local" / "bin" / "colab")
    monkeypatch.setattr(sys, "executable", str(fake_py))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))

    assert colab_bridge.resolve_colab_binary("colab") == str(venv_colab)
    venv_colab.unlink()
    assert colab_bridge.resolve_colab_binary("colab") == str(local_colab)


def test_health_and_authenticated_status_endpoint_with_caching(monkeypatch, tmp_path: Path):
    import urllib.error, urllib.request
    from splat_compute_worker import colab_bridge
    from splat_compute_worker.server import SplatComputeHTTPServer

    store = JobStore(tmp_path / "status-data")
    usage_calls = {"n": 0}

    def fake_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        if args[-1] == "usage":
            usage_calls["n"] += 1
            return subprocess.CompletedProcess(args, 0, "Current balance: 990.89 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(colab_bridge, "resolve_colab_binary", lambda b="colab": None)
    runner = ColabBridgeRunner(store, config=ColabBridgeConfig(gpu="L4", status_cache_ttl_seconds=30.0), command_runner=fake_colab)
    server = SplatComputeHTTPServer(("127.0.0.1", 0), store=store, runner=runner, bearer_token="bridge-secret-xyz")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://{server.server_address[0]}:{server.server_address[1]}"

    def _get(path: str, token: str | None = None) -> tuple[int, dict]:
        req = urllib.request.Request(f"{base}{path}", headers={"Authorization": f"Bearer {token}"} if token else {})
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    try:
        code, h_miss = _get("/v1/health")
        assert code == 200 and h_miss["ok"] is False and "reason" in h_miss
        assert h_miss["gpu"]["vramTotalBytes"] is None and h_miss["capabilities"]["train"] is False and "colab" not in h_miss
        assert _get("/v1/status")[0] == 401 and _get("/v1/status", token="wrong")[0] == 401

        monkeypatch.setattr(colab_bridge, "resolve_colab_binary", lambda b="colab": "/usr/local/bin/colab")
        runner._cached_status = None
        code, h_ok = _get("/v1/health")
        assert code == 200 and h_ok["ok"] is True and h_ok["gpu"]["vramTotalBytes"] is None and h_ok["capabilities"]["train"] is True and "colab" not in h_ok

        code, st1 = _get("/v1/status", token="bridge-secret-xyz")
        assert code == 200 and usage_calls["n"] == 1
        assert st1 == {
            "ok": True, "authValid": True, "protocolVersion": 1, "provider": "colab-bridge",
            "colab": {"binaryAvailable": True, "signedIn": True, "unitsRemaining": 990.89, "burnRatePerHour": 0.0, "activeSessions": 0},
        }
        assert _get("/v1/status", token="bridge-secret-xyz") == (200, st1) and usage_calls["n"] == 1

        partial = ColabBridgeRunner(
            store, command_runner=lambda args, timeout: subprocess.CompletedProcess(args, 0, "Current balance: 12.50 compute units\n", "")
        ).status_metadata(force_refresh=True)["colab"]
        assert partial["unitsRemaining"] == 12.5 and partial["burnRatePerHour"] is None and partial["activeSessions"] is None
    finally:
        runner.shutdown()
        server.shutdown()
        server.server_close()


def test_doctor_json_ready_warnings_and_failures(monkeypatch, tmp_path: Path, capsys):
    from splat_compute_worker import colab_bridge

    data_dir, token_file = tmp_path / "doc-data", tmp_path / "cfg" / "token"
    colab_bridge.load_or_create_token(token_file)
    called_cmds: list[list[str]] = []

    def signed_in(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        called_cmds.append(list(args))
        if args[-1] == "version":
            return subprocess.CompletedProcess(args, 0, "Version: 0.8.1\n", "")
        return subprocess.CompletedProcess(args, 0, "Current balance: 990.89 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n", "")

    monkeypatch.setattr(colab_bridge, "resolve_colab_binary", lambda b="colab": "/venv/bin/colab")
    monkeypatch.setattr(cli, "resolve_colab_binary", lambda b="colab": "/venv/bin/colab")
    monkeypatch.setattr(cli, "default_colab_command_runner", signed_in)
    monkeypatch.setattr(cli, "_probe_local_endpoint", lambda host, port: {"status": "not_running", "ok": True})

    rc, report = cli.run_doctor(data_dir=data_dir, token_file=token_file, check_endpoint=False, command_runner=signed_in)
    assert rc == 0 and report["ready"] is True
    assert report["checks"]["colabBinary"]["version"] == "0.8.1"
    assert report["checks"]["colabAuth"]["unitsRemaining"] == 990.89
    assert not any("new" in cmd for cmd in called_cmds)

    assert cli.main_colab_bridge(["doctor", "--json", "--data-dir", str(data_dir), "--token-file", str(token_file)]) == 0
    assert json.loads(capsys.readouterr().out)["ready"] is True

    rc_zero, rep_zero = cli.run_doctor(
        data_dir=data_dir, token_file=token_file, check_endpoint=False,
        command_runner=lambda args, timeout: subprocess.CompletedProcess(args, 0, "Current balance: 0.00 compute units\n", ""),
    )
    assert rc_zero == 0 and rep_zero["checks"]["colabAuth"]["status"] == "warn"

    token_file.chmod(0o644)
    rc_bad, rep_bad = cli.run_doctor(
        data_dir=data_dir, token_file=token_file, check_endpoint=False,
        command_runner=lambda args, timeout: subprocess.CompletedProcess(args, 1, "", "OAuth required"),
    )
    assert rc_bad == 1 and rep_bad["ready"] is False
    assert rep_bad["checks"]["colabAuth"]["ok"] is False and rep_bad["checks"]["tokenFile"]["ok"] is False
    assert any("colab sessions" in s for s in rep_bad["nextSteps"]) and any("chmod 600" in s for s in rep_bad["nextSteps"])


def test_gc_dry_run_and_active_job_protection(tmp_path: Path, capsys):
    import os
    from splat_compute_worker.colab_bridge import _save_owned_sessions

    data_dir = tmp_path / "gc-data"
    store = JobStore(data_dir)
    _make_job(store, "job-active-upload")
    _make_job(store, "job-running")
    store.mark_state("job-running", "running")
    _make_job(store, "job-unresolved-sess")
    _finish_job(store, "job-unresolved-sess", "failed", "lost connection")
    _save_owned_sessions(data_dir, {"splat-aaaabbbbcccc": {"session": "splat-aaaabbbbcccc", "jobId": "job-unresolved-sess", "state": "unresolved"}})

    _make_job(store, "job-old-done", source_capture_id="c-old", filename="old.jpg", blob=b"X" * 4096)
    (store.artifacts_dir("job-old-done") / "final.ply").write_bytes(b"P" * 8192)
    _finish_job(store, "job-old-done", "succeeded")
    old_ts = time.time() - 10 * 86400
    os.utime(store.job_dir("job-old-done") / "job.json", (old_ts, old_ts))
    old_cache = store.cache_dir / "c-old" / "old.jpg"
    os.utime(old_cache, (old_ts, old_ts))

    assert cli.main_colab_bridge(["gc", "--dry-run", "--json", "--max-age-days", "7", "--data-dir", str(data_dir)]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["dryRun"] is True and "job-old-done" in dry["removedJobs"] and "c-old/old.jpg" in dry["removedCacheFiles"]
    assert {"job-active-upload", "job-running", "job-unresolved-sess"} <= set(dry["protectedJobs"])
    assert store.job_dir("job-old-done").exists() and old_cache.exists()

    assert cli.main_colab_bridge(["gc", "--json", "--max-age-days", "7", "--data-dir", str(data_dir)]) == 0
    real = json.loads(capsys.readouterr().out)
    assert real["dryRun"] is False and "job-old-done" in real["removedJobs"]
    assert not store.job_dir("job-old-done").exists() and not old_cache.exists()
    for kept in ("job-active-upload", "job-running", "job-unresolved-sess"):
        assert store.job_dir(kept).exists()
    assert json.loads((store.job_dir("job-running") / "job.json").read_text(encoding="utf-8"))["state"] == "running"


def test_print_launchd_valid_plist_and_no_credentials(tmp_path: Path, capsys):
    import plistlib

    data_dir, token_file, exe = tmp_path / "ld-data", tmp_path / "ld-cfg" / "token", tmp_path / "bin" / "splats-colab-bridge"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n", encoding="utf-8")

    assert cli.main_colab_bridge([
        "print-launchd", "--gpu", "L4", "--port", "8766",
        "--data-dir", str(data_dir), "--token-file", str(token_file), "--executable", str(exe),
    ]) == 0
    raw_xml = capsys.readouterr().out
    plist = plistlib.loads(raw_xml.encode("utf-8"))
    args = plist["ProgramArguments"]
    assert Path(args[0]).is_absolute() and "--host" in args and "127.0.0.1" in args
    assert "--token-file" in args and str(token_file.resolve()) in args and "--token" not in args
    assert "EnvironmentVariables" not in plist and "SPLAT_COLAB_BRIDGE_TOKEN" not in raw_xml
    assert Path(plist["StandardOutPath"]).is_absolute() and str(data_dir.resolve()) in plist["StandardOutPath"]
    assert Path(plist["StandardErrorPath"]).is_absolute()


def test_second_bridge_refuses_locked_data_dir_without_touching_running_jobs(tmp_path: Path):
    data_dir = tmp_path / "locked-data"
    store = JobStore(data_dir)
    _make_job(store, "job-live")
    store.mark_state("job-live", "running", message="busy")

    lock = cli._acquire_data_dir_lock(data_dir)
    try:
        rc = cli.main_colab_bridge(["--data-dir", str(data_dir), "--token-file", str(tmp_path / "cfg" / "token"), "--port", "0"])
        assert rc == 1
        assert json.loads((store.job_dir("job-live") / "job.json").read_text(encoding="utf-8"))["state"] == "running"
    finally:
        lock.close()


def test_ambiguous_unmapped_colab_sessions_retains_ownership(tmp_path: Path):
    from splat_compute_worker.colab_bridge import load_owned_sessions

    data_dir = tmp_path / "ambig-data"
    runner = ColabBridgeRunner(
        JobStore(data_dir),
        command_runner=lambda args, timeout: (
            subprocess.CompletedProcess(args, 1, "", "stop failed")
            if "stop" in args
            else subprocess.CompletedProcess(args, 0, "[?] gpu-l4-unmapped (running)\n", "")
        ),
    )
    runner._record_owned_session("splat-deadbeef1234", "job-1")
    assert runner.stop_session("splat-deadbeef1234") is False
    owned = load_owned_sessions(data_dir)
    assert owned["splat-deadbeef1234"]["state"] == "unresolved"


def test_detached_worker_death_fails_job_and_stops_vm(tmp_path: Path):
    store = JobStore(tmp_path / "dead-worker")
    _make_job(store, "job-dead-worker")
    commands: list[list[str]] = []

    def fake_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        commands.append(list(args))
        if len(args) > 1 and args[1] == "exec" and "_colab_poll.py" in args[-1]:
            return subprocess.CompletedProcess(args, 0, 'SPLAT_POLL_JSON:{"events":[],"finished":false,"workerAlive":false}', "")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    rec = _run_to_completion(store, "job-dead-worker", fake_colab)
    assert rec is not None and rec.state == "failed" and "exited unexpectedly" in (rec.message or "")
    assert any(cmd[1:3] == ["stop", "-s"] for cmd in commands)


def test_gc_protects_freshly_finished_job_artifacts(tmp_path: Path):
    store = JobStore(tmp_path / "fresh-gc")
    _make_job(store, "job-fresh-done")
    art = store.artifacts_dir("job-fresh-done") / "final.ply"
    art.write_bytes(b"P" * 4096)
    _finish_job(store, "job-fresh-done", "succeeded")
    report = store.garbage_collect(max_bytes=1, max_age_days=7.0, min_artifact_retention_seconds=3600.0)
    assert "job-fresh-done" not in report["removedJobs"] and art.is_file()


def test_non_loopback_worker_requires_explicit_token(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SPLAT_WORKER_TOKEN", raising=False)
    with pytest.raises(SystemExit) as exc:
        cli.main_worker(["--host", "0.0.0.0", "--data-dir", str(tmp_path / "w")])
    assert exc.value.code != 0


def test_canonical_job_id_rejects_path_like_variants(tmp_path: Path):
    store = JobStore(tmp_path / "canon")
    for bad in ("nested/id", "bad..id"):
        with pytest.raises(ValueError, match="Invalid jobId"):
            store.create_or_get_job({"jobId": bad, "stage": "reconstruct", "attemptId": "a1", "sourceCaptureId": "c1", "files": []})


def test_shutdown_during_provisioning_retains_ownership_and_stops_after_new(tmp_path: Path):
    from splat_compute_worker.colab_bridge import load_owned_sessions

    store = JobStore(tmp_path / "prov-shutdown")
    _make_job(store, "job-prov")
    in_new, release_new = threading.Event(), threading.Event()
    stopped_after_new = {"ok": False}

    def fake_colab(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        sub = args[1] if len(args) > 1 else ""
        if sub == "new":
            in_new.set()
            release_new.wait(timeout=3.0)
            return subprocess.CompletedProcess(args, 0, "OK", "")
        if sub == "stop":
            if release_new.is_set():
                stopped_after_new["ok"] = True
                return subprocess.CompletedProcess(args, 0, "stopped", "")
            return subprocess.CompletedProcess(args, 1, "", "not yet created")
        if sub == "sessions":
            return subprocess.CompletedProcess(args, 0, "No active sessions\n", "")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    runner = ColabBridgeRunner(store, config=ColabBridgeConfig(poll_interval_seconds=0.01), command_runner=fake_colab)
    runner.start("job-prov")
    assert in_new.wait(timeout=3.0)

    # Shutdown while `colab new` is still running must NOT clear ownership prematurely.
    runner.shutdown(join_timeout=0.05)
    assert len(load_owned_sessions(store.data_dir)) == 1

    # Once `colab new` settles, execute()'s finally block stops the VM and clears ownership.
    release_new.set()
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and load_owned_sessions(store.data_dir):
        time.sleep(0.02)
    assert stopped_after_new["ok"] is True
    assert load_owned_sessions(store.data_dir) == {}


def test_damaged_job_manifest_does_not_crash_startup_recovery(tmp_path: Path):
    data_dir = tmp_path / "damaged"
    bad_dir = data_dir / "jobs" / "bad-job"
    bad_dir.mkdir(parents=True)
    (bad_dir / "job.json").write_text(json.dumps({"jobId": "bad-job", "submission": {}, "state": "running"}), encoding="utf-8")
    store = JobStore(data_dir)
    assert store.get_job("bad-job") is None


def test_colab_mkdir_exec_retries_cold_kernel_timeout(tmp_path: Path):
    store = JobStore(tmp_path / "cold-kernel")
    _make_job(store, "job-cold-kernel")
    mkdir_calls = {"n": 0}

    def flaky_cold_kernel(args: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        if len(args) > 1 and args[1] == "exec" and "_colab_mkdir_upload.py" in args[-1]:
            mkdir_calls["n"] += 1
            if mkdir_calls["n"] == 1:
                raise subprocess.TimeoutExpired(cmd=args, timeout=timeout)
            return subprocess.CompletedProcess(args, 0, "UPLOAD_DIR_OK\n", "")
        if len(args) > 1 and args[1] == "exec" and "_colab_poll.py" in args[-1]:
            return subprocess.CompletedProcess(args, 0, _DONE_POLL_STDOUT, "")
        return subprocess.CompletedProcess(args, 0, "OK", "")

    rec = _run_to_completion(store, "job-cold-kernel", flaky_cold_kernel)
    assert rec is not None and rec.state == "succeeded"
    assert mkdir_calls["n"] == 2


def test_colab_remote_launcher_bundles_shared_modules_self_contained(tmp_path: Path):
    """Generated remote_worker_payload.py must extract all shared modules and run standalone."""
    import sys

    store = JobStore(tmp_path / "bundle-store")
    rec, _ = store.create_or_get_job(
        {
            "jobId": "bundle-job-1",
            "stage": "train",
            "attemptId": "b1",
            "sourceCaptureId": "c1",
            "trainingConfig": {"iterations": 100},
            "files": [],
        }
    )
    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(gpu="L4", poll_interval_seconds=0.01),
        command_runner=lambda cmd, timeout: subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr=""),
    )
    launcher = runner._write_remote_launcher(rec)
    assert launcher.is_file()

    target_root = tmp_path / "isolated_colab_root"
    check_code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('test_colab_launcher', {str(launcher)!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        f"target = __import__('pathlib').Path({str(target_root)!r}); "
        "pkg_dir = mod._extract_bundle(target); "
        "expected = ('__init__.py', 'preview.py', 'protocol.py', 'refine.py', 'colmap_utils.py', 'cuda_refine.py', 'cuda_train.py', 'remote_payload.py'); "
        "missing = [n for n in expected if not (pkg_dir / n).is_file()]; "
        "assert not missing, f'missing: {missing}'; "
        "sys.path[:] = [str(target)] + [p for p in sys.path if 'splat-compute-worker' not in p]; "
        "from splat_compute_worker import remote_payload; "
        "assert remote_payload.__file__.startswith(str(target)); "
        "assert len(remote_payload.PREBUILT_GSPLAT_WHEELS) >= 1; "
        "assert callable(remote_payload.main); "
        "assert callable(remote_payload._undistort_colmap_to_pinhole); "
        "print('BUNDLE_IMPORT_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"standalone import failed: {proc.stderr}"
    assert "BUNDLE_IMPORT_OK" in proc.stdout

