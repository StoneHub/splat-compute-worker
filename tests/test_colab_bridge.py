"""Unit tests for ColabBridgeRunner ensuring guaranteed `colab stop` on success, failure, and cancel."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

from splat_compute_worker.colab_bridge import ColabBridgeConfig, ColabBridgeRunner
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

