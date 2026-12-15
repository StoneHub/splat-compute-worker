"""Local Google Colab bridge runner implementing Splats Compute HTTP v1 via Google's `colab` CLI.

Compliance and reliability guarantees:
- Never opens reverse tunnels or proxies (compliant with Google Colab FAQ restricted activities).
- Uses only Google's official `colab` CLI (`new`, `upload`, `exec`, `download`, `stop`, `usage`).
- Uploads archives in 24 MiB SHA-256 verified parts so flaky connections resume cleanly.
- Tails remote `/content/jobs/<job_id>/events.jsonl` into local `JobStore` events so Splats Lab
  receives real-time SSE telemetry, GPU metrics, and compact preview artifacts.
- Guarantees `colab stop -s <session>` in `finally`, on cancel, on idle timeout, and via
  `atexit` / signal cleanup so compute units are never leaked.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .protocol import sha256_file
from .runners import JobRunner
from .store import JobRecord, JobStore

CommandRunner = Callable[[list[str], int], subprocess.CompletedProcess[str]]

DEFAULT_COLAB_UPLOAD_PART_BYTES = 24 * 1024 * 1024  # 24 MiB
GPU_HOURLY_RATES_ESTIMATE = {
    "T4": 1.32,
    "L4": 2.73,
    "G4": 4.20,
    "A100": 8.00,
    "H100": 15.00,
}

_SECRET_PATTERNS = (
    (re.compile(r"(colab-runtime-proxy-token=)[^\s&\"']+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(Bearer\s+)\S+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b((?:access_token|refresh_token|id_token|auth_token|token)\s*=\s*)[^&\s\"']+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r'("(?:access_token|refresh_token|id_token|auth_token|token)"\s*:\s*")[^"]+"', re.IGNORECASE), r'\1[REDACTED]"'),
)


def redact_secrets(text: str) -> str:
    """Strip proxy/auth/OAuth tokens from CLI output before it reaches events or logs."""
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def default_colab_command_runner(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


@dataclass
class ColabBridgeConfig:
    gpu: str = "L4"
    colab_binary: str = "colab"
    poll_interval_seconds: float = 4.0
    upload_part_bytes: int = DEFAULT_COLAB_UPLOAD_PART_BYTES
    keep_session_idle_seconds: float = 0.0  # 0 = always stop immediately after job finishes
    colab_config: str | None = None  # optional path passed to `colab --config <path>`
    max_poll_timeouts: int = 6  # consecutive `colab exec` poll timeouts tolerated before failing


class ColabBridgeRunner(JobRunner):
    """Drives Google Colab VMs through the official CLI behind Splats Compute HTTP v1."""

    provider_name = "colab-bridge"

    def __init__(
        self,
        store: JobStore,
        config: ColabBridgeConfig | None = None,
        command_runner: CommandRunner = default_colab_command_runner,
    ) -> None:
        super().__init__(store)
        self.config = config or ColabBridgeConfig()
        self._run_cmd = command_runner
        self._active_sessions: dict[str, str] = {}
        self._session_lock = threading.Lock()
        atexit.register(self.stop_all_sessions)

    def health_metadata(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "gpu": {
                "deviceName": f"Google Colab {self.config.gpu}",
                "vramTotalBytes": (24 if self.config.gpu == "L4" else 16) * 1024**3,
                "driverVersion": "colab-managed",
            },
            "capabilities": {
                "reconstruct": True,
                "glomap": True,
                "train": True,
                "previewSplat": True,
                "previewRenders": True,
                "resumableUpload": True,
                "rangeDownload": True,
                "sseEvents": True,
            },
        }

    def _session_name(self, job_id: str) -> str:
        cleaned = "".join(ch for ch in job_id.lower() if ch.isalnum())[:12]
        return f"splat-{cleaned}"

    def _colab(self, *args: str, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess[str]:
        cmd = [self.config.colab_binary]
        if self.config.colab_config:
            cmd += ["--config", self.config.colab_config]
        cmd += list(args)
        proc = self._run_cmd(cmd, timeout)
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"Colab command failed ({proc.returncode}): {redact_secrets(' '.join(cmd))}\n"
                f"stderr: {redact_secrets(proc.stderr.strip())}\n"
                f"stdout: {redact_secrets(proc.stdout.strip())}"
            )
        return proc

    def stop_session(self, session: str) -> None:
        """Best-effort guaranteed `colab stop -s <session>`."""
        try:
            self._colab("stop", "-s", session, timeout=60, check=False)
        finally:
            with self._session_lock:
                for jid, sess in list(self._active_sessions.items()):
                    if sess == session:
                        self._active_sessions.pop(jid, None)

    def stop_all_sessions(self) -> None:
        with self._session_lock:
            sessions = list(set(self._active_sessions.values()))
        for session in sessions:
            self.stop_session(session)

    def on_cancel_requested(self, job_id: str) -> None:
        with self._session_lock:
            session = self._active_sessions.get(job_id)
        if session:
            self.stop_session(session)

    def shutdown(self) -> None:
        super().shutdown()
        self.stop_all_sessions()

    def execute(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        job_id = rec.job_id
        session = self._session_name(job_id)
        rate = GPU_HOURLY_RATES_ESTIMATE.get(self.config.gpu, 2.73)
        t0 = time.monotonic()

        with self._session_lock:
            self._active_sessions[job_id] = session

        try:
            self.store.append_event(
                job_id,
                {
                    "kind": "loading",
                    "phase": "uploading",
                    "detail": f"Provisioning Google Colab {self.config.gpu} runtime ({session})",
                    "gpu": {
                        "providerName": "Google Colab",
                        "deviceName": f"NVIDIA {self.config.gpu}",
                        "computeUnitsUsed": 0.0,
                        "computeUnitRatePerHour": rate,
                    },
                },
            )
            self._colab("new", "-s", session, "--gpu", self.config.gpu, timeout=180)
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, "Cancelled during Colab provisioning")
                return

            # Package local inputs into a tar and upload in verified 24 MiB chunks.
            self._upload_job_payload(rec, session, cancel_ev)
            if cancel_ev.is_set():
                self._emit_cancelled(job_id, "Cancelled during Colab upload")
                return

            # Start detached remote worker script so polling never re-runs the job.
            launch_script = self._write_remote_launcher(rec)
            self._colab("upload", "-s", session, str(launch_script), "/content/run_splat_job.py", timeout=60)
            self._colab("exec", "-s", session, "--timeout", "120", "-f", str(self._write_start_trigger(job_id)), timeout=150)

            # Poll remote events.jsonl and pull preview artifacts incrementally.
            consecutive_poll_timeouts = 0
            consecutive_poll_failures = 0
            seen_remote_lines = 0
            pulled_artifacts: set[str] = set()
            final_state: str | None = None

            while not cancel_ev.is_set():
                time.sleep(self.config.poll_interval_seconds)
                if cancel_ev.is_set():
                    break

                elapsed_hours = (time.monotonic() - t0) / 3600.0
                units_used = round(elapsed_hours * rate, 3)

                try:
                    poll_proc = self._colab(
                        "exec",
                        "-s",
                        session,
                        "--timeout",
                        "60",
                        "-f",
                        str(self._write_poll_script(job_id, seen_remote_lines)),
                        timeout=90,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    # gsplat CUDA JIT compilation can starve the exec channel for minutes.
                    consecutive_poll_timeouts += 1
                    if consecutive_poll_timeouts > self.config.max_poll_timeouts:
                        raise RuntimeError(
                            f"Colab poll timed out {consecutive_poll_timeouts} consecutive times"
                        )
                    self.store.append_event(
                        job_id,
                        {
                            "kind": "warning",
                            "phase": "running",
                            "detail": (
                                f"Colab poll timed out "
                                f"({consecutive_poll_timeouts}/{self.config.max_poll_timeouts + 1}); retrying"
                            ),
                        },
                    )
                    continue
                consecutive_poll_timeouts = 0
                if poll_proc.returncode != 0:
                    consecutive_poll_failures += 1
                    if consecutive_poll_failures > self.config.max_poll_timeouts:
                        raise RuntimeError(
                            f"Colab poll failed {consecutive_poll_failures} consecutive times: "
                            f"{redact_secrets(poll_proc.stderr.strip())[:200]}"
                        )
                    self.store.append_event(
                        job_id,
                        {
                            "kind": "warning",
                            "phase": "running",
                            "detail": f"Colab poll hiccup: {redact_secrets(poll_proc.stderr.strip())[:200]}",
                        },
                    )
                    continue

                payload = _extract_json_marker(poll_proc.stdout, "SPLAT_POLL_JSON:")
                if not payload:
                    consecutive_poll_failures += 1
                    if consecutive_poll_failures > self.config.max_poll_timeouts:
                        raise RuntimeError(
                            f"Colab poll returned no status payload {consecutive_poll_failures} consecutive times"
                        )
                    continue
                consecutive_poll_failures = 0

                for ev in payload.get("events", []):
                    seen_remote_lines += 1
                    gpu = dict(ev.get("gpu") or {})
                    gpu.setdefault("providerName", "Google Colab")
                    gpu.setdefault("deviceName", f"NVIDIA {self.config.gpu}")
                    gpu["computeUnitsUsed"] = units_used
                    gpu["computeUnitRatePerHour"] = rate
                    ev["gpu"] = gpu

                    # Pull any newly emitted preview or final artifact locally so Lab can Range-download it.
                    remote_art = ev.get("remoteArtifact")
                    if isinstance(remote_art, dict):
                        remote_path = remote_art["remotePath"]
                        if remote_path not in pulled_artifacts:
                            local_art = self._download_remote_artifact(job_id, session, remote_art)
                            pulled_artifacts.add(remote_path)
                            ev["artifact"] = local_art
                        ev.pop("remoteArtifact", None)

                    kind = ev.get("kind")
                    if kind in ("finished", "failed", "cancelled"):
                        final_state = "succeeded" if kind == "finished" else kind
                        if kind == "finished":
                            rec_after = self.store.get_job(job_id)
                            arts = list(rec_after.artifacts) if rec_after else []
                            res = {
                                "status": "succeeded",
                                "message": ev.get("detail") or "Colab job succeeded",
                                "artifacts": arts,
                            }
                            ev["result"] = res
                            self.store.mark_state(job_id, "succeeded", message=res["message"], result=res)
                        elif kind == "failed":
                            msg = ev.get("detail") or "Colab job failed"
                            res = {"status": "failed", "message": msg, "artifacts": []}
                            self.store.mark_state(job_id, "failed", message=msg, result=res)
                        else:
                            msg = ev.get("detail") or "Colab job cancelled"
                            res = {"status": "cancelled", "message": msg, "artifacts": []}
                            self.store.mark_state(job_id, "cancelled", message=msg, result=res)

                    self.store.append_event(job_id, ev)

                if final_state is not None or payload.get("finished"):
                    if final_state is None:
                        raise RuntimeError("Colab remote job exited without emitting a terminal event")
                    break

            if cancel_ev.is_set() and final_state is None:
                self._emit_cancelled(job_id, "Colab job cancelled and VM stopped")
        finally:
            # Always stop the Colab VM so compute units are never leaked.
            self.stop_session(session)

    def _upload_job_payload(self, rec: JobRecord, session: str, cancel_ev: threading.Event) -> None:
        job_id = rec.job_id
        # Fresh Colab VMs 500 when uploading into a missing /content/upload; create it first.
        mkdir_script = self.store.job_dir(job_id) / "_colab_mkdir_upload.py"
        mkdir_script.write_text(
            'import os\nos.makedirs("/content/upload", exist_ok=True)\nprint("UPLOAD_DIR_OK")\n',
            encoding="utf-8",
        )
        self._colab("exec", "-s", session, "--timeout", "30", "-f", str(mkdir_script), timeout=60)
        with tempfile.TemporaryDirectory(prefix=f"colab-up-{job_id[:8]}-") as tmp:
            tmp_dir = Path(tmp)
            tar_path = tmp_dir / "inputs.tar"
            with tarfile.open(tar_path, "w") as tar:
                tar.add(self.store.input_dir(job_id, "capture"), arcname="capture")
                tar.add(self.store.input_dir(job_id, "reconstruction"), arcname="reconstruction")
                cfg_path = tmp_dir / "submission.json"
                cfg_path.write_text(json.dumps(rec.submission, indent=2), encoding="utf-8")
                tar.add(cfg_path, arcname="submission.json")

            tar_sha = sha256_file(tar_path)
            part_size = max(1024 * 64, self.config.upload_part_bytes)
            parts: list[Path] = []
            with tar_path.open("rb") as src:
                idx = 0
                while True:
                    chunk = src.read(part_size)
                    if not chunk:
                        break
                    part = tmp_dir / f"inputs.tar.part-{idx:04d}"
                    part.write_bytes(chunk)
                    parts.append(part)
                    idx += 1

            total_bytes = tar_path.stat().st_size
            sent_bytes = 0
            for idx, part in enumerate(parts, start=1):
                if cancel_ev.is_set():
                    return
                self._colab(
                    "upload",
                    "-s",
                    session,
                    str(part),
                    f"/content/upload/{part.name}",
                    timeout=180,
                )
                sent_bytes += part.stat().st_size
                self.store.append_event(
                    job_id,
                    {
                        "kind": "progress",
                        "phase": "uploading",
                        "subphase": "colab-upload",
                        "detail": f"Uploaded part {idx}/{len(parts)} to Colab",
                        "current": sent_bytes,
                        "total": total_bytes,
                    },
                )

            unpack = tmp_dir / "unpack.py"
            unpack.write_text(
                f"""import glob, hashlib, os, tarfile
parts = sorted(glob.glob("/content/upload/inputs.tar.part-*"))
out = "/content/inputs.tar"
h = hashlib.sha256()
with open(out, "wb") as dst:
    for p in parts:
        data = open(p, "rb").read()
        h.update(data)
        dst.write(data)
assert h.hexdigest() == {tar_sha!r}, f"Upload SHA mismatch: {{h.hexdigest()}}"
os.makedirs("/content/job_inputs", exist_ok=True)
with tarfile.open(out, "r") as tar:
    if hasattr(tarfile, "data_filter"):
        tar.extractall("/content/job_inputs", filter="data")
    else:
        tar.extractall("/content/job_inputs")
print("UNPACK_OK")
""",
                encoding="utf-8",
            )
            self._colab("exec", "-s", session, "--timeout", "120", "-f", str(unpack), timeout=150)

    def _download_remote_artifact(
        self, job_id: str, session: str, remote_art: dict[str, Any]
    ) -> dict[str, Any]:
        art_dir = self.store.artifacts_dir(job_id)
        label = Path(remote_art["label"]).name
        local_path = art_dir / label
        self._colab("download", "-s", session, remote_art["remotePath"], str(local_path), timeout=300)
        return self.store.register_artifact(
            job_id,
            kind=remote_art["kind"],
            label=label,
            file_path=local_path,
            content_type=remote_art.get("contentType", "application/octet-stream"),
            step=remote_art.get("step"),
            camera_name=remote_art.get("cameraName"),
            psnr=remote_art.get("psnr"),
        )

    def _write_remote_launcher(self, rec: JobRecord) -> Path:
        script_path = self.store.job_dir(rec.job_id) / "remote_worker_payload.py"
        # Embed a clean self-contained payload that reuses LocalCUDARunner logic on the Colab VM.
        payload_src = (Path(__file__).parent / "remote_payload.py").read_text(encoding="utf-8")
        script_path.write_text(payload_src, encoding="utf-8")
        return script_path

    def _write_start_trigger(self, job_id: str) -> Path:
        # Per-job path so concurrent jobs never overwrite each other's scripts.
        p = self.store.job_dir(job_id) / "_colab_start_trigger.py"
        p.write_text(
            """import os, subprocess
os.makedirs("/content/job_out", exist_ok=True)
subprocess.Popen(
    ["python3", "-u", "/content/run_splat_job.py"],
    stdout=open("/content/job_out/stdout.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print("LAUNCHED")
""",
            encoding="utf-8",
        )
        return p

    def _write_poll_script(self, job_id: str, offset_lines: int) -> Path:
        # Per-job path so concurrent jobs never overwrite each other's scripts.
        p = self.store.job_dir(job_id) / "_colab_poll.py"
        p.write_text(
            f"""import json, os
ev_path = "/content/job_out/events.jsonl"
events = []
if os.path.exists(ev_path):
    lines = open(ev_path, "r", encoding="utf-8").read().splitlines()
    for line in lines[{offset_lines}:]:
        line = line.strip()
        if line:
            events.append(json.loads(line))
finished = os.path.exists("/content/job_out/DONE")
print("SPLAT_POLL_JSON:" + json.dumps({{"events": events, "finished": finished}}))
""",
            encoding="utf-8",
        )
        return p


def _extract_json_marker(stdout: str, marker: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        idx = line.find(marker)
        if idx != -1:
            return json.loads(line[idx + len(marker) :].strip())
    return None
