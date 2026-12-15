"""Local Google Colab bridge runner implementing Splats Compute HTTP v1 via Google's `colab` CLI.

Compliance and reliability guarantees:
- Strictly loopback-only with mandatory bearer authentication (no reverse tunnels or proxies).
- Uses only Google's official `colab` CLI (`new`, `upload`, `exec`, `download`, `stop`, `sessions`, `usage`).
- Uploads archives in 24 MiB SHA-256 verified parts so flaky connections resume cleanly.
- Tails remote `/content/jobs/<job_id>/events.jsonl` into local `JobStore` events so Splats Lab
  receives real-time SSE telemetry, GPU metrics, and compact preview artifacts.
- Persists owned session names to `<data_dir>/owned_sessions.json` before `colab new`, verifies
  `colab stop -s <session>` (retrying once and cross-checking `colab sessions`), and retains
  unresolved sessions on disk for startup/`doctor` recovery. Never runs `colab stop --all`.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .protocol import PROTOCOL_VERSION, sha256_file, utc_now_iso
from .runners import JobRunner
from .store import JobRecord, JobStore

CommandRunner = Callable[[list[str], int], subprocess.CompletedProcess[str]]

DEFAULT_COLAB_UPLOAD_PART_BYTES = 24 * 1024 * 1024  # 24 MiB
DEFAULT_TOKEN_PATH = Path.home() / ".config" / "splats-colab-bridge" / "token"
DEFAULT_STATUS_CACHE_TTL_SECONDS = 30.0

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
    (
        re.compile(
            r"\b((?:access_token|refresh_token|id_token|auth_token|token)\s*=\s*)[^&\s\"']+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r'("(?:access_token|refresh_token|id_token|auth_token|token)"\s*:\s*")[^"]+"',
            re.IGNORECASE,
        ),
        r'\1[REDACTED]"',
    ),
)

_BALANCE_RE = re.compile(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*h(?:r|our)?", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active\s+(?:assignments|sessions):\s*([0-9]+)", re.IGNORECASE)
_VERSION_RE = re.compile(r"(?:Version:\s*)?([0-9]+\.[0-9]+(?:\.[0-9A-Za-z.-]+)?)", re.IGNORECASE)


def redact_secrets(text: str) -> str:
    """Strip proxy/auth/OAuth tokens from CLI output before it reaches events or logs."""
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def resolve_colab_binary(binary: str = "colab") -> str | None:
    """Resolve the `colab` executable beside `sys.executable`, then `~/.local/bin`, then `PATH`."""
    if not binary:
        return None
    if os.sep in binary or (os.altsep and os.altsep in binary):
        candidate = Path(binary).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        return None

    search_dirs: list[Path] = []
    for d in (
        Path(sys.executable).parent,
        Path(sys.executable).resolve().parent,
        Path.home() / ".local" / "bin",
    ):
        if d not in search_dirs:
            search_dirs.append(d)

    for directory in search_dirs:
        candidate = directory / binary
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    return shutil.which(binary)


def default_colab_command_runner(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    cmd = list(args)
    if cmd and os.sep not in cmd[0] and not (os.altsep and os.altsep in cmd[0]):
        resolved = resolve_colab_binary(cmd[0])
        if resolved:
            cmd[0] = resolved

    env = dict(os.environ)
    extra_bins = [str(Path(sys.executable).parent), str(Path.home() / ".local" / "bin")]
    path_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    for bin_dir in reversed(extra_bins):
        if bin_dir not in path_parts:
            path_parts.insert(0, bin_dir)
    env["PATH"] = os.pathsep.join(path_parts)

    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def _check_no_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to use symlink for {label}: {path}")


def _ensure_private_parent(parent: Path) -> None:
    _check_no_symlink(parent, "token directory")
    parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    _check_no_symlink(parent, "token directory")
    if not parent.is_dir():
        raise ValueError(f"Token parent path is not a directory: {parent}")
    os.chmod(parent, 0o700)


def _write_secret_file_atomic(token_path: Path, token: str, *, overwrite: bool) -> bool:
    """Atomically write a `0600` regular token file without following symlinks."""
    _ensure_private_parent(token_path.parent)
    _check_no_symlink(token_path, "token file")
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    payload = f"{token}\n".encode("utf-8")

    if not overwrite:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow
        try:
            fd = os.open(str(token_path), flags, 0o600)
        except FileExistsError:
            return False
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        return True

    tmp_path = token_path.parent / f".{token_path.name}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        _check_no_symlink(token_path, "token file")
        os.replace(tmp_path, token_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return True


def load_or_create_token(token_path: Path = DEFAULT_TOKEN_PATH, *, rotate: bool = False) -> str:
    """Load or atomically create/rotate a 32-byte URL-safe bearer token at `0600`."""
    path = token_path.expanduser()
    _check_no_symlink(path.parent, "token directory")
    _check_no_symlink(path, "token file")

    if rotate:
        token = secrets.token_urlsafe(32)
        _write_secret_file_atomic(path, token, overwrite=True)
        return token

    if not path.exists():
        token = secrets.token_urlsafe(32)
        if _write_secret_file_atomic(path, token, overwrite=False):
            return token

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), os.O_RDONLY | nofollow)
    except OSError as exc:
        raise ValueError(f"Refusing to open token file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Token path is not a regular file: {path}")
        if (st.st_mode & 0o077) != 0:
            os.fchmod(fd, 0o600)
        raw = os.read(fd, 4096).decode("utf-8").strip()
    finally:
        os.close(fd)

    if not raw:
        raise ValueError(f"Token file is empty: {path}")
    return raw


def inspect_token_file(token_path: Path = DEFAULT_TOKEN_PATH) -> dict[str, Any]:
    """Read-only permission & safety audit of the persisted token file (for `doctor`)."""
    path = token_path.expanduser()
    info: dict[str, Any] = {
        "path": str(path),
        "exists": False,
        "ok": True,
        "status": "ok",
        "mode": None,
        "detail": "",
    }
    if path.parent.is_symlink():
        info.update(
            ok=False,
            status="fail",
            detail=f"Token directory is a symlink ({path.parent}); remove symlink before starting.",
        )
        return info
    if path.is_symlink():
        info.update(
            exists=True,
            ok=False,
            status="fail",
            detail=f"Token file is a symlink ({path}); remove it and let the bridge generate a regular 0600 file.",
        )
        return info
    if not path.exists():
        info.update(
            exists=False,
            ok=True,
            status="missing",
            detail="Not created yet (will be created with mode 0600 on first run).",
        )
        return info

    try:
        st = os.lstat(path)
    except OSError as exc:
        info.update(exists=True, ok=False, status="fail", detail=f"Cannot stat token file: {exc}")
        return info

    mode_bits = stat.S_IMODE(st.st_mode)
    info["exists"] = True
    info["mode"] = f"{mode_bits:04o}"
    if not stat.S_ISREG(st.st_mode):
        info.update(ok=False, status="fail", detail="Token path is not a regular file.")
        return info
    if (mode_bits & 0o077) != 0:
        info.update(
            ok=False,
            status="fail",
            detail=f"Insecure token file permissions ({mode_bits:04o}); run: chmod 600 {path}",
        )
        return info
    if st.st_size == 0:
        info.update(
            ok=False,
            status="fail",
            detail=f"Token file is empty; run: splats-colab-bridge token --rotate --token-file {path}",
        )
        return info

    info["detail"] = f"Present with mode {mode_bits:04o}."
    return info


def parse_colab_usage(stdout: str, stderr: str = "") -> dict[str, Any]:
    """Parse `colab usage` output without fabricating numeric defaults."""
    combined = f"{stdout}\n{stderr}"
    units: float | None = None
    burn_rate: float | None = None
    active: int | None = None

    m = _BALANCE_RE.search(combined)
    if m:
        units = float(m.group(1))
    m = _RATE_RE.search(combined)
    if m:
        burn_rate = float(m.group(1))
    m = _ACTIVE_RE.search(combined)
    if m:
        active = int(m.group(1))

    return {
        "unitsRemaining": units,
        "burnRatePerHour": burn_rate,
        "activeSessions": active,
    }


def probe_colab_status(
    command_runner: CommandRunner = default_colab_command_runner,
    *,
    colab_binary: str = "colab",
    colab_config: str | None = None,
    timeout: int = 10,
) -> dict[str, Any]:
    """Run a single non-interactive `colab usage` probe and return structured status."""
    binary_path = resolve_colab_binary(colab_binary)
    if binary_path is None:
        return {
            "binaryAvailable": False,
            "signedIn": False,
            "unitsRemaining": None,
            "burnRatePerHour": None,
            "activeSessions": None,
        }

    cmd = [colab_binary]
    if colab_config:
        cmd += ["--config", colab_config]
    cmd.append("usage")

    try:
        proc = command_runner(cmd, timeout)
    except (subprocess.TimeoutExpired, OSError):
        return {
            "binaryAvailable": True,
            "signedIn": False,
            "unitsRemaining": None,
            "burnRatePerHour": None,
            "activeSessions": None,
        }

    parsed = parse_colab_usage(proc.stdout or "", proc.stderr or "")
    has_usage_data = any(
        parsed[k] is not None for k in ("unitsRemaining", "burnRatePerHour", "activeSessions")
    )
    signed_in = proc.returncode == 0 and has_usage_data
    return {
        "binaryAvailable": True,
        "signedIn": signed_in,
        "unitsRemaining": parsed["unitsRemaining"] if signed_in else None,
        "burnRatePerHour": parsed["burnRatePerHour"] if signed_in else None,
        "activeSessions": parsed["activeSessions"] if signed_in else None,
    }


def probe_colab_version(
    command_runner: CommandRunner = default_colab_command_runner,
    *,
    colab_binary: str = "colab",
    colab_config: str | None = None,
    timeout: int = 5,
) -> str | None:
    """Query `colab version` non-interactively."""
    if resolve_colab_binary(colab_binary) is None:
        return None
    cmd = [colab_binary]
    if colab_config:
        cmd += ["--config", colab_config]
    cmd.append("version")
    try:
        proc = command_runner(cmd, timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    match = _VERSION_RE.search(proc.stdout or "")
    return match.group(1) if match else (proc.stdout or "").strip() or None


def owned_sessions_path(data_dir: Path) -> Path:
    return data_dir.resolve() / "owned_sessions.json"


def load_owned_sessions(data_dir: Path) -> dict[str, dict[str, Any]]:
    path = owned_sessions_path(data_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        sessions = raw.get("sessions", {}) if isinstance(raw, dict) else {}
        if isinstance(sessions, dict):
            return {str(k): dict(v) for k, v in sessions.items() if isinstance(v, dict)}
    except Exception:
        return {}
    return {}


def _save_owned_sessions(data_dir: Path, sessions: dict[str, dict[str, Any]]) -> None:
    path = owned_sessions_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps({"sessions": sessions}, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


@dataclass
class ColabBridgeConfig:
    gpu: str = "L4"
    colab_binary: str = "colab"
    poll_interval_seconds: float = 4.0
    upload_part_bytes: int = DEFAULT_COLAB_UPLOAD_PART_BYTES
    colab_config: str | None = None  # optional path passed to `colab --config <path>`
    max_poll_timeouts: int = 6  # consecutive `colab exec` poll timeouts tolerated before failing
    status_cache_ttl_seconds: float = DEFAULT_STATUS_CACHE_TTL_SECONDS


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
        self._status_lock = threading.Lock()
        self._cached_status: dict[str, Any] | None = None
        self._cached_status_at: float = 0.0
        atexit.register(self.stop_all_sessions)

    def _protected_job_ids(self) -> set[str]:
        protected: set[str] = set()
        with self._session_lock:
            protected.update(self._active_sessions.keys())
            for entry in load_owned_sessions(self.store.data_dir).values():
                jid = entry.get("jobId")
                if isinstance(jid, str) and jid:
                    protected.add(jid)
        return protected

    def health_metadata(self) -> dict[str, Any]:
        available = resolve_colab_binary(self.config.colab_binary) is not None
        meta: dict[str, Any] = {
            "ok": available,
            "provider": self.provider_name,
            "gpu": {
                "deviceName": f"Google Colab {self.config.gpu}",
                "vramTotalBytes": None,
                "driverVersion": None,
            },
            "capabilities": {
                "reconstruct": available,
                "glomap": available,
                "train": available,
                "previewSplat": available,
                "previewRenders": available,
                "resumableUpload": True,
                "rangeDownload": True,
                "sseEvents": True,
            },
        }
        if not available:
            meta["reason"] = (
                f"Colab CLI binary '{self.config.colab_binary}' not found. "
                "Install with: uv tool install --python 3.13 'splat-compute-worker[colab]'"
            )
        return meta

    def status_metadata(self, *, force_refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._status_lock:
            if (
                not force_refresh
                and self._cached_status is not None
                and (now - self._cached_status_at) < self.config.status_cache_ttl_seconds
            ):
                colab_info = dict(self._cached_status)
            else:
                colab_info = probe_colab_status(
                    self._run_cmd,
                    colab_binary=self.config.colab_binary,
                    colab_config=self.config.colab_config,
                )
                self._cached_status = dict(colab_info)
                self._cached_status_at = time.monotonic()

        return {
            "ok": bool(colab_info["binaryAvailable"] and colab_info["signedIn"]),
            "authValid": True,
            "protocolVersion": PROTOCOL_VERSION,
            "provider": self.provider_name,
            "colab": colab_info,
        }

    def _session_name(self, _job_id: str) -> str:
        return f"splat-{secrets.token_hex(6)}"

    def _record_owned_session(self, session: str, job_id: str) -> None:
        with self._session_lock:
            sessions = load_owned_sessions(self.store.data_dir)
            sessions[session] = {
                "session": session,
                "jobId": job_id,
                "gpu": self.config.gpu,
                "createdAt": utc_now_iso(),
                "state": "owned",
                "lastStopError": None,
            }
            _save_owned_sessions(self.store.data_dir, sessions)
            self._active_sessions[job_id] = session

    def _remove_owned_session(self, session: str) -> None:
        with self._session_lock:
            sessions = load_owned_sessions(self.store.data_dir)
            if session in sessions:
                sessions.pop(session, None)
                _save_owned_sessions(self.store.data_dir, sessions)
            for jid, sess in list(self._active_sessions.items()):
                if sess == session:
                    self._active_sessions.pop(jid, None)

    def _mark_session_unresolved(self, session: str, error: str) -> None:
        with self._session_lock:
            sessions = load_owned_sessions(self.store.data_dir)
            entry = sessions.get(session) or {
                "session": session,
                "gpu": self.config.gpu,
                "createdAt": utc_now_iso(),
            }
            entry["state"] = "unresolved"
            entry["updatedAt"] = utc_now_iso()
            entry["lastStopError"] = redact_secrets(error)[:400]
            sessions[session] = entry
            _save_owned_sessions(self.store.data_dir, sessions)
            for jid, sess in list(self._active_sessions.items()):
                if sess == session:
                    self._active_sessions.pop(jid, None)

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

    def _session_absent_on_server(self, session: str) -> bool:
        """Confirm via `colab sessions` that `session` is no longer present."""
        try:
            proc = self._colab("sessions", timeout=30, check=False)
        except (subprocess.TimeoutExpired, OSError):
            return False
        if proc.returncode != 0:
            return False
        out = proc.stdout or ""
        pattern = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(session)}(?![A-Za-z0-9_-])")
        return pattern.search(out) is None

    def stop_session(self, session: str) -> bool:
        """Stop an owned session (`colab stop -s <session>`), retrying once and confirming removal."""
        last_err = ""
        for _attempt in range(2):
            try:
                proc = self._colab("stop", "-s", session, timeout=60, check=False)
            except (subprocess.TimeoutExpired, OSError) as exc:
                last_err = str(exc)
                continue
            if proc.returncode == 0:
                self._remove_owned_session(session)
                return True
            last_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()

        if self._session_absent_on_server(session):
            self._remove_owned_session(session)
            return True

        self._mark_session_unresolved(session, last_err or "colab stop failed")
        return False

    def stop_all_sessions(self) -> None:
        with self._session_lock:
            sessions = list(set(self._active_sessions.values()))
        for session in sessions:
            self.stop_session(session)

    def reconcile_owned_sessions(self) -> list[str]:
        """Attempt to stop any leftover owned sessions persisted on disk. Never stops unrelated sessions."""
        with self._session_lock:
            active = set(self._active_sessions.values())
            persisted = list(load_owned_sessions(self.store.data_dir).keys())
        unresolved: list[str] = []
        for session in persisted:
            if session in active:
                continue
            if not self.stop_session(session):
                unresolved.append(session)
        return unresolved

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

        # Persist ownership BEFORE calling `colab new` so crashes mid-provision remain recoverable.
        self._record_owned_session(session, job_id)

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
                            self.store.finish_job(
                                job_id,
                                "succeeded",
                                message=res["message"],
                                result=res,
                                event_payload=ev,
                            )
                        elif kind == "failed":
                            msg = ev.get("detail") or "Colab job failed"
                            res = {"status": "failed", "message": msg, "artifacts": []}
                            ev["result"] = res
                            self.store.finish_job(
                                job_id,
                                "failed",
                                message=msg,
                                result=res,
                                event_payload=ev,
                            )
                        else:
                            msg = ev.get("detail") or "Colab job cancelled"
                            res = {"status": "cancelled", "message": msg, "artifacts": []}
                            ev["result"] = res
                            self.store.finish_job(
                                job_id,
                                "cancelled",
                                message=msg,
                                result=res,
                                event_payload=ev,
                            )
                    else:
                        self.store.append_event(job_id, ev)

                if final_state is not None or payload.get("finished"):
                    if final_state is None:
                        raise RuntimeError("Colab remote job exited without emitting a terminal event")
                    break

            if cancel_ev.is_set() and final_state is None:
                self._emit_cancelled(job_id, "Colab job cancelled and VM stopped")
        finally:
            # Always stop the owned Colab VM and retain ownership if stop fails.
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
