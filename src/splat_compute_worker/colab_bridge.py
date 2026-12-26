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

from .protocol import (
    PROTOCOL_VERSION,
    VALID_STAGES,
    redact_secrets,
    redact_secrets_in_obj,
    sha256_file,
    utc_now_iso,
)
from .refine import REFINE_MODEL_REGISTRY, descriptors_for_models, parse_env_refine_models
from .runners import JobRunner
from .store import JobRecord, JobStore

CommandRunner = Callable[[list[str], int], subprocess.CompletedProcess[str]]

DEFAULT_COLAB_UPLOAD_PART_BYTES = 24 * 1024 * 1024  # 24 MiB
DEFAULT_TOKEN_PATH = Path.home() / ".config" / "splats-colab-bridge" / "token"
DEFAULT_STATUS_CACHE_TTL_SECONDS = 30.0
COLAB_SUPPORTED_REFINE_MODELS = frozenset({"difix_ref"})

GPU_HOURLY_RATES_ESTIMATE = {
    "T4": 1.32,
    "L4": 2.73,
    "G4": 4.20,
    "A100": 8.00,
    "H100": 15.00,
}

_BALANCE_RE = re.compile(r"Current\s+balance:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage\s+rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*h(?:r|our)?", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active\s+(?:assignments|sessions):\s*([0-9]+)", re.IGNORECASE)
_VERSION_RE = re.compile(r"(?:Version:\s*)?([0-9]+\.[0-9]+(?:\.[0-9A-Za-z.-]+)?)", re.IGNORECASE)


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
    target = (
        token_path.parent / f".{token_path.name}.{secrets.token_hex(6)}.tmp"
        if overwrite
        else token_path
    )
    try:
        fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow, 0o600)
    except FileExistsError:
        if not overwrite:
            return False
        raise
    try:
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, f"{token}\n".encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        if overwrite:
            _check_no_symlink(token_path, "token file")
            os.replace(target, token_path)
    except Exception:
        if overwrite:
            target.unlink(missing_ok=True)
        raise
    return True


def load_or_create_token(token_path: Path = DEFAULT_TOKEN_PATH, *, rotate: bool = False) -> str:
    """Load or atomically create/rotate a 32-byte URL-safe bearer token at `0600`."""
    path = token_path.expanduser()
    _check_no_symlink(path.parent, "token directory")
    _check_no_symlink(path, "token file")

    if rotate or not path.exists():
        token = secrets.token_urlsafe(32)
        if _write_secret_file_atomic(path, token, overwrite=rotate):
            return token

    try:
        fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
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
    base: dict[str, Any] = {"path": str(path), "exists": False, "ok": True, "status": "ok", "mode": None, "detail": ""}
    if path.parent.is_symlink():
        return {**base, "ok": False, "status": "fail", "detail": f"Token directory is a symlink ({path.parent}); remove symlink before starting."}
    if path.is_symlink():
        return {**base, "exists": True, "ok": False, "status": "fail", "detail": f"Token file is a symlink ({path}); remove it and let the bridge generate a regular 0600 file."}
    if not path.exists():
        return {**base, "status": "missing", "detail": "Not created yet (will be created with mode 0600 on first run)."}
    try:
        st = os.lstat(path)
    except OSError as exc:
        return {**base, "exists": True, "ok": False, "status": "fail", "detail": f"Cannot stat token file: {exc}"}

    mode_bits = stat.S_IMODE(st.st_mode)
    base.update(exists=True, mode=f"{mode_bits:04o}")
    if not stat.S_ISREG(st.st_mode):
        return {**base, "ok": False, "status": "fail", "detail": "Token path is not a regular file."}
    if (mode_bits & 0o077) != 0:
        return {**base, "ok": False, "status": "fail", "detail": f"Insecure token file permissions ({mode_bits:04o}); run: chmod 600 {path}"}
    if st.st_size == 0:
        return {**base, "ok": False, "status": "fail", "detail": f"Token file is empty; run: splats-colab-bridge token --rotate --token-file {path}"}
    return {**base, "detail": f"Present with mode {mode_bits:04o}."}


def _colab_cmd(colab_binary: str, colab_config: str | None, *args: str) -> list[str]:
    cmd = [colab_binary]
    if colab_config:
        cmd += ["--config", colab_config]
    return [*cmd, *args]


def parse_colab_usage(stdout: str, stderr: str = "") -> dict[str, Any]:
    """Parse `colab usage` output without fabricating numeric defaults."""
    combined = f"{stdout}\n{stderr}"
    bal, rate, active = _BALANCE_RE.search(combined), _RATE_RE.search(combined), _ACTIVE_RE.search(combined)
    return {
        "unitsRemaining": float(bal.group(1)) if bal else None,
        "burnRatePerHour": float(rate.group(1)) if rate else None,
        "activeSessions": int(active.group(1)) if active else None,
    }


def probe_colab_status(
    command_runner: CommandRunner = default_colab_command_runner,
    *,
    colab_binary: str = "colab",
    colab_config: str | None = None,
    timeout: int = 10,
) -> dict[str, Any]:
    """Run a single non-interactive `colab usage` probe and return structured status."""
    empty = {"unitsRemaining": None, "burnRatePerHour": None, "activeSessions": None}
    if resolve_colab_binary(colab_binary) is None:
        return {"binaryAvailable": False, "signedIn": False, **empty}
    try:
        proc = command_runner(_colab_cmd(colab_binary, colab_config, "usage"), timeout)
    except (subprocess.TimeoutExpired, OSError):
        return {"binaryAvailable": True, "signedIn": False, **empty}
    parsed = parse_colab_usage(proc.stdout or "", proc.stderr or "")
    signed_in = proc.returncode == 0 and any(v is not None for v in parsed.values())
    return {"binaryAvailable": True, "signedIn": signed_in, **(parsed if signed_in else empty)}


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
    try:
        proc = command_runner(_colab_cmd(colab_binary, colab_config, "version"), timeout)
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
    max_job_duration_seconds: float = 12 * 3600.0
    status_cache_ttl_seconds: float = DEFAULT_STATUS_CACHE_TTL_SECONDS
    enabled_refine_models: tuple[str, ...] | None = None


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
        self._provisioning_sessions: set[str] = set()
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

    def enabled_refine_models(self) -> list[str]:
        if resolve_colab_binary(self.config.colab_binary) is None:
            return []
        raw = (
            self.config.enabled_refine_models
            if self.config.enabled_refine_models is not None
            else parse_env_refine_models()
        )
        return [
            m
            for m in raw
            if m in COLAB_SUPPORTED_REFINE_MODELS and m in REFINE_MODEL_REGISTRY
        ]

    def health_metadata(self) -> dict[str, Any]:
        available = resolve_colab_binary(self.config.colab_binary) is not None
        refine_models = self.enabled_refine_models() if available else []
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
                "refine": refine_models,
                "previewSplat": available,
                "previewRenders": available,
                "resumableUpload": True,
                "rangeDownload": True,
                "sseEvents": True,
            },
            "refineModels": descriptors_for_models(refine_models),
        }
        if not available:
            meta["reason"] = (
                f"Colab CLI binary '{self.config.colab_binary}' not found. "
                "Install with: uv tool install --python 3.13 --with-executables-from google-colab-cli "
                "'splat-compute-worker[colab] @ git+https://github.com/SplatsFactory/splat-compute-worker.git'"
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

    def _clear_active_session_locked(self, session: str) -> None:
        for jid in [k for k, v in self._active_sessions.items() if v == session]:
            self._active_sessions.pop(jid, None)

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
            if sessions.pop(session, None) is not None:
                _save_owned_sessions(self.store.data_dir, sessions)
            self._clear_active_session_locked(session)

    def _mark_session_unresolved(self, session: str, error: str, *, clear_active: bool = True) -> None:
        with self._session_lock:
            sessions = load_owned_sessions(self.store.data_dir)
            entry = sessions.get(session) or {"session": session, "gpu": self.config.gpu, "createdAt": utc_now_iso()}
            entry.update(state="unresolved", updatedAt=utc_now_iso(), lastStopError=redact_secrets(error)[:400])
            sessions[session] = entry
            _save_owned_sessions(self.store.data_dir, sessions)
            if clear_active:
                self._clear_active_session_locked(session)

    def _colab(self, *args: str, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess[str]:
        cmd = _colab_cmd(self.config.colab_binary, self.config.colab_config, *args)
        proc = self._run_cmd(cmd, timeout)
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"Colab command failed ({proc.returncode}): {redact_secrets(' '.join(cmd))}\n"
                f"stderr: {redact_secrets(proc.stderr.strip())}\n"
                f"stdout: {redact_secrets(proc.stdout.strip())}"
            )
        return proc

    def _session_absent_on_server(self, session: str) -> bool:
        """Confirm via `colab sessions` that `session` is absent (retaining ownership if ambiguous)."""
        try:
            proc = self._colab("sessions", timeout=30, check=False)
        except (subprocess.TimeoutExpired, OSError):
            return False
        if proc.returncode != 0:
            return False
        out = proc.stdout or ""
        if "no active sessions" in out.lower():
            return True
        # Unmapped `[?]` assignments could be our orphaned VM; retain ownership so user/doctor warns.
        if "[?]" in out:
            return False
        pattern = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(session)}(?![A-Za-z0-9_-])")
        return pattern.search(out) is None

    def stop_session(self, session: str) -> bool:
        """Stop an owned session (`colab stop -s <session>`), retrying once and confirming removal."""
        with self._session_lock:
            is_provisioning = session in self._provisioning_sessions
        if is_provisioning:
            # Never clear ownership while `colab new` is still creating the VM; retain on disk
            # so execute()'s finally block or startup recovery stops it once provisioning settles.
            self._mark_session_unresolved(
                session, "session still provisioning during stop request", clear_active=False
            )
            return False

        last_err = ""
        for _attempt in range(2):
            try:
                proc = self._colab("stop", "-s", session, timeout=60, check=False)
            except (subprocess.TimeoutExpired, OSError) as exc:
                last_err = redact_secrets(str(exc))
                continue
            if proc.returncode == 0:
                self._remove_owned_session(session)
                return True
            last_err = redact_secrets((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip())

        with self._session_lock:
            still_provisioning = session in self._provisioning_sessions
        if not still_provisioning and self._session_absent_on_server(session):
            self._remove_owned_session(session)
            return True

        self._mark_session_unresolved(
            session, last_err or "colab stop failed", clear_active=not still_provisioning
        )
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

    def shutdown(self, *, join_timeout: float = 5.0) -> None:
        super().shutdown(join_timeout=join_timeout)
        self.stop_all_sessions()

    def execute(self, rec: JobRecord, cancel_ev: threading.Event) -> None:
        stage = rec.submission.get("stage")
        if stage not in VALID_STAGES:
            raise ValueError(f"Unsupported job stage for Colab bridge: {stage!r}")
        if stage == "refine":
            model_id = str((rec.submission.get("refineConfig") or {}).get("model", "")).strip()
            if model_id not in COLAB_SUPPORTED_REFINE_MODELS:
                raise RuntimeError(
                    f"Refine model {model_id!r} is not implemented on Colab runtime "
                    f"(supported: {sorted(COLAB_SUPPORTED_REFINE_MODELS)})"
                )
        job_id = rec.job_id
        session = self._session_name(job_id)
        rate = GPU_HOURLY_RATES_ESTIMATE.get(self.config.gpu, 2.73)
        t0 = time.monotonic()

        # Persist ownership BEFORE calling `colab new` so crashes mid-provision remain recoverable.
        self._record_owned_session(session, job_id)
        pending_terminal: tuple[str, str, dict[str, Any], dict[str, Any]] | None = None
        pending_cancel_msg: str | None = None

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
            with self._session_lock:
                self._provisioning_sessions.add(session)
            try:
                self._colab("new", "-s", session, "--gpu", self.config.gpu, timeout=180)
            finally:
                with self._session_lock:
                    self._provisioning_sessions.discard(session)
            if cancel_ev.is_set():
                pending_cancel_msg = "Cancelled during Colab provisioning"
                return

            # Package local inputs into a tar and upload in verified 24 MiB chunks.
            self._upload_job_payload(rec, session, cancel_ev)
            if cancel_ev.is_set():
                pending_cancel_msg = "Cancelled during Colab upload"
                return

            # Start detached remote worker script so polling never re-runs the job.
            launch_script = self._write_remote_launcher(rec)
            self._colab_transfer_retry(
                job_id,
                session,
                "upload",
                str(launch_script),
                "/content/run_splat_job.py",
                timeout=60,
                attempts=3,
                cancel_ev=cancel_ev,
            )
            self._colab_exec_retry(
                job_id, session, self._write_start_trigger(job_id),
                remote_timeout=120, local_timeout=150, attempts=2, cancel_ev=cancel_ev,
            )

            # Poll remote events.jsonl and pull preview artifacts incrementally.
            poll_failures = 0
            seen_remote_lines = 0
            pulled_artifacts: set[str] = set()
            final_state: str | None = None

            def _record_poll_failure(err_msg: str, warn_detail: str | None = None) -> None:
                nonlocal poll_failures
                poll_failures += 1
                if poll_failures > self.config.max_poll_timeouts:
                    raise RuntimeError(redact_secrets(err_msg))
                if warn_detail:
                    self.store.append_event(
                        job_id,
                        {"kind": "warning", "phase": "running", "detail": redact_secrets(warn_detail)},
                    )

            while not cancel_ev.is_set():
                time.sleep(self.config.poll_interval_seconds)
                if cancel_ev.is_set():
                    break

                units_used = round(((time.monotonic() - t0) / 3600.0) * rate, 3)
                try:
                    poll_proc = self._colab(
                        "exec", "-s", session, "--timeout", "60",
                        "-f", str(self._write_poll_script(job_id, seen_remote_lines)),
                        timeout=90, check=False,
                    )
                except subprocess.TimeoutExpired:
                    # gsplat CUDA JIT compilation can starve the exec channel for minutes.
                    _record_poll_failure(
                        f"Colab poll timed out {poll_failures + 1} consecutive times",
                        f"Colab poll timed out ({poll_failures + 1}/{self.config.max_poll_timeouts + 1}); retrying",
                    )
                    continue
                if poll_proc.returncode != 0:
                    err = redact_secrets(poll_proc.stderr.strip())[:200]
                    _record_poll_failure(
                        f"Colab poll failed {poll_failures + 1} consecutive times: {err}",
                        f"Colab poll hiccup: {err}",
                    )
                    continue

                payload = _extract_json_marker(poll_proc.stdout, "SPLAT_POLL_JSON:")
                if not payload:
                    _record_poll_failure(f"Colab poll returned no status payload {poll_failures + 1} consecutive times")
                    continue
                poll_failures = 0

                for raw_ev in payload.get("events", []):
                    seen_remote_lines += 1
                    ev = redact_secrets_in_obj(raw_ev)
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
                        rec_after = self.store.get_job(job_id) if kind == "finished" else None
                        arts = list(rec_after.artifacts) if rec_after else []
                        msg = redact_secrets(str(ev.get("detail") or f"Colab job {final_state}"))
                        res: dict[str, Any] = {"status": final_state, "message": msg, "artifacts": arts}
                        recon_meta = ev.get("reconstruction")
                        if isinstance(recon_meta, dict) and isinstance(recon_meta.get("cameraGroups"), list):
                            res["cameraGroups"] = recon_meta["cameraGroups"]
                        ev["detail"] = msg
                        ev["result"] = res
                        pending_terminal = (final_state, msg, res, ev)
                        break
                    else:
                        self.store.append_event(job_id, ev)

                if final_state is not None or payload.get("finished"):
                    if final_state is None:
                        raise RuntimeError("Colab remote job exited without emitting a terminal event")
                    break
                if payload.get("workerAlive") is False:
                    raise RuntimeError("Colab detached worker process exited unexpectedly without completing")
                if (time.monotonic() - t0) > self.config.max_job_duration_seconds:
                    raise RuntimeError(
                        f"Colab job exceeded maximum duration ({int(self.config.max_job_duration_seconds)}s)"
                    )

            if cancel_ev.is_set() and final_state is None:
                pending_cancel_msg = "Colab job cancelled and VM stopped"
        finally:
            # Always stop the owned Colab VM; emit explicit warning & retain unresolved ownership if stop fails.
            stopped = False
            stop_exc_msg = ""
            try:
                stopped = self.stop_session(session)
            except Exception as stop_exc:
                stop_exc_msg = redact_secrets(str(stop_exc))
                self._mark_session_unresolved(session, stop_exc_msg or "colab stop failed")

            if not stopped:
                sessions = load_owned_sessions(self.store.data_dir)
                entry = sessions.get(session) or {}
                err_detail = redact_secrets(
                    str(entry.get("lastStopError") or stop_exc_msg or "colab stop failed")
                )
                warn_detail = (
                    f"Failed to confirm stop for Colab session {session!r} ({err_detail}). "
                    f"Session retained as unresolved in owned_sessions.json; "
                    f"verify/stop manually with: colab stop -s {session}"
                )
                self._log_job_event(
                    "colab_stop_failed",
                    job_id,
                    session=session,
                    unresolved=True,
                    error=err_detail,
                )
                self.store.append_event(
                    job_id,
                    {
                        "kind": "warning",
                        "phase": "exporting",
                        "subphase": "colab:stop_failed",
                        "detail": warn_detail,
                    },
                )

            if pending_terminal is not None:
                t_state, t_msg, t_res, t_ev = pending_terminal
                self.store.finish_job(
                    job_id, t_state, message=t_msg, result=t_res, event_payload=t_ev
                )
            elif pending_cancel_msg is not None:
                self._emit_cancelled(job_id, pending_cancel_msg)

    def _colab_exec_retry(
        self,
        job_id: str,
        session: str,
        script_path: Path,
        *,
        remote_timeout: int = 30,
        local_timeout: int = 60,
        attempts: int = 3,
        cancel_ev: threading.Event | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run `colab exec -f` with retries for cold-VM Jupyter kernel handshake stalls."""
        last_exc: Exception | None = None
        for attempt in range(1, max(1, attempts) + 1):
            if cancel_ev is not None and cancel_ev.is_set():
                raise RuntimeError("Cancelled before Colab exec")
            try:
                return self._colab(
                    "exec", "-s", session, "--timeout", str(remote_timeout),
                    "-f", str(script_path), timeout=local_timeout,
                )
            except (subprocess.TimeoutExpired, RuntimeError) as exc:
                last_exc = exc
                if attempt >= attempts or (cancel_ev is not None and cancel_ev.is_set()):
                    raise
                self.store.append_event(
                    job_id,
                    {
                        "kind": "warning",
                        "phase": "uploading",
                        "detail": f"Waiting for Colab runtime kernel to respond (retry {attempt + 1}/{attempts})...",
                    },
                )
                time.sleep(min(3.0, self.config.poll_interval_seconds))
        assert last_exc is not None
        raise last_exc

    def _colab_transfer_retry(
        self,
        job_id: str,
        session: str,
        direction: str,
        src: str,
        dst: str,
        *,
        timeout: int = 180,
        attempts: int = 3,
        cancel_ev: threading.Event | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run `colab upload` / `colab download` with retries for transient Colab proxy resets."""
        last_exc: Exception | None = None
        for attempt in range(1, max(1, attempts) + 1):
            if cancel_ev is not None and cancel_ev.is_set():
                raise RuntimeError(f"Cancelled before Colab {direction}")
            try:
                return self._colab(direction, "-s", session, src, dst, timeout=timeout)
            except (subprocess.TimeoutExpired, RuntimeError) as exc:
                last_exc = exc
                if attempt >= attempts or (cancel_ev is not None and cancel_ev.is_set()):
                    raise
                self.store.append_event(
                    job_id,
                    {
                        "kind": "warning",
                        "phase": "uploading" if direction == "upload" else "exporting",
                        "detail": f"Colab {direction} hiccup (retry {attempt + 1}/{attempts})...",
                    },
                )
                time.sleep(min(3.0, self.config.poll_interval_seconds))
        assert last_exc is not None
        raise last_exc

    def _upload_job_payload(self, rec: JobRecord, session: str, cancel_ev: threading.Event) -> None:
        job_id = rec.job_id
        # Fresh Colab VMs 500 when uploading into a missing /content/upload; create it first.
        mkdir_script = self.store.job_dir(job_id) / "_colab_mkdir_upload.py"
        mkdir_script.write_text(
            'import os\nos.makedirs("/content/upload", exist_ok=True)\nprint("UPLOAD_DIR_OK")\n',
            encoding="utf-8",
        )
        self._colab_exec_retry(
            job_id, session, mkdir_script,
            remote_timeout=30, local_timeout=45, attempts=3, cancel_ev=cancel_ev,
        )
        with tempfile.TemporaryDirectory(prefix=f"colab-up-{job_id[:8]}-") as tmp:
            tmp_dir = Path(tmp)
            tar_path = tmp_dir / "inputs.tar"
            with tarfile.open(tar_path, "w") as tar:
                tar.add(self.store.input_dir(job_id, "capture"), arcname="capture")
                tar.add(self.store.input_dir(job_id, "reconstruction"), arcname="reconstruction")
                splat_dir = self.store.input_dir(job_id, "splat")
                if splat_dir.exists():
                    tar.add(splat_dir, arcname="splat")
                elif rec.submission.get("stage") == "refine":
                    raise FileNotFoundError(f"Missing inputs/splat directory for refine job {job_id}")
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
                self._colab_transfer_retry(
                    job_id,
                    session,
                    "upload",
                    str(part),
                    f"/content/upload/{part.name}",
                    timeout=180,
                    attempts=3,
                    cancel_ev=cancel_ev,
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
            self._colab_exec_retry(
                job_id, session, unpack,
                remote_timeout=120, local_timeout=150, attempts=2, cancel_ev=cancel_ev,
            )

    def _download_remote_artifact(
        self, job_id: str, session: str, remote_art: dict[str, Any]
    ) -> dict[str, Any]:
        art_dir = self.store.artifacts_dir(job_id)
        label = Path(remote_art["label"]).name
        local_path = art_dir / label
        self._colab_transfer_retry(
            job_id,
            session,
            "download",
            remote_art["remotePath"],
            str(local_path),
            timeout=300,
            attempts=3,
        )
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
        """Build a single self-contained Colab script bundling the shared worker package modules."""
        script_path = self.store.job_dir(rec.job_id) / "remote_worker_payload.py"
        pkg_dir = Path(__file__).parent
        bundle_files = (
            "__init__.py",
            "preview.py",
            "protocol.py",
            "refine.py",
            "colmap_utils.py",
            "cuda_refine.py",
            "cuda_train.py",
            "remote_payload.py",
        )
        sources = {name: (pkg_dir / name).read_text(encoding="utf-8") for name in bundle_files}
        launcher_src = f'''"""Self-contained Colab job launcher generated by ColabBridgeRunner."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_BUNDLE_FILES: dict[str, str] = {sources!r}


def _extract_bundle(target_root: Path | None = None) -> Path:
    root = target_root if target_root is not None else Path("/content/_splat_worker_pkg")
    pkg_dir = root / "splat_compute_worker"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(root, 0o700)
        os.chmod(pkg_dir, 0o700)
    except OSError:
        pass
    for filename, content in _BUNDLE_FILES.items():
        dst = pkg_dir / filename
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        tmp.replace(dst)
    root_str = str(root)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    for mod_name in [k for k in list(sys.modules) if k == "splat_compute_worker" or k.startswith("splat_compute_worker.")]:
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()
    return pkg_dir


if __name__ == "__main__":
    _extract_bundle()
    from splat_compute_worker.remote_payload import main

    main()
'''
        script_path.write_text(launcher_src, encoding="utf-8")
        return script_path

    def _write_start_trigger(self, job_id: str) -> Path:
        # Per-job path so concurrent jobs never overwrite each other's scripts.
        p = self.store.job_dir(job_id) / "_colab_start_trigger.py"
        p.write_text(
            """import os, subprocess
os.makedirs("/content/job_out", mode=0o700, exist_ok=True)
fd = os.open("/content/job_out/stdout.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
log_fh = os.fdopen(fd, "w", encoding="utf-8")
proc = subprocess.Popen(
    ["python3", "-u", "/content/run_splat_job.py"],
    stdout=log_fh,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
with open("/content/job_out/worker.pid", "w", encoding="utf-8") as fh:
    fh.write(str(proc.pid))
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
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                break
finished = os.path.exists("/content/job_out/DONE")
worker_alive = True
pid_path = "/content/job_out/worker.pid"
if not finished and os.path.exists(pid_path):
    try:
        pid = int(open(pid_path, "r", encoding="utf-8").read().strip())
        os.kill(pid, 0)
        stat_path = f"/proc/{{pid}}/stat"
        if os.path.exists(stat_path) and " Z " in open(stat_path, "r", encoding="utf-8").read():
            worker_alive = False
    except (ValueError, ProcessLookupError, OSError):
        worker_alive = False
print("SPLAT_POLL_JSON:" + json.dumps({{"events": events, "finished": finished, "workerAlive": worker_alive}}))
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
