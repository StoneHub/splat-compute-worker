"""CLI entry points for `splat-compute-worker` and `splats-colab-bridge`."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import plistlib
import secrets
import shutil
import signal
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

from .colab_bridge import (
    DEFAULT_TOKEN_PATH,
    ColabBridgeConfig,
    ColabBridgeRunner,
    CommandRunner,
    default_colab_command_runner,
    inspect_token_file,
    load_or_create_token,
    load_owned_sessions,
    probe_colab_status,
    probe_colab_version,
    resolve_colab_binary,
)
from .protocol import is_loopback_host
from .runners import JobRunner, LocalCUDARunner, MockRunner
from .server import SplatComputeHTTPServer
from .store import DEFAULT_GC_MAX_AGE_DAYS, JobStore, disk_usage_at

DEFAULT_COLAB_DATA_DIR = Path.home() / ".cache" / "splats-colab-bridge"
_GPU_CHOICES = ("T4", "L4", "G4", "A100", "H100")


def _acquire_data_dir_lock(data_dir: Path) -> Any:
    """Acquire an exclusive non-blocking lock on `<data_dir>/.bridge.lock` before recovery."""
    data_dir.mkdir(parents=True, exist_ok=True)
    handle = (data_dir / ".bridge.lock").open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"Another bridge/worker instance already owns data dir {data_dir.resolve()}.") from exc
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle


@contextlib.contextmanager
def _locked_data_dir(data_dir: Path) -> Iterator[None]:
    handle = _acquire_data_dir_lock(data_dir)
    try:
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _serve(
    host: str,
    port: int,
    data_dir: Path,
    token: str,
    runner: JobRunner,
    banner_title: str,
    *,
    token_file: Path | None = None,
    show_token: bool = False,
) -> int:
    server = SplatComputeHTTPServer((host, port), store=runner.store, runner=runner, bearer_token=token)

    def _handle_signal(signum: int, _frame: object) -> None:
        print(f"\n[{banner_title}] Shutting down cleanly (signal {signum})...", flush=True)
        runner.shutdown()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    actual_port = server.server_address[1]
    display_host = "127.0.0.1" if host in ("0.0.0.0", "127.0.0.1") else host
    print(f"[{banner_title}] Listening on http://{display_host}:{actual_port}", flush=True)
    print(f"[{banner_title}] Provider: {runner.provider_name}", flush=True)
    print(f"[{banner_title}] Data dir: {data_dir.resolve()}", flush=True)
    if not token:
        print(f"[{banner_title}] Auth: DISABLED (--no-auth, mock loopback only)", flush=True)
    elif token_file is not None:
        print(
            f"[{banner_title}] Token file: {token_file.expanduser()} (run `splats-colab-bridge token` to display)",
            flush=True,
        )
    elif show_token:
        print(f"[{banner_title}] Bearer token: {token}", flush=True)
    else:
        print(f"[{banner_title}] Auth: bearer token configured", flush=True)

    try:
        server.serve_forever()
    finally:
        runner.shutdown()
        server.server_close()
    return 0


def main_worker(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="splat-compute-worker",
        description="Run a Splats Compute HTTP v1 GPU worker (Linux CUDA or mock).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".cache" / "splat-compute-worker")
    parser.add_argument("--token", default=os.environ.get("SPLAT_WORKER_TOKEN"))
    parser.add_argument("--no-auth", action="store_true", help="Allowed ONLY with `--runner mock` on loopback.")
    parser.add_argument("--runner", choices=("cuda", "mock"), default="cuda")
    parser.add_argument(
        "--enable-refine-model",
        action="append",
        default=None,
        help="Opt-in refine enhancer model ID to advertise (repeatable, e.g. difix_ref, genfusion).",
    )
    args = parser.parse_args(argv)

    if args.no_auth and (args.runner != "mock" or not is_loopback_host(args.host)):
        parser.error("--no-auth is allowed only with `--runner mock` on loopback (127.0.0.1/localhost/::1).")
    if not args.no_auth and not args.token and not is_loopback_host(args.host):
        parser.error("Non-loopback workers require an explicit --token or SPLAT_WORKER_TOKEN.")

    ephemeral_token = not args.no_auth and not args.token
    token = "" if args.no_auth else (args.token or secrets.token_urlsafe(32))
    try:
        with _locked_data_dir(args.data_dir):
            store = JobStore(args.data_dir)
            if args.runner == "mock":
                runner: JobRunner = (
                    MockRunner(store, enabled_refine_models=args.enable_refine_model)
                    if args.enable_refine_model is not None
                    else MockRunner(store)
                )
            else:
                runner = LocalCUDARunner(store, enabled_refine_models=args.enable_refine_model)
            return _serve(args.host, args.port, args.data_dir, token, runner, "splat-compute-worker", show_token=ephemeral_token)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _probe_local_endpoint(host: str, port: int, timeout: float = 1.5) -> dict[str, Any]:
    url_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    url = f"http://{url_host}:{port}/v1/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            ok = resp.status == 200 and bool(body.get("ok"))
            return {"url": url, "status": "running" if ok else "unhealthy", "ok": ok, "provider": body.get("provider"), "reason": body.get("reason")}
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return {"url": url, "status": "not_running", "ok": True, "detail": "Bridge is not currently running (start with `splats-colab-bridge`)."}


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def run_doctor(
    *,
    data_dir: Path,
    token_file: Path,
    colab_binary: str = "colab",
    colab_config: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    check_endpoint: bool = True,
    command_runner: CommandRunner | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run non-destructive readiness checks without allocating a GPU."""
    cmd_runner = command_runner or default_colab_command_runner
    next_steps: list[str] = []

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_ok = sys.version_info >= (3, 11)
    py_status = "ok" if sys.version_info >= (3, 12) else ("warn" if py_ok else "fail")
    py_detail = f"Python {py_ver}" if sys.version_info >= (3, 12) else f"Python {py_ver} (Python 3.12+ recommended for google-colab-cli)"
    install_cmd = (
        "uv tool install --python 3.13 --with-executables-from google-colab-cli "
        "'splat-compute-worker[colab] @ git+https://github.com/SplatsFactory/splat-compute-worker.git'"
    )
    if not py_ok:
        next_steps.append(f"Install Python 3.12 or 3.13 (e.g. `{install_cmd}`).")

    resolved_bin = resolve_colab_binary(colab_binary)
    colab_ver = probe_colab_version(cmd_runner, colab_binary=colab_binary, colab_config=colab_config) if resolved_bin else None
    bin_ok = resolved_bin is not None
    if not bin_ok:
        next_steps.append(f"Install Colab CLI: {install_cmd}")

    colab_status = probe_colab_status(cmd_runner, colab_binary=colab_binary, colab_config=colab_config)
    units = colab_status["unitsRemaining"]
    auth_ok = bool(colab_status["binaryAvailable"] and colab_status["signedIn"])
    if not bin_ok:
        auth_state, auth_detail = "fail", "Colab binary not found."
    elif not colab_status["signedIn"]:
        auth_state, auth_detail = "fail", "Not signed in to Google Colab."
        next_steps.append("Sign in to Google Colab in a terminal: colab sessions")
    elif units is not None and units <= 0:
        auth_state, auth_detail = "warn", f"Signed in, but balance is {units:.2f} compute units."
        next_steps.append("Add Colab compute units at https://colab.research.google.com/signup")
    else:
        auth_state = "ok"
        auth_detail = f"Signed in ({f'{units:.2f} units' if units is not None else 'balance unknown'})."

    owned_names = sorted(load_owned_sessions(data_dir).keys())
    next_steps.extend(f"Verify/stop leftover Colab session: colab stop -s {sess}" for sess in owned_names)

    token_info = inspect_token_file(token_file)
    if not token_info["ok"]:
        next_steps.append(token_info["detail"])

    resolved_data = data_dir.expanduser().resolve()
    cache_info = {"ok": True, "status": "ok", "dataDir": str(resolved_data), **disk_usage_at(resolved_data)}
    endpoint_info = _probe_local_endpoint(host, port) if check_endpoint else {"status": "skipped", "ok": True}
    if not endpoint_info["ok"]:
        next_steps.append(f"Running endpoint at {endpoint_info.get('url')} reported unhealthy.")

    checks: dict[str, Any] = {
        "python": {"ok": py_ok, "status": py_status, "version": py_ver, "detail": py_detail},
        "colabBinary": {"ok": bin_ok, "status": "ok" if bin_ok else "fail", "path": resolved_bin, "version": colab_ver},
        "colabAuth": {"ok": auth_ok, "status": auth_state, "detail": auth_detail, **colab_status},
        "ownedSessions": {"ok": True, "status": "warn" if owned_names else "ok", "count": len(owned_names), "sessions": owned_names},
        "tokenFile": token_info,
        "cache": cache_info,
        "endpoint": endpoint_info,
    }
    ready = all(c["ok"] for c in checks.values())
    return (0 if ready else 1), {"ready": ready, "checks": checks, "nextSteps": next_steps}


def build_launchd_plist(
    *,
    executable: Path,
    gpu: str = "L4",
    port: int = 8765,
    data_dir: Path = DEFAULT_COLAB_DATA_DIR,
    token_file: Path = DEFAULT_TOKEN_PATH,
    colab_config: str | None = None,
    label: str = "com.splats.colab-bridge",
) -> bytes:
    """Build a macOS LaunchAgent plist with absolute paths and zero embedded credentials."""
    abs_data = data_dir.expanduser().resolve()
    program_args = [
        str(executable.expanduser().resolve()),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--gpu", gpu,
        "--data-dir", str(abs_data),
        "--token-file", str(token_file.expanduser().resolve()),
    ]
    if colab_config:
        program_args += ["--colab-config", str(Path(colab_config).expanduser().resolve())]

    payload: dict[str, Any] = {
        "Label": label,
        "ProgramArguments": program_args,
        "RunAtLoad": True,
        "KeepAlive": True,
        "ProcessType": "Background",
        "StandardOutPath": str(abs_data / "logs" / "launchd.stdout.log"),
        "StandardErrorPath": str(abs_data / "logs" / "launchd.stderr.log"),
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True)


def _resolve_bridge_executable(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    if found := shutil.which("splats-colab-bridge"):
        return Path(found).resolve()
    beside_py = Path(sys.executable).parent / "splats-colab-bridge"
    return beside_py.resolve() if beside_py.exists() else Path(sys.argv[0]).resolve()


def _add_bridge_path_args(
    parser: argparse.ArgumentParser, *, include_colab: bool = False, include_net: bool = False, include_gpu: bool = False
) -> None:
    if include_net:
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8765)
    if include_gpu:
        parser.add_argument("--gpu", choices=_GPU_CHOICES, default="L4")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_COLAB_DATA_DIR)
    parser.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_PATH)
    if include_colab:
        parser.add_argument("--colab-config", metavar="PATH", default=None)


def _cmd_doctor(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="splats-colab-bridge doctor", description="Verify readiness without allocating a GPU.")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--colab-binary", default="colab")
    parser.add_argument("--no-endpoint-check", action="store_true")
    _add_bridge_path_args(parser, include_colab=True, include_net=True)
    args = parser.parse_args(argv)

    rc, report = run_doctor(
        data_dir=args.data_dir, token_file=args.token_file, colab_binary=args.colab_binary,
        colab_config=args.colab_config, host=args.host, port=args.port, check_endpoint=not args.no_endpoint_check,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
        return rc

    c = report["checks"]
    bin_desc = f"{c['colabBinary']['path']} (v{c['colabBinary']['version']})" if c["colabBinary"]["path"] else "not found"
    rows = [
        ("python", c["python"]["status"], c["python"]["detail"]),
        ("colab binary", c["colabBinary"]["status"], bin_desc),
        ("colab auth", c["colabAuth"]["status"], c["colabAuth"]["detail"]),
        ("owned sessions", c["ownedSessions"]["status"], ", ".join(c["ownedSessions"]["sessions"]) or "none"),
        ("token file", c["tokenFile"]["status"], f"{c['tokenFile']['path']} — {c['tokenFile']['detail']}"),
        ("cache", c["cache"]["status"], f"{_format_bytes(c['cache']['totalBytes'])} (jobs {_format_bytes(c['cache']['jobsBytes'])}, capture-cache {_format_bytes(c['cache']['cacheBytes'])})"),
        ("endpoint", c["endpoint"]["status"], c["endpoint"].get("url", "")),
    ]
    print(f"splats-colab-bridge doctor: {'READY' if report['ready'] else 'NOT READY'}")
    for label, status, desc in rows:
        print(f"  {label + ':':16s}[{status}] {desc}")
    if report["nextSteps"]:
        print("\nNext steps:\n" + "\n".join(f"  - {step}" for step in report["nextSteps"]))
    return rc


def _cmd_gc(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="splats-colab-bridge gc", description="Purge old/over-budget terminal jobs and capture-cache.")
    parser.add_argument("--max-gb", type=float, default=4.0)
    parser.add_argument("--max-age-days", type=float, default=DEFAULT_GC_MAX_AGE_DAYS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_COLAB_DATA_DIR)
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser()
    protected = {str(e["jobId"]) for e in load_owned_sessions(data_dir).values() if e.get("jobId")}
    report = JobStore(data_dir, recover_interrupted=False).garbage_collect(
        max_bytes=int(max(0.0, args.max_gb) * 1024**3),
        max_age_days=args.max_age_days,
        dry_run=args.dry_run,
        protected_job_ids=protected,
    )
    if args.as_json:
        print(json.dumps(report, indent=2))
        return 0
    mode = " (dry-run)" if args.dry_run else ""
    print(f"gc{mode}: freed {_format_bytes(report['freedBytes'])} ({_format_bytes(report['totalBytesBefore'])} -> {_format_bytes(report['totalBytesAfter'])})")
    print(
        f"  removed jobs: {len(report['removedJobs'])}, cleaned staging: {len(report['cleanedStagingJobs'])}, "
        f"removed cache files: {len(report['removedCacheFiles'])}, protected jobs: {len(report['protectedJobs'])}"
    )
    return 0


def _cmd_print_launchd(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="splats-colab-bridge print-launchd", description="Print a macOS LaunchAgent plist (no embedded credentials).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--label", default="com.splats.colab-bridge")
    parser.add_argument("--executable", type=Path, default=None)
    _add_bridge_path_args(parser, include_colab=True, include_gpu=True)
    args = parser.parse_args(argv)
    sys.stdout.write(
        build_launchd_plist(
            executable=_resolve_bridge_executable(args.executable),
            gpu=args.gpu, port=args.port, data_dir=args.data_dir,
            token_file=args.token_file, colab_config=args.colab_config, label=args.label,
        ).decode("utf-8")
    )
    return 0


def _cmd_token(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="splats-colab-bridge token", description="Print or rotate the persisted loopback bearer token.")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_PATH)
    args = parser.parse_args(argv)
    try:
        print(load_or_create_token(args.token_file, rotate=args.rotate))
        return 0
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


_BRIDGE_SUBCOMMANDS = {
    "doctor": _cmd_doctor,
    "gc": _cmd_gc,
    "print-launchd": _cmd_print_launchd,
    "token": _cmd_token,
}


def main_colab_bridge(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:]) if argv is None else list(argv)
    if args_list and args_list[0] in _BRIDGE_SUBCOMMANDS:
        return _BRIDGE_SUBCOMMANDS[args_list[0]](args_list[1:])

    parser = argparse.ArgumentParser(
        prog="splats-colab-bridge",
        description="Local Google Colab HTTP v1 bridge for Splats Lab (loopback-only, authenticated). Subcommands: doctor, gc, print-launchd, token.",
    )
    _add_bridge_path_args(parser, include_colab=True, include_net=True, include_gpu=True)
    parser.add_argument("--token", default=None, help="Explicit bearer token override (otherwise uses --token-file).")
    parser.add_argument("--rotate-token", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=4.0)
    parser.add_argument(
        "--enable-refine-model",
        action="append",
        default=None,
        help="Opt-in refine enhancer model ID to advertise on Colab (repeatable, e.g. difix_ref).",
    )
    args = parser.parse_args(args_list)

    if not is_loopback_host(args.host):
        parser.error(
            f"Refusing non-loopback --host {args.host!r}: Google Colab ToS prohibits exposing "
            "your Colab account to third parties. Bind to 127.0.0.1, localhost, or ::1."
        )

    token_file_used: Path | None = None
    env_token = (os.environ.get("SPLAT_COLAB_BRIDGE_TOKEN") or "").strip()
    if args.token is not None:
        token = args.token.strip()
        if not token:
            parser.error("--token cannot be empty; authentication is required on splats-colab-bridge.")
    elif env_token and not args.rotate_token:
        token = env_token
    else:
        token_file_used = args.token_file.expanduser()
        try:
            token = load_or_create_token(token_file_used, rotate=args.rotate_token)
        except ValueError as exc:
            parser.error(str(exc))

    try:
        with _locked_data_dir(args.data_dir):
            store = JobStore(args.data_dir)
            runner = ColabBridgeRunner(
                store,
                config=ColabBridgeConfig(
                    gpu=args.gpu,
                    poll_interval_seconds=args.poll_interval,
                    colab_config=args.colab_config,
                    enabled_refine_models=tuple(args.enable_refine_model) if args.enable_refine_model is not None else None,
                ),
            )
            if leftover := load_owned_sessions(args.data_dir):
                print(f"[splats-colab-bridge] Found {len(leftover)} leftover owned Colab session(s); recovering...", file=sys.stderr, flush=True)
                if unresolved := runner.reconcile_owned_sessions():
                    print(
                        "[splats-colab-bridge] WARNING: Could not confirm stop for: "
                        + ", ".join(unresolved)
                        + ". Verify with `colab sessions` / `colab stop -s <session>`.",
                        file=sys.stderr,
                        flush=True,
                    )
            try:
                store.garbage_collect(protected_job_ids=runner._protected_job_ids())
            except Exception:
                pass
            return _serve(args.host, args.port, args.data_dir, token, runner, "splats-colab-bridge", token_file=token_file_used)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main_worker())
