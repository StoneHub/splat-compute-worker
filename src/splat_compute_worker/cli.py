"""CLI entry points for `splat-compute-worker` and `splats-colab-bridge`."""

from __future__ import annotations

import argparse
import os
import secrets
import signal
import sys
from pathlib import Path

from .colab_bridge import ColabBridgeConfig, ColabBridgeRunner
from .runners import JobRunner, LocalCUDARunner, MockRunner
from .server import SplatComputeHTTPServer
from .store import JobStore


def _serve(
    host: str,
    port: int,
    data_dir: Path,
    token: str,
    runner: JobRunner,
    banner_title: str,
) -> int:
    server = SplatComputeHTTPServer(
        (host, port),
        store=runner.store,
        runner=runner,
        bearer_token=token,
    )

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
    if token:
        print(f"[{banner_title}] Bearer token: {token}", flush=True)
    else:
        print(f"[{banner_title}] Auth: DISABLED (--no-auth)", flush=True)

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
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache" / "splat-compute-worker",
    )
    parser.add_argument("--token", default=os.environ.get("SPLAT_WORKER_TOKEN"))
    parser.add_argument("--no-auth", action="store_true")
    parser.add_argument("--runner", choices=("cuda", "mock"), default="cuda")
    args = parser.parse_args(argv)

    token = "" if args.no_auth else (args.token or secrets.token_urlsafe(24))
    store = JobStore(args.data_dir)
    runner: JobRunner = MockRunner(store) if args.runner == "mock" else LocalCUDARunner(store)
    return _serve(args.host, args.port, args.data_dir, token, runner, "splat-compute-worker")


def main_colab_bridge(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="splats-colab-bridge",
        description="Local Google Colab HTTP v1 bridge for Splats Lab (no tunnels, auto-stops VMs).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--gpu", choices=("T4", "L4", "G4", "A100", "H100"), default="L4")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache" / "splats-colab-bridge",
    )
    parser.add_argument("--token", default=os.environ.get("SPLAT_COLAB_BRIDGE_TOKEN"))
    parser.add_argument("--no-auth", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=4.0)
    parser.add_argument(
        "--colab-config",
        metavar="PATH",
        default=None,
        help="Path passed to the Colab CLI as `--config <path>` before every subcommand",
    )
    args = parser.parse_args(argv)

    token = "" if args.no_auth else (args.token or secrets.token_urlsafe(24))
    store = JobStore(args.data_dir)
    runner = ColabBridgeRunner(
        store,
        config=ColabBridgeConfig(
            gpu=args.gpu,
            poll_interval_seconds=args.poll_interval,
            colab_config=args.colab_config,
        ),
    )
    return _serve(args.host, args.port, args.data_dir, token, runner, "splats-colab-bridge")


if __name__ == "__main__":
    sys.exit(main_worker())
