# splat-compute-worker

Portable Linux/CUDA remote GPU worker and local Google Colab bridge implementing **Splats Compute HTTP v1** for [Splats Lab](https://github.com/benwilliams0540/Splats).

## Architecture

One HTTP v1 contract (`Splats Compute HTTP v1`) fronts every remote GPU provider:

```
Splats Lab (SplatHTTPComputeClient)
   ├──▶ https://<your-gpu-host>/v1/*      (RunPod, Modal, Vast, home Linux GPU)
   └──▶ http://127.0.0.1:8765/v1/*        (splats-colab-bridge ──▶ Google Colab CLI)
```

### Key features
- **Bring-your-own GPU & Colab CLI ready:** shared wire contract for self-hosted Linux NVIDIA GPUs (`pycolmap-cuda12` + `gsplat`) and Google Colab via Google's official `colab` CLI.
- **Resumable chunked uploads & capture caching:** SHA-256 verified per file; running remote COLMAP/GLOMAP and then remote training reuses cached capture frames without re-uploading.
- **Monotonic sequenced SSE events (`?after={seq}`):** reconnect cleanly after transient network drops without losing job state.
- **Resumable `Range` artifact downloads:** stream compact SH0 preview splats (~2–6 MB), 2D rendered camera views, sparse COLMAP snapshots, and final PLYs.
- **Loopback-only authenticated Colab bridge:** binds exclusively to loopback (`127.0.0.1`, `localhost`, `::1`), requires a persistent `0600` bearer token, tracks owned Colab session names on disk (`owned_sessions.json`), and calls `colab stop -s <session>` on job finish, failure, cancel, and clean exit.

## Quick start (Google Colab Bridge)

Requires Python 3.12+ for the `[colab]` extra (`google-colab-cli==0.8.1`). Base `splat-compute-worker` requires Python 3.11+.

### 1. Install

```bash
uv tool install --python 3.13 --with-executables-from google-colab-cli \
  "splat-compute-worker[colab] @ git+https://github.com/SplatsFactory/splat-compute-worker.git"
```

### 2. Verify setup and sign in (allocates no GPU)

```bash
splats-colab-bridge doctor
```

If not signed in yet, run `colab sessions` once in your terminal to complete Google OAuth, then re-run `splats-colab-bridge doctor`.

### 3. Start the bridge

```bash
splats-colab-bridge
```

Print the saved bearer token to paste into **Splats Lab → Remote GPU Settings** (`http://127.0.0.1:8765`):

```bash
splats-colab-bridge token
```

### Bridge subcommands

- `splats-colab-bridge doctor [--json]` — checks Python, `colab` binary & version, Colab auth & compute-unit balance, leftover owned sessions, token file permissions, cache size, and local endpoint health (never allocates a GPU).
- `splats-colab-bridge token [--rotate]` — prints (or rotates and prints) the persisted `0600` bearer token at `~/.config/splats-colab-bridge/token`.
- `splats-colab-bridge gc [--max-gb 4.0] [--max-age-days 7] [--dry-run]` — purges old or over-budget terminal job staging/artifacts and capture-cache LRU while strictly protecting active jobs, uploads, and unresolved Colab sessions.
- `splats-colab-bridge print-launchd` — prints a macOS LaunchAgent XML plist with absolute paths and no embedded credentials (does not auto-install).

### Google Colab billing & terms notes

- **Personal account only:** `splats-colab-bridge` drives Google's official `colab` CLI (`new`, `upload`, `exec`, `download`, `stop`, `sessions`, `usage`) using your own Google account and compute units. Google Colab Terms of Service prohibit exposing Colab access to third parties or opening reverse tunnels; the bridge enforces loopback-only binding and mandatory bearer authentication.
- **Compute unit billing & unexpected interruptions:** Running jobs consume your Google Colab compute units (for example, L4 ~2.73 units/hr; prefer L4 over T4 for `gsplat` and GLOMAP). The bridge calls `colab stop -s <session>` on completion, error, cancellation, and clean shutdown, and persists owned session names to `owned_sessions.json` so `doctor` and next startup warn and retry cleanup. However, **neither this tool nor any local daemon can run `colab stop` while your Mac is asleep, powered off, `SIGKILL`ed, or offline**—always check `colab sessions` after a sudden crash or sleep to avoid idle unit burn. Preemption mid-job does not checkpoint/resume automatically.

## Self-hosted Linux NVIDIA GPU (RunPod, Modal, home server)

```bash
pip install -e ".[cuda]"
splat-compute-worker --host 0.0.0.0 --port 8765 --token "$SPLAT_WORKER_TOKEN" --data-dir /workspace/splats-worker
```

Always front non-loopback workers with HTTPS/TLS (or a private VPN/SSH tunnel) and a strong random token.

## Local mock worker (UI & protocol testing without a GPU)

```bash
splat-compute-worker --runner mock --port 8765 --token dev-token
```

(`--no-auth` is permitted only with `--runner mock` on loopback.)

## Run tests

```bash
uv run --extra dev pytest -q
```

See [docs/http-v1-spec.md](docs/http-v1-spec.md) for the full protocol specification and [SECURITY.md](SECURITY.md) for security boundaries.
