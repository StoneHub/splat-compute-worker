# splat-compute-worker

Portable Linux/CUDA remote GPU worker and local Google Colab bridge implementing **Splats Compute HTTP v1** for [Splats Lab](https://github.com/benwilliams0540/Splats).

## Architecture

One tiny HTTPS/HTTP contract (`Splats Compute HTTP v1`) fronts every remote GPU provider:

```
Splats Lab (SplatHTTPComputeClient)
   ├──▶ https://<your-gpu-host>/v1/*      (RunPod, Modal, Vast, home Linux GPU, Splats Cloud)
   └──▶ http://127.0.0.1:8765/v1/*        (splats-colab-bridge ──▶ Google Colab CLI, no tunnels)
```

### Key features
- **Bring-your-own & hosted ready:** identical wire contract for self-hosted Linux GPUs, Google Colab via the official CLI, and Splats' future managed cloud tier.
- **Resumable chunked uploads & capture caching:** verified with SHA-256 per file. Running remote COLMAP/GLOMAP and then remote training reuses the cached images on the worker—zero re-upload after local Scene Prep.
- **Monotonic sequenced SSE events (`?after={seq}`):** reconnect after Wi-Fi drops, sleep, or app restarts without losing job state.
- **Resumable `Range` artifact downloads:** stream lightweight live preview splats (~2–6 MB compact SH0 PLYs), 2D rendered camera views, sparse COLMAP snapshots, and full final PLYs.
- **Google Colab terms-compliant bridge:** never opens reverse tunnels or proxies; drives Google's official `colab` CLI (`new`, `upload`, `exec`, `download`, `stop`), checkpoints on preemption, and guarantees `colab stop` on finish, cancel, idle timeout, or process exit so compute units are never leaked.

## Quick start

### Run a local Colab bridge for Splats Lab

```bash
uv tool install -e .
splats-colab-bridge --gpu L4 --port 8765
```

Copy the printed URL (`http://127.0.0.1:8765`) and bearer token into **Splats Lab → Remote GPU Settings**.

### Run on a Linux NVIDIA GPU (RunPod, Modal, home server)

```bash
pip install -e ".[cuda]"
splat-compute-worker --host 0.0.0.0 --port 8765 --token "$SPLAT_WORKER_TOKEN" --data-dir /workspace/splats-worker
```

### Run the local mock worker (for Splats Lab UI testing without a GPU)

```bash
splat-compute-worker --runner mock --port 8765 --token dev-token
```

### Run tests

```bash
pytest
```

See [docs/http-v1-spec.md](docs/http-v1-spec.md) for the complete protocol specification.
