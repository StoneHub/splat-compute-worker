# Security Policy

## Reporting a Vulnerability

Do not open public GitHub issues for security vulnerabilities. Report them privately via GitHub Security Advisories on this repository with reproduction details and affected versions.

## Trust Boundaries & Hardening

- **`splats-colab-bridge` is strictly local and authenticated:** It binds only to loopback (`127.0.0.1`, `localhost`, `::1`), requires a 32-byte bearer token stored at `0600` under `~/.config/splats-colab-bridge/token` (refusing symlinks), and never opens reverse tunnels or exposes your Google Colab account to third parties.
- **Remote Linux/CUDA workers (`splat-compute-worker`):** Always supply a strong random `--token` (`SPLAT_WORKER_TOKEN`) and front non-loopback deployments with TLS/HTTPS (or a private VPN/SSH tunnel). `--no-auth` is restricted to `--runner mock` on loopback.
- **Secret handling:** Bearer tokens and Colab proxy/OAuth tokens are scrubbed from CLI error messages and are never written to rotating request logs (`<data_dir>/logs/bridge.jsonl`) or LaunchAgent plists.
- **Upload & archive safety:** All relative paths are checked against traversal, uploaded chunks are bounded (8 MiB PUT chunks, 1 MiB JSON payloads) and SHA-256 verified, and tar extraction rejects symlinks and path escapes.
