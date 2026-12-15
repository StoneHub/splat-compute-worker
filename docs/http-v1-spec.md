# Splats Compute HTTP v1 Specification

Version: `1`

This contract is shared verbatim by `splat-compute-worker`, `splats-colab-bridge`, and Splats Lab's `SplatHTTPComputeClient`.

## Authentication

Every endpoint except `GET /v1/health` requires:

```
Authorization: Bearer <token>
```

The token is persisted at `0600` (`~/.config/splats-colab-bridge/token`) for `splats-colab-bridge`, or supplied via `--token` / environment variable on `splat-compute-worker`.

## Request limits

- Requests with `Transfer-Encoding` (including `chunked`) are rejected (`400 Bad Request`).
- Requests must provide at most one decimal `Content-Length` header.
- Maximum JSON body size: `1 MiB` (`1,048,576` bytes); larger payloads return `413 Payload Too Large`.
- Maximum `PUT /v1/jobs/{jobId}/files` chunk size: `8 MiB` (`8,388,608` bytes); larger chunks return `413 Payload Too Large`.

## Endpoints

### `GET /v1/health`

Unauthenticated, cheap readiness and capability probe (returns zero account data):

```json
{
  "ok": true,
  "protocolVersion": 1,
  "workerId": "worker-abc123",
  "provider": "linux-cuda",
  "gpu": {
    "deviceName": "NVIDIA L4",
    "vramTotalBytes": 24152899584,
    "driverVersion": "580.82.07"
  },
  "capabilities": {
    "reconstruct": true,
    "glomap": true,
    "train": true,
    "previewSplat": true,
    "previewRenders": true,
    "resumableUpload": true,
    "rangeDownload": true,
    "sseEvents": true
  }
}
```

When hardware details are not known ahead of provisioning (for example `colab-bridge`), `vramTotalBytes` and `driverVersion` are `null`. If the `colab` CLI binary is missing, `ok` is `false` with a `reason` string and compute capabilities set to `false`.

### `GET /v1/status`

Authenticated provider status probe (requires `Authorization: Bearer <token>`). For `colab-bridge`, runs a single non-interactive `colab usage` probe (`stdin=/dev/null`, cached for 30 seconds) and returns `null` for any unknown numeric fields:

```json
{
  "ok": true,
  "authValid": true,
  "protocolVersion": 1,
  "provider": "colab-bridge",
  "colab": {
    "binaryAvailable": true,
    "signedIn": true,
    "unitsRemaining": 990.89,
    "burnRatePerHour": 0.0,
    "activeSessions": 0
  }
}
```

### `POST /v1/jobs`

Creates a job or idempotently attaches to an existing job with the same `jobId` and identical submission payload (resubmitting an existing `jobId` with a different payload returns `409 Conflict`). Checks the worker's capture cache (`sourceCaptureId` + `relativePath` + `sha256`) and returns which files are already accepted vs. still missing.

Request:
```json
{
  "jobId": "optional-uuid",
  "stage": "reconstruct",
  "attemptId": "attempt-1",
  "sourceCaptureId": "capture-1",
  "componentId": null,
  "captureSessionId": null,
  "runsProductLoop": false,
  "reuseCachedCapture": true,
  "reconstructionConfig": {
    "solver": "glomap",
    "matcher": "exhaustive",
    "cameraModel": "SIMPLE_RADIAL",
    "singleCamera": true,
    "useGpu": true
  },
  "trainingConfig": {
    "trainer": "gsplat",
    "iterations": 10000,
    "maxSplats": 3000000,
    "maxResolution": 2160,
    "previewIntervalSteps": 1000,
    "previewMaxSplats": 100000,
    "previewRenderIntervalSteps": 500,
    "scenePrep": null
  },
  "files": [
    {
      "role": "capture",
      "relativePath": "selected_00001.jpg",
      "byteCount": 412890,
      "sha256": "..."
    }
  ]
}
```

Response (`201 Created` or `200 OK`):
```json
{
  "jobId": "...",
  "stage": "reconstruct",
  "state": "uploading",
  "lastEventSequence": 0,
  "acceptedFiles": [],
  "missingFiles": [],
  "chunkSizeBytes": 4194304,
  "heartbeatIntervalSeconds": 15
}
```

### `PUT /v1/jobs/{jobId}/files`

Uploads one raw binary chunk of a declared file. Supports resuming from any byte offset.

Headers:
- `X-Splat-Role`: `capture` | `reconstruction`
- `X-Splat-Relative-Path`: relative POSIX path (no leading `/`, no `..`)
- `X-Splat-Offset`: integer byte offset
- `X-Splat-Total-Bytes`: total file size in bytes
- `X-Splat-File-SHA256`: expected lowercase 64-hex SHA-256 of the complete file
- `X-Splat-Is-Final`: `true` | `false`

Response (`200 OK`):
```json
{
  "role": "capture",
  "relativePath": "selected_00001.jpg",
  "receivedBytes": 412890,
  "complete": true,
  "sha256Verified": true
}
```

### `POST /v1/jobs/{jobId}/start`

Verifies all declared files are complete, marks the job `queued`, and starts execution asynchronously.

### `GET /v1/jobs`

Exact-match query for job rediscovery (`attemptId`, `sourceCaptureId`, `captureSessionId`, `runsProductLoop`).

### `GET /v1/jobs/{jobId}`

Returns current `state` (`uploading` | `queued` | `running` | `succeeded` | `failed` | `cancelled` | `interrupted`), `lastEventSequence`, `heartbeatAt`, `telemetry`, `artifacts`, and terminal `result` (if finished). Jobs left `queued` or `running` across a worker restart are marked `interrupted` on startup.

### `GET /v1/jobs/{jobId}/events?after={seq}`

Server-Sent Events (`text/event-stream`) stream:
- Immediately replays all durable events with `sequence > after`.
- Streams new events live as `event: job_event` with `id: <sequence>`.
- Sends `event: heartbeat` every `heartbeatIntervalSeconds` while running.
- Closes cleanly after emitting a terminal event (`finished`, `failed`, `cancelled`).

Event payload fields:
- `sequence` (int, monotonic starting at 1)
- `occurredAt` (ISO-8601 UTC string)
- `kind`: `started` | `loading` | `progress` | `artifact` | `eval` | `warning` | `log` | `finished` | `cancelled` | `failed`
- `stage`: `reconstruct` | `train`
- `phase`: `queued` | `uploading` | `reconstructing` | `training` | `exporting` | `completed` | `failed` | `cancelled`
- `subphase`, `detail`, `current`, `total`
- `training`: optional `{ backendName, deviceName, currentStep, totalSteps, activeSplatCount, maxSplatCount, stepsPerSecond, elapsedSeconds, loss, psnr }`
- `reconstruction`: optional `{ solver, stageName, currentBlock, totalBlocks, secondsPerBlock, registeredImages, totalImages, sparsePointCount, meanReprojectionError }`
- `gpu`: optional `{ providerName, deviceName, utilizationPercent, vramUsedBytes, vramTotalBytes, computeUnitsUsed, computeUnitRatePerHour, estimatedRemainingSeconds }`
- `artifact`: optional `{ id, kind, label, relativePath, byteCount, sha256, contentType, step, cameraName, psnr }`
- `result`: optional terminal summary `{ status, message, artifacts }`

Artifact kinds:
- `preview-splat`: compact SH0 preview `.ply` (~2–6 MB) emitted periodically during training
- `preview-render`: JPEG render of a solved camera view during training
- `sparse-snapshot`: intermediate COLMAP/GLOMAP sparse preview JSON/PLY during reconstruction
- `reconstruction-bundle`: final sparse reconstruction bundle (`cameras`, `images`, `points3D`)
- `splat-ply`: final trained full-quality `.ply`
- `training-checkpoint`: resumable checkpoint metadata JSON

### `GET /v1/jobs/{jobId}/artifacts/{artifactId}`

Streams artifact bytes with `Accept-Ranges: bytes`, `ETag: "<sha256>"`, `X-Splat-SHA256: <sha256>`, and full `Range: bytes=start-end` (`206 Partial Content`) support.

### `POST /v1/jobs/{jobId}/cancel`

Cancels the job, terminates GPU compute (including stopping any Colab VM), emits a `cancelled` event, and returns the updated job status.
