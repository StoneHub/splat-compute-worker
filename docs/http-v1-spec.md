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
    "refine": ["difix_ref"],
    "previewSplat": true,
    "previewRenders": true,
    "resumableUpload": true,
    "rangeDownload": true,
    "sseEvents": true
  },
  "refineModels": [
    {
      "id": "difix_ref",
      "modes": ["repair_artifacts", "water_reflective", "fill_angles", "sky_outpaint"],
      "license": "non-commercial",
      "requiresReferenceFrames": true,
      "requiresReconstruction": true
    }
  ]
}
```

Optional additive `refine` fields under `protocolVersion: 1`:
- `capabilities.refine`: list of installed/enabled refine model IDs (e.g. `[]`, `["difix_ref"]`, or `["mock"]`). Workers only advertise models that are installed and enabled.
- `refineModels`: descriptor objects for each advertised model with `id`, `modes`, `license` (`"non-commercial"` | `"commercial"`), `requiresReferenceFrames`, and `requiresReconstruction`.

When hardware details are not known ahead of provisioning (for example `colab-bridge`), `vramTotalBytes` and `driverVersion` are `null`. If the `colab` CLI binary is missing, `ok` is `false` with a `reason` string and compute capabilities set to `false` (with `capabilities.refine: []` and `refineModels: []`).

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

Creates a job or idempotently attaches to an existing job with the same `jobId` and identical submission payload (resubmitting an existing `jobId` with a different payload returns `409 Conflict`). Supports `stage`: `"reconstruct"` | `"train"` | `"refine"`. Checks the worker's capture cache (`sourceCaptureId` + `relativePath` + `sha256`) and returns which files are already accepted vs. still missing. Legacy `reconstruct`/`train` normalized submissions omit `refineConfig` so existing idempotency records stay identical.

Request (`reconstruct` / `train`):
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

Optional additive `reconstructionConfig` fields under `protocolVersion: 1` (omitted from normalized legacy jobs so idempotency hashes stay identical):
- `cameraGrouping`: `"single"` | `"auto"` | `"per_folder"` (defaults from legacy `singleCamera`: `true` → `"single"`, `false` → `"auto"`).
- `cameraModelsByGroup`: object mapping top-level capture folder prefix (single path segment, e.g. `"cam-01-wide"`) to COLMAP camera model name (normalized uppercase with underscores, e.g. `"simple-radial"` → `"SIMPLE_RADIAL"`). When groups have heterogeneous models, feature extraction runs per group with `CameraMode.SINGLE` + `image_names` against the same database and verifies each image's camera ID and model. When homogeneous with `cameraGrouping: "per_folder"`, `CameraMode.PER_FOLDER` is used.
- `matcher`: `"exhaustive"` | `"sequential"` | `"pairs"`.
- `matchPairsPath`: relative POSIX path to a custom `colmap-match-pairs.txt` declared in `files` under `role: "reconstruction"` (preferred) or `role: "capture"`. Required when `matcher == "pairs"`; if supplied without `matcher`, `matcher` defaults to `"pairs"`. Contradictory `matcher != "pairs"` with `matchPairsPath` is rejected.

#### `stage: "refine"` Submission (`refineConfig`)

When `"stage": "refine"`, `files` MUST declare exactly 1 `.ply` entry with `"role": "splat"` (default max `4 GiB` per file), canonical unique `(role, relativePath)` keys, plus any `capture` and `reconstruction` inputs required by the selected model descriptor. `refineConfig` is required and strictly validated:

```json
{
  "stage": "refine",
  "attemptId": "attempt-1",
  "sourceCaptureId": "capture-1",
  "refineConfig": {
    "mode": "water_reflective",
    "model": "difix_ref",
    "strength": "balanced",
    "distillSteps": 1500,
    "anchorRealViewWeight": 0.7,
    "previewIntervalSteps": 250,
    "coordinateSpace": "parent-ply-v1",
    "metersPerSourceUnit": 1.0,
    "surfaceConstraints": [
      {
        "kind": "water",
        "center": [0.0, 0.0, 0.0],
        "rotationXYZW": [0.0, 0.0, 0.0, 1.0],
        "halfExtentsXZ": [4.0, 6.0],
        "thicknessMeters": 0.35
      }
    ],
    "targetCameras": []
  },
  "files": [
    { "role": "splat", "relativePath": "parent.ply", "byteCount": 1048576, "sha256": "..." },
    { "role": "capture", "relativePath": "selected_00001.jpg", "byteCount": 412890, "sha256": "..." },
    { "role": "reconstruction", "relativePath": "reconstruction-bundle.tar", "byteCount": 262144, "sha256": "..." }
  ]
}
```

`refineConfig` invariants:
- `mode`: `"repair_artifacts"` | `"water_reflective"` | `"fill_angles"` | `"sky_outpaint"` (must be supported by `model`).
- `model`: advertised enabled model ID from `GET /v1/health`.
- `strength`: `"conservative"` | `"balanced"` | `"aggressive"`.
- `distillSteps`: integer in `1..20000`; `previewIntervalSteps`: integer in `1..20000`; `anchorRealViewWeight`: finite float in `0.0..1.0`.
- `coordinateSpace`: `"parent-ply-v1"` (output PLY preserves exact parent coordinate frame and SH degree).
- `metersPerSourceUnit`: optional finite positive float; **required** whenever `surfaceConstraints` is non-empty (`thicknessMeters` is converted to source units via `thicknessMeters / metersPerSourceUnit`).
- `surfaceConstraints`: finite OBB planes (`kind`: `"water"` | `"glass"`, finite 3-float `center`, normalized unit quaternion `rotationXYZW`, positive 2-float `halfExtentsXZ` in source units, positive `thicknessMeters`).
- `targetCameras`: 3–12 camera pins required when `mode == "fill_angles"`. Each pin requires unique `id`, row-major 4×4 rigid OpenCV `worldToCamera` (proper orthonormal `R` with `det(R) = +1` and bottom row `[0, 0, 0, 1]`), positive integer `width`/`height`, positive finite `fx`/`fy`, and finite `cx`/`cy`.

### `PUT /v1/jobs/{jobId}/files`

Uploads one raw binary chunk of a declared file. Writes are serialized per file; holes (offsets skipping ahead of received bytes) and inconsistent retries (overlapping bytes differing from prior uploads) are rejected (`400 Bad Request`). Symlinks and path traversal are rejected. On completion of `role: "splat"`, the worker verifies final byte length, SHA-256, and bounded binary little-endian 3DGS PLY header + finite record structure.

Headers:
- `X-Splat-Role`: `capture` | `reconstruction` | `splat` (mapped explicitly to `inputs/capture`, `inputs/reconstruction`, `inputs/splat`)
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

Exact-match query for job rediscovery (`attemptId`, `sourceCaptureId`, `captureSessionId`, `runsProductLoop`, `stage`, `includeRefine`). Legacy unfiltered queries omit `stage: "refine"` jobs unless `stage=refine` or `includeRefine=true` is explicitly passed.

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
- `stage`: `reconstruct` | `train` | `refine`
- `phase`: `queued` | `uploading` | `reconstructing` | `training` | `refining` | `exporting` | `completed` | `failed` | `cancelled`
- `subphase`, `detail`, `current`, `total`
- `training`: optional `{ backendName, deviceName, currentStep, totalSteps, activeSplatCount, maxSplatCount, stepsPerSecond, elapsedSeconds, loss, psnr }`
- `reconstruction`: optional `{ solver, stageName, currentBlock, totalBlocks, secondsPerBlock, registeredImages, totalImages, sparsePointCount, meanReprojectionError, cameraGroups }`
  - `cameraGroups`: optional list of `{ group, totalImages, registeredImages, cameraModel }` breakdown per top-level folder prefix. Emitted on completion (and copied to `result.cameraGroups`) so selecting the largest sparse component never silently hides an unregistered lens; any group with `totalImages > 0` and `registeredImages == 0` also emits a `warning` event.
- `eval`: optional `{ mode, model, baselineHoldoutPsnr, refinedHoldoutPsnr, psnrDeltaDb, meanVoidFraction }`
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
