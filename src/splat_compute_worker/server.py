"""Threaded HTTP/1.1 server implementing Splats Compute HTTP v1."""

from __future__ import annotations

import hmac
import json
import secrets
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .protocol import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    PROTOCOL_VERSION,
    TERMINAL_STATES,
    utc_now_iso,
)
from .runners import JobRunner
from .store import JobStore


class SplatComputeHTTPServer(ThreadingHTTPServer):
    """HTTP/1.1 server carrying JobStore, JobRunner, and bearer token."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: JobStore,
        runner: JobRunner,
        bearer_token: str | None = None,
        worker_id: str | None = None,
        heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    ) -> None:
        self.store = store
        self.runner = runner
        self.bearer_token = bearer_token if bearer_token is not None else secrets.token_urlsafe(24)
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:10]}"
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        super().__init__(server_address, SplatComputeRequestHandler)


class SplatComputeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: SplatComputeHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _check_auth(self) -> bool:
        token = self.server.bearer_token
        if not token:
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized", "message": "Missing bearer token"})
            return False
        provided = auth[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided, token):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized", "message": "Invalid bearer token"})
            return False
        return True

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]

        if parts == ["v1", "health"]:
            meta = self.server.runner.health_metadata()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "protocolVersion": PROTOCOL_VERSION,
                    "workerId": self.server.worker_id,
                    **meta,
                },
            )
            return

        if not self._check_auth():
            return

        if parts == ["v1", "jobs"]:
            qs = parse_qs(parsed.query)
            runs_loop: bool | None = None
            if "runsProductLoop" in qs:
                runs_loop = qs["runsProductLoop"][0].lower() in ("1", "true", "yes")
            jobs = self.server.store.query_jobs(
                attempt_id=qs.get("attemptId", [None])[0],
                source_capture_id=qs.get("sourceCaptureId", [None])[0],
                capture_session_id=qs.get("captureSessionId", [None])[0],
                runs_product_loop=runs_loop,
            )
            self._send_json(HTTPStatus.OK, {"jobs": jobs})
            return

        if len(parts) == 3 and parts[:2] == ["v1", "jobs"]:
            rec = self.server.store.get_job(parts[2])
            if rec is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
                return
            self._send_json(HTTPStatus.OK, self.server.store.status_dict(rec))
            return

        if len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "events":
            self._handle_sse(parts[2], parse_qs(parsed.query))
            return

        if len(parts) == 5 and parts[:2] == ["v1", "jobs"] and parts[3] == "artifacts":
            self._handle_artifact_download(parts[2], parts[4])
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "notFound"})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]

        try:
            if parts == ["v1", "jobs"]:
                payload = self._read_json_body()
                rec, created = self.server.store.create_or_get_job(payload)
                self._send_json(
                    HTTPStatus.CREATED if created else HTTPStatus.OK,
                    self.server.store.creation_response(rec),
                )
                return

            if len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "start":
                job_id = parts[2]
                rec = self.server.store.get_job(job_id)
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
                    return
                missing = self.server.store.missing_files(rec)
                if missing:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {
                            "error": "missingFiles",
                            "message": f"{len(missing)} declared file(s) have not finished uploading",
                            "missingFiles": missing,
                        },
                    )
                    return
                if rec.state == "uploading":
                    self.server.runner.start(job_id)
                rec = self.server.store.get_job(job_id) or rec
                self._send_json(HTTPStatus.OK, self.server.store.status_dict(rec))
                return

            if len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "cancel":
                job_id = parts[2]
                rec = self.server.store.get_job(job_id)
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
                    return
                if rec.state not in TERMINAL_STATES:
                    self.server.runner.cancel(job_id)
                    if rec.state == "uploading":
                        self.server.store.mark_state(
                            job_id,
                            "cancelled",
                            message="Cancelled before execution started",
                            result={"status": "cancelled", "message": "Cancelled", "artifacts": []},
                        )
                        self.server.store.append_event(
                            job_id,
                            {"kind": "cancelled", "phase": "cancelled", "detail": "Cancelled"},
                        )
                rec = self.server.store.get_job(job_id) or rec
                self._send_json(HTTPStatus.OK, self.server.store.status_dict(rec))
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "notFound"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalidSubmission", "message": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internalError", "message": str(exc)})

    def do_PUT(self) -> None:
        if not self._check_auth():
            return
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        if not (len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "files"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "notFound"})
            return

        job_id = parts[2]
        try:
            role = self.headers.get("X-Splat-Role", "").strip()
            rel_path = self.headers.get("X-Splat-Relative-Path", "").strip()
            offset = int(self.headers.get("X-Splat-Offset", "-1"))
            total_bytes = int(self.headers.get("X-Splat-Total-Bytes", "-1"))
            expected_sha = self.headers.get("X-Splat-File-SHA256", "").strip()
            is_final = self.headers.get("X-Splat-Is-Final", "false").strip().lower() in ("1", "true", "yes")
            length = int(self.headers.get("Content-Length", "0"))
            data = self.rfile.read(length) if length > 0 else b""
            result = self.server.store.receive_file_chunk(
                job_id=job_id,
                role=role,
                relative_path=rel_path,
                offset=offset,
                total_bytes=total_bytes,
                expected_sha256=expected_sha,
                is_final=is_final,
                data=data,
            )
            self._send_json(HTTPStatus.OK, result)
        except KeyError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "transferFailed", "message": str(exc)})
        except RuntimeError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "invalidState", "message": str(exc)})

    def _handle_sse(self, job_id: str, qs: dict[str, list[str]]) -> None:
        rec = self.server.store.get_job(job_id)
        if rec is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
            return

        last_id_header = self.headers.get("Last-Event-ID")
        after_str = qs.get("after", [last_id_header or "0"])[0]
        try:
            cursor = max(0, int(after_str))
        except ValueError:
            cursor = 0

        self.send_response(int(HTTPStatus.OK))
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            while True:
                events, state = self.server.store.wait_for_events(
                    job_id, cursor, timeout=self.server.heartbeat_interval_seconds
                )
                if events:
                    for ev in events:
                        seq = int(ev["sequence"])
                        frame = (
                            f"id: {seq}\n"
                            f"event: job_event\n"
                            f"data: {json.dumps(ev, separators=(',', ':'))}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(frame)
                        cursor = max(cursor, seq)
                    self.wfile.flush()
                else:
                    hb = {
                        "jobId": job_id,
                        "state": state,
                        "lastEventSequence": cursor,
                        "timestamp": utc_now_iso(),
                    }
                    frame = f"event: heartbeat\ndata: {json.dumps(hb, separators=(',', ':'))}\n\n".encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()

                if state in TERMINAL_STATES:
                    # Flush any stragglers written right as state transitioned, then close cleanly.
                    tail = self.server.store.read_events_after(job_id, cursor)
                    for ev in tail:
                        seq = int(ev["sequence"])
                        frame = (
                            f"id: {seq}\n"
                            f"event: job_event\n"
                            f"data: {json.dumps(ev, separators=(',', ':'))}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(frame)
                        cursor = max(cursor, seq)
                    self.wfile.flush()
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _handle_artifact_download(self, job_id: str, artifact_id: str) -> None:
        resolved = self.server.store.resolve_artifact_path(job_id, artifact_id)
        if resolved is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownArtifact"})
            return
        meta, path = resolved
        size = path.stat().st_size
        range_header = self.headers.get("Range")

        start = 0
        end = size - 1 if size > 0 else 0
        status = HTTPStatus.OK

        if range_header and range_header.startswith("bytes=") and size > 0:
            spec = range_header[len("bytes=") :].split(",")[0].strip()
            parts = spec.split("-", 1)
            try:
                if parts[0]:
                    start = int(parts[0])
                    end = int(parts[1]) if parts[1] else size - 1
                else:
                    suffix = int(parts[1])
                    start = max(0, size - suffix)
                    end = size - 1
            except ValueError:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            if start < 0 or start >= size or end < start:
                self.send_response(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT

        length = (end - start + 1) if size > 0 else 0
        self.send_response(int(status))
        self.send_header("Content-Type", meta.get("contentType", "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", f'"{meta["sha256"]}"')
        self.send_header("X-Splat-SHA256", meta["sha256"])
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        if length == 0:
            return
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)
