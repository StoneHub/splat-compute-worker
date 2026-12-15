"""Threaded HTTP/1.1 server implementing Splats Compute HTTP v1."""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .protocol import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    MAX_JSON_BODY_BYTES,
    MAX_PUT_CHUNK_BYTES,
    PROTOCOL_VERSION,
    TERMINAL_STATES,
    utc_now_iso,
)
from .runners import JobRunner
from .store import JobConflictError, JobStore

DEFAULT_LOG_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB
_DECIMAL_RE = re.compile(r"^[0-9]+$")


class _HTTPRequestError(Exception):
    def __init__(self, status: HTTPStatus, error: str, message: str, *, close: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.error = error
        self.message = message
        self.close = close


class RotatingJSONLLogger:
    """Thread-safe rotating JSONL logger for structured request/job telemetry (never logs secrets)."""

    def __init__(
        self,
        log_path: Path,
        *,
        max_bytes: int = DEFAULT_LOG_MAX_BYTES,
        backup_count: int = 3,
    ) -> None:
        self.log_path = log_path
        self.max_bytes = max(1024, int(max_bytes))
        self.backup_count = max(1, int(backup_count))
        self._lock = threading.Lock()

    def _ensure_dir(self) -> None:
        self.log_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        try:
            os.chmod(self.log_path.parent, 0o700)
        except OSError:
            pass

    def _rotate_locked(self) -> None:
        for idx in range(self.backup_count - 1, 0, -1):
            src = self.log_path.with_name(f"{self.log_path.name}.{idx}")
            dst = self.log_path.with_name(f"{self.log_path.name}.{idx + 1}")
            if src.exists():
                src.replace(dst)
        if self.log_path.exists():
            first_backup = self.log_path.with_name(f"{self.log_path.name}.1")
            self.log_path.replace(first_backup)

    def write(self, record: dict[str, Any]) -> None:
        entry = {"ts": utc_now_iso(), **record}
        raw = (json.dumps(entry, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            try:
                self._ensure_dir()
                if self.log_path.exists() and self.log_path.stat().st_size + len(raw) > self.max_bytes:
                    self._rotate_locked()
                fd = os.open(
                    str(self.log_path),
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                )
                try:
                    os.write(fd, raw)
                finally:
                    os.close(fd)
            except OSError:
                return


class SplatComputeHTTPServer(ThreadingHTTPServer):
    """HTTP/1.1 server carrying JobStore, JobRunner, bearer token, and structured logger."""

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
        log_path: Path | None = None,
    ) -> None:
        self.store = store
        self.runner = runner
        self.bearer_token = bearer_token if bearer_token is not None else secrets.token_urlsafe(32)
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:10]}"
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        if ":" in server_address[0]:
            import socket
            self.address_family = socket.AF_INET6
        self.structured_logger = RotatingJSONLLogger(
            log_path or (store.data_dir / "logs" / "bridge.jsonl")
        )
        if runner.log_event is None:
            runner.log_event = self.structured_logger.write
        super().__init__(server_address, SplatComputeRequestHandler)


class SplatComputeRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: SplatComputeHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _begin_request(self) -> tuple[float, str]:
        parsed_path = urlparse(self.path).path or "/"
        self._req_started_at = time.monotonic()
        self._req_path = parsed_path
        self._req_status: int | None = None
        return self._req_started_at, parsed_path

    def _finish_request_log(self, status: int) -> None:
        started = getattr(self, "_req_started_at", None)
        path = getattr(self, "_req_path", "/")
        duration_ms = round((time.monotonic() - started) * 1000.0, 2) if started is not None else 0.0
        self.server.structured_logger.write(
            {
                "event": "http_request",
                "method": self.command,
                "path": path,
                "status": int(status),
                "durationMs": duration_ms,
            }
        )

    def _has_unread_body(self) -> bool:
        if self.headers.get("Transfer-Encoding"):
            return True
        cl = self.headers.get("Content-Length")
        return bool(cl and cl.strip() != "0")

    def _check_auth(self) -> bool:
        token = self.server.bearer_token
        if not token:
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            if self._has_unread_body():
                self.close_connection = True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized", "message": "Missing bearer token"})
            return False
        provided = auth[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided, token):
            if self._has_unread_body():
                self.close_connection = True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized", "message": "Invalid bearer token"})
            return False
        return True

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._req_status = int(status)
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self._finish_request_log(int(status))

    def _send_internal_error(self, exc: Exception) -> None:
        self.server.structured_logger.write(
            {
                "event": "http_error",
                "method": self.command,
                "path": getattr(self, "_req_path", "/"),
                "errorType": type(exc).__name__,
            }
        )
        self.close_connection = True
        self._send_json(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            {"error": "internalError", "message": "Internal server error"},
        )

    def _parse_content_length(self, max_bytes: int) -> int:
        te_headers = self.headers.get_all("Transfer-Encoding") or []
        if te_headers:
            raise _HTTPRequestError(
                HTTPStatus.BAD_REQUEST,
                "unsupportedTransferEncoding",
                "Transfer-Encoding is not supported; send a single Content-Length header",
                close=True,
            )

        cl_headers = self.headers.get_all("Content-Length") or []
        if len(cl_headers) > 1:
            raise _HTTPRequestError(
                HTTPStatus.BAD_REQUEST,
                "invalidContentLength",
                "Multiple Content-Length headers are not allowed",
                close=True,
            )
        if not cl_headers:
            return 0

        raw_len = cl_headers[0].strip()
        if not _DECIMAL_RE.match(raw_len):
            raise _HTTPRequestError(
                HTTPStatus.BAD_REQUEST,
                "invalidContentLength",
                "Content-Length must be a non-negative decimal integer",
                close=True,
            )
        length = int(raw_len)
        if length > max_bytes:
            raise _HTTPRequestError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "payloadTooLarge",
                f"Request body exceeds maximum allowed size of {max_bytes} bytes",
                close=True,
            )
        return length

    def _read_exact(self, length: int) -> bytes:
        if length <= 0:
            return b""
        chunks: list[bytes] = []
        remaining = length
        while remaining > 0:
            part = self.rfile.read(remaining)
            if not part:
                raise _HTTPRequestError(
                    HTTPStatus.BAD_REQUEST,
                    "incompleteBody",
                    "Incomplete request body",
                    close=True,
                )
            chunks.append(part)
            remaining -= len(part)
        return b"".join(chunks)

    def _read_json_body(self) -> dict[str, Any]:
        length = self._parse_content_length(MAX_JSON_BODY_BYTES)
        if length == 0:
            return {}
        raw = self._read_exact(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid JSON request body") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _drain_small_body(self) -> None:
        length = self._parse_content_length(MAX_JSON_BODY_BYTES)
        if length > 0:
            self._read_exact(length)

    def do_GET(self) -> None:
        self._begin_request()
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]

        try:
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

            if parts == ["v1", "status"]:
                self._send_json(HTTPStatus.OK, self.server.runner.status_metadata())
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
        except Exception as exc:
            self._send_internal_error(exc)

    def do_POST(self) -> None:
        self._begin_request()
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
                self._drain_small_body()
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
                self._drain_small_body()
                job_id = parts[2]
                rec = self.server.store.get_job(job_id)
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
                    return
                if rec.state not in TERMINAL_STATES:
                    self.server.runner.cancel(job_id)
                    if rec.state == "uploading":
                        self.server.store.finish_job(
                            job_id,
                            "cancelled",
                            message="Cancelled before execution started",
                            result={"status": "cancelled", "message": "Cancelled", "artifacts": []},
                            event_payload={
                                "kind": "cancelled",
                                "phase": "cancelled",
                                "detail": "Cancelled",
                            },
                        )
                rec = self.server.store.get_job(job_id) or rec
                self._send_json(HTTPStatus.OK, self.server.store.status_dict(rec))
                return

            self._drain_small_body()
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "notFound"})
        except _HTTPRequestError as exc:
            if exc.close:
                self.close_connection = True
            self._send_json(exc.status, {"error": exc.error, "message": exc.message})
        except JobConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "jobConflict", "message": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalidSubmission", "message": str(exc)})
        except Exception as exc:
            self._send_internal_error(exc)

    def do_PUT(self) -> None:
        self._begin_request()
        if not self._check_auth():
            return
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        if not (len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "files"):
            if self._has_unread_body():
                self.close_connection = True
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "notFound"})
            return

        job_id = parts[2]
        try:
            length = self._parse_content_length(MAX_PUT_CHUNK_BYTES)
            role = self.headers.get("X-Splat-Role", "").strip()
            rel_path = self.headers.get("X-Splat-Relative-Path", "").strip()
            offset = int(self.headers.get("X-Splat-Offset", "-1"))
            total_bytes = int(self.headers.get("X-Splat-Total-Bytes", "-1"))
            expected_sha = self.headers.get("X-Splat-File-SHA256", "").strip()
            is_final = self.headers.get("X-Splat-Is-Final", "false").strip().lower() in ("1", "true", "yes")
            data = self._read_exact(length)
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
        except _HTTPRequestError as exc:
            if exc.close:
                self.close_connection = True
            self._send_json(exc.status, {"error": exc.error, "message": exc.message})
        except KeyError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "transferFailed", "message": str(exc)})
        except RuntimeError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "invalidState", "message": str(exc)})
        except Exception as exc:
            self._send_internal_error(exc)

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
        self.close_connection = True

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
            pass
        finally:
            self._finish_request_log(int(HTTPStatus.OK))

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
                self.send_response(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                self._finish_request_log(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))
                return
            if start < 0 or start >= size or end < start:
                self.send_response(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                self._finish_request_log(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))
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

        if length > 0:
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        self._finish_request_log(int(status))
