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
    redact_secrets_in_obj,
    utc_now_iso,
)
from .runners import JobRunner
from .store import JobConflictError, JobStore, StorageQuotaError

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
    """Thread-safe rotating JSONL logger (0600, O_NOFOLLOW; never logs secrets)."""

    def __init__(self, log_path: Path, *, max_bytes: int = DEFAULT_LOG_MAX_BYTES, backup_count: int = 3) -> None:
        self.log_path = log_path
        self.max_bytes = max(1024, int(max_bytes))
        self.backup_count = max(1, int(backup_count))
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        safe_record = redact_secrets_in_obj(record)
        raw = (json.dumps({"ts": utc_now_iso(), **safe_record}, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            try:
                self.log_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                os.chmod(self.log_path.parent, 0o700)
                if self.log_path.exists() and self.log_path.stat().st_size + len(raw) > self.max_bytes:
                    for idx in range(self.backup_count - 1, 0, -1):
                        src = self.log_path.with_name(f"{self.log_path.name}.{idx}")
                        if src.exists():
                            src.replace(self.log_path.with_name(f"{self.log_path.name}.{idx + 1}"))
                    self.log_path.replace(self.log_path.with_name(f"{self.log_path.name}.1"))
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

    def _begin_request(self) -> None:
        self._req_started_at = time.monotonic()
        self._req_path = urlparse(self.path).path or "/"

    def _finish_request_log(self, status: int) -> None:
        started = getattr(self, "_req_started_at", None)
        self.server.structured_logger.write(
            {
                "event": "http_request",
                "method": self.command,
                "path": getattr(self, "_req_path", "/"),
                "status": int(status),
                "durationMs": round((time.monotonic() - started) * 1000.0, 2) if started else 0.0,
            }
        )

    def _has_unread_body(self) -> bool:
        cl = self.headers.get("Content-Length")
        return bool(self.headers.get("Transfer-Encoding") or (cl and cl.strip() != "0"))

    def _check_auth(self) -> bool:
        token = self.server.bearer_token
        if not token:
            return True
        auth = self.headers.get("Authorization", "")
        ok = auth.startswith("Bearer ") and hmac.compare_digest(auth[7:].strip(), token)
        if not ok:
            if self._has_unread_body():
                self.close_connection = True
            msg = "Invalid bearer token" if auth.startswith("Bearer ") else "Missing bearer token"
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized", "message": msg})
        return ok

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self._finish_request_log(int(status))

    def _send_http_error(self, exc: _HTTPRequestError) -> None:
        if exc.close:
            self.close_connection = True
        self._send_json(exc.status, {"error": exc.error, "message": exc.message})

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
        if self.headers.get_all("Transfer-Encoding"):
            raise _HTTPRequestError(
                HTTPStatus.BAD_REQUEST,
                "unsupportedTransferEncoding",
                "Transfer-Encoding is not supported; send a single Content-Length header",
                close=True,
            )
        cl_headers = self.headers.get_all("Content-Length") or []
        if len(cl_headers) > 1 or (cl_headers and not _DECIMAL_RE.match(cl_headers[0].strip())):
            raise _HTTPRequestError(
                HTTPStatus.BAD_REQUEST,
                "invalidContentLength",
                "Content-Length must be a single non-negative decimal integer",
                close=True,
            )
        length = int(cl_headers[0].strip()) if cl_headers else 0
        if length > max_bytes:
            raise _HTTPRequestError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "payloadTooLarge",
                f"Request body exceeds maximum allowed size of {max_bytes} bytes",
                close=True,
            )
        return length

    def _read_exact(self, length: int) -> bytes:
        chunks: list[bytes] = []
        remaining = length
        while remaining > 0:
            part = self.rfile.read(remaining)
            if not part:
                raise _HTTPRequestError(
                    HTTPStatus.BAD_REQUEST, "incompleteBody", "Incomplete request body", close=True
                )
            chunks.append(part)
            remaining -= len(part)
        return b"".join(chunks)

    def _read_json_body(self) -> dict[str, Any]:
        length = self._parse_content_length(MAX_JSON_BODY_BYTES)
        if not length:
            return {}
        try:
            data = json.loads(self._read_exact(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid JSON request body") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _drain_small_body(self) -> None:
        if length := self._parse_content_length(MAX_JSON_BODY_BYTES):
            self._read_exact(length)

    def do_GET(self) -> None:
        self._begin_request()
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]

        try:
            self._parse_content_length(0)
            if parts == ["v1", "health"]:
                meta = self.server.runner.health_metadata()
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "protocolVersion": PROTOCOL_VERSION, "workerId": self.server.worker_id, **meta},
                )
                return

            if not self._check_auth():
                return

            if parts == ["v1", "status"]:
                self._send_json(HTTPStatus.OK, self.server.runner.status_metadata())
            elif parts == ["v1", "jobs"]:
                qs = parse_qs(parsed.query)
                runs_loop = (
                    qs["runsProductLoop"][0].lower() in ("1", "true", "yes")
                    if "runsProductLoop" in qs
                    else None
                )
                include_refine = (
                    qs["includeRefine"][0].lower() in ("1", "true", "yes")
                    if "includeRefine" in qs
                    else False
                )
                jobs = self.server.store.query_jobs(
                    attempt_id=qs.get("attemptId", [None])[0],
                    source_capture_id=qs.get("sourceCaptureId", [None])[0],
                    capture_session_id=qs.get("captureSessionId", [None])[0],
                    runs_product_loop=runs_loop,
                    stage=qs.get("stage", [None])[0],
                    include_refine=include_refine,
                )
                self._send_json(HTTPStatus.OK, {"jobs": jobs})
            elif len(parts) == 3 and parts[:2] == ["v1", "jobs"]:
                rec = self.server.store.get_job(parts[2])
                if rec is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
                else:
                    self._send_json(HTTPStatus.OK, self.server.store.status_dict(rec))
            elif len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "events":
                self._handle_sse(parts[2], parse_qs(parsed.query))
            elif len(parts) == 5 and parts[:2] == ["v1", "jobs"] and parts[3] == "artifacts":
                self._handle_artifact_download(parts[2], parts[4])
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "notFound"})
        except _HTTPRequestError as exc:
            self._send_http_error(exc)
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
                rec, created = self.server.store.create_or_get_job(
                    payload,
                    allowed_refine_models=self.server.runner.enabled_refine_models(),
                )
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
            self._send_http_error(exc)
        except JobConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "jobConflict", "message": str(exc)})
        except StorageQuotaError as exc:
            self._send_json(HTTPStatus.INSUFFICIENT_STORAGE, {"error": "insufficientStorage", "message": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalidSubmission", "message": str(exc)})
        except Exception as exc:
            self._send_internal_error(exc)

    def do_PUT(self) -> None:
        self._begin_request()
        if not self._check_auth():
            return
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        if not (len(parts) == 4 and parts[:2] == ["v1", "jobs"] and parts[3] == "files"):
            if self._has_unread_body():
                self.close_connection = True
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "notFound"})
            return

        body_consumed = False
        try:
            length = self._parse_content_length(MAX_PUT_CHUNK_BYTES)
            role = self.headers.get("X-Splat-Role", "").strip()
            rel_path = self.headers.get("X-Splat-Relative-Path", "").strip()
            offset = int(self.headers.get("X-Splat-Offset", "-1"))
            total_bytes = int(self.headers.get("X-Splat-Total-Bytes", "-1"))
            expected_sha = self.headers.get("X-Splat-File-SHA256", "").strip()
            is_final = self.headers.get("X-Splat-Is-Final", "false").strip().lower() in ("1", "true", "yes")
            data = self._read_exact(length)
            body_consumed = True
            result = self.server.store.receive_file_chunk(
                job_id=parts[2],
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
            self._send_http_error(exc)
        except KeyError:
            if not body_consumed:
                self.close_connection = True
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
        except StorageQuotaError as exc:
            if not body_consumed:
                self.close_connection = True
            self._send_json(HTTPStatus.INSUFFICIENT_STORAGE, {"error": "insufficientStorage", "message": str(exc)})
        except ValueError as exc:
            if not body_consumed:
                self.close_connection = True
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "transferFailed", "message": str(exc)})
        except RuntimeError as exc:
            if not body_consumed:
                self.close_connection = True
            self._send_json(HTTPStatus.CONFLICT, {"error": "invalidState", "message": str(exc)})
        except Exception as exc:
            self._send_internal_error(exc)

    def _write_sse_events(self, events: list[dict[str, Any]], cursor: int) -> int:
        for ev in events:
            seq = int(ev["sequence"])
            frame = f"id: {seq}\nevent: job_event\ndata: {json.dumps(ev, separators=(',', ':'))}\n\n"
            self.wfile.write(frame.encode("utf-8"))
            cursor = max(cursor, seq)
        self.wfile.flush()
        return cursor

    def _handle_sse(self, job_id: str, qs: dict[str, list[str]]) -> None:
        if self.server.store.get_job(job_id) is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownJob"})
            return

        after_str = qs.get("after", [self.headers.get("Last-Event-ID") or "0"])[0]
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
                    cursor = self._write_sse_events(events, cursor)
                else:
                    hb = {"jobId": job_id, "state": state, "lastEventSequence": cursor, "timestamp": utc_now_iso()}
                    self.wfile.write(f"event: heartbeat\ndata: {json.dumps(hb, separators=(',', ':'))}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if state in TERMINAL_STATES:
                    tail = self.server.store.read_events_after(job_id, cursor)
                    if tail:
                        cursor = self._write_sse_events(tail, cursor)
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self._finish_request_log(int(HTTPStatus.OK))

    def _send_range_error(self, size: int) -> None:
        self.send_response(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))
        self.send_header("Content-Range", f"bytes */{size}")
        self.send_header("Content-Length", "0")
        self.end_headers()
        self._finish_request_log(int(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE))

    def _handle_artifact_download(self, job_id: str, artifact_id: str) -> None:
        resolved = self.server.store.resolve_artifact_path(job_id, artifact_id)
        if resolved is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknownArtifact"})
            return
        meta, path = resolved
        size = path.stat().st_size
        range_header = self.headers.get("Range")

        start, end, status = 0, (size - 1 if size > 0 else 0), HTTPStatus.OK
        if range_header and range_header.startswith("bytes=") and size > 0:
            parts = range_header[6:].split(",")[0].strip().split("-", 1)
            try:
                if parts[0]:
                    start, end = int(parts[0]), (int(parts[1]) if parts[1] else size - 1)
                else:
                    start, end = max(0, size - int(parts[1])), size - 1
            except ValueError:
                self._send_range_error(size)
                return
            if start < 0 or start >= size or end < start:
                self._send_range_error(size)
                return
            end, status = min(end, size - 1), HTTPStatus.PARTIAL_CONTENT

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
