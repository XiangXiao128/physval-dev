# SPDX-License-Identifier: Apache-2.0
"""Serve the local StoreCups training workbench on the loopback interface."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .workbench_data import DatasetStore
from .workbench_jobs import JobStore
from .workbench_reports import ReportLibrary
from .workflow_bench import ROOT

UI = Path(__file__).with_name("workbench_ui")


class Workbench(ThreadingHTTPServer):
    def __init__(self, port: int, root: Path = ROOT) -> None:
        self.root = root.resolve()
        state = self.root / "outputs/workbench-state"
        self.datasets = DatasetStore(self.root, state)
        self.jobs = JobStore(self.root, state)
        self.reports = ReportLibrary(self.root / "outputs")
        super().__init__(("127.0.0.1", port), Handler)

    def with_report(self, job: dict, reports: list[dict]) -> dict:
        run = job.get("run")
        url = next((r["url"] for r in reports if run == f"outputs/{r['id']}"), None)
        return {**job, "report_url": url}


class Handler(BaseHTTPRequestHandler):
    server: Workbench

    def _json(self, obj: object, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _file(self, path: Path, *, report: bool) -> None:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            start, end, status = 0, size - 1, 200
            requested = self.headers.get("Range")
            if requested and path.suffix == ".mp4":
                try:
                    unit, part = requested.split("=", 1)
                    left, right = part.split("-", 1)
                    if unit != "bytes" or (not left and not right):
                        raise ValueError
                    if left:
                        start = int(left)
                        end = min(int(right), end) if right else end
                    else:
                        start = max(0, size - int(right))
                    if not 0 <= start <= end:
                        raise ValueError
                    status = 206
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
            mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if path.suffix in {".yaml", ".md", ".jsonl", ".py"}:
                mime = "text/plain; charset=utf-8"
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            if report:
                self.send_header(
                    "Content-Security-Policy",
                    "sandbox allow-popups; default-src 'none'; "
                    "img-src 'self' data:; style-src 'unsafe-inline'; media-src 'self'; frame-ancestors 'self'",
                )
            if path.suffix == ".mp4":
                self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            stream.seek(start)
            remaining = end - start + 1
            while remaining and (chunk := stream.read(min(remaining, 128 * 1024))):
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _length(self) -> int:
        value = self.headers.get("Content-Length", "")
        if not value.isdecimal() or self.headers.get("Transfer-Encoding"):
            raise ValueError("需要提供文件或请求体长度")
        return int(value)

    def _body(self) -> dict:
        length = self._length()
        if self.headers.get_content_type() != "application/json" or length > 65536:
            raise ValueError("请求须为小于 64 KiB 的 JSON 对象")
        value = json.loads(self.rfile.read(length))
        if not isinstance(value, dict):
            raise ValueError("需要 JSON 对象")
        return value

    def _dispatch(self) -> None:
        host = self.headers.get("Host", "")
        if urlsplit("//" + host).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise PermissionError("请使用本机地址或 SSH 端口转发访问")
        method = self.command
        if method not in {"GET", "HEAD"} and self.headers.get("Origin") not in {None, "http://" + host}:
            raise PermissionError("请从工作台页面提交请求")
        url = urlsplit(self.path)
        path = unquote(url.path)
        if "\0" in path:
            raise ValueError("无效的路径")
        app = self.server
        if method in {"GET", "HEAD"}:
            if path == "/" or path in {"/app.js", "/style.css"}:
                return self._file(UI / (path[1:] or "index.html"), report=False)
            if path == "/api/state":
                reports = app.reports.list()
                return self._json(
                    {
                        "reports": reports,
                        "datasets": app.datasets.list(),
                        "defaults": app.jobs.defaults(),
                        "jobs": [app.with_report(job, reports) for job in app.jobs.list()],
                    }
                )
            if path.startswith("/reports/"):
                return self._file(app.reports.file(path.removeprefix("/reports/")), report=True)
            if path.startswith("/api/jobs/"):
                return self._json(app.with_report(app.jobs.detail(path.removeprefix("/api/jobs/")), app.reports.list()))
        if method == "POST" and path == "/api/jobs":
            data = self._body()
            dataset = app.datasets.get(data.get("dataset_id", "default")) if data.get("kind") == "workflow" else None
            return self._json(app.jobs.submit(data, dataset), 201)
        if method == "POST" and path == "/api/datasets":
            return self._json(app.datasets.register(self._body()["path"]), 201)
        if method == "POST" and path == "/api/uploads":
            return self._json(app.datasets.begin(self._body()["name"]), 201)
        match path.split("/"):
            case ["", "api", "uploads", upload_id, "file"] if method == "PUT":
                (filename,) = parse_qs(url.query).get("path", [])
                app.datasets.upload(upload_id, filename, self.rfile, self._length())
                return self._json({"ok": True})
            case ["", "api", "uploads", upload_id, "finish"] if method == "POST":
                self._body()
                return self._json(app.datasets.finish(upload_id), 201)
            case ["", "api", "uploads", upload_id] if method == "DELETE":
                app.datasets.abort(upload_id)
                return self._json({"ok": True})
        raise FileNotFoundError("页面或接口不存在")

    def _handle(self) -> None:
        try:
            self._dispatch()
        except (BrokenPipeError, ConnectionResetError):
            return
        except (PermissionError, FileNotFoundError, BlockingIOError, ValueError, TypeError, KeyError, OSError) as exc:
            status = 400
            if isinstance(exc, PermissionError):
                status = 403
            elif isinstance(exc, FileNotFoundError):
                status = 404
            elif isinstance(exc, (BlockingIOError, FileExistsError)):
                status = 409
            self._json({"error": str(exc) or HTTPStatus(status).phrase}, status)

    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = _handle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with Workbench(args.port) as server:
        print(f"PhysVal 工作台 http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
