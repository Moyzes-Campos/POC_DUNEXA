from __future__ import annotations

import json
from pathlib import Path
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
import socket
import time

from .config import SupervisorConfig
from .supervisor import VisionSupervisor


class SupervisorHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], request_handler_class, config: SupervisorConfig, supervisor: VisionSupervisor) -> None:
        super().__init__(server_address, request_handler_class)
        self.config = config
        self.supervisor = supervisor
        self.static_dir = Path(config.static_dir)
        self.brand_dir = Path(config.brand_dir)


class SupervisorRequestHandler(BaseHTTPRequestHandler):
    server: SupervisorHTTPServer

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        routes = {
            "/": self._serve_index,
            "/index.html": self._serve_index,
            "/api/status": self._serve_status,
            "/api/events": self._serve_events,
            "/api/health": self._serve_health,
            "/stream.mjpg": self._serve_mjpeg,
        }
        handler = routes.get(path)
        if handler is None:
            if path.startswith("/assets/"):
                filename = Path(path).name
                content_type = guess_type(filename)[0] or "application/octet-stream"
                self._serve_static(filename, content_type)
                return
            filename = Path(path).name
            static_candidate = self.server.static_dir / filename
            if filename and static_candidate.exists():
                content_type = guess_type(filename)[0] or "application/octet-stream"
                self._serve_static(filename, content_type)
                return
            if path.startswith("/branding/"):
                filename = Path(path).name
                self._serve_brand(filename)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Rota nao encontrada")
            return
        handler()

    def log_message(self, format: str, *args) -> None:
        return

    def _serve_index(self) -> None:
        self._serve_static("index.html", "text/html; charset=utf-8")

    def _serve_static(self, filename: str, content_type: str) -> None:
        path = self.server.static_dir / filename
        self._serve_file(path, content_type)

    def _serve_brand(self, filename: str) -> None:
        path = self.server.brand_dir / filename
        content_type = guess_type(path.name)[0] or "application/octet-stream"
        self._serve_file(path, content_type)

    def _serve_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Arquivo nao encontrado")
            return
        content = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _serve_status(self) -> None:
        payload = json.dumps(self.server.supervisor.status()).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _serve_events(self) -> None:
        payload = json.dumps({"events": self.server.supervisor.recent_events()}).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _serve_health(self) -> None:
        status_code, body = self.server.supervisor.health_status()
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _serve_mjpeg(self) -> None:
        boundary = "frame"
        self.send_response(HTTPStatus.OK)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.end_headers()
        try:
            while True:
                frame = self.server.supervisor.latest_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue
                self.wfile.write(f"--{boundary}\r\n".encode("ascii"))
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            return


def create_server(config: SupervisorConfig, supervisor: VisionSupervisor) -> SupervisorHTTPServer:
    return SupervisorHTTPServer((config.host, config.port), SupervisorRequestHandler, config, supervisor)
