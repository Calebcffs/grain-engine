"""Local UI server: `python -m grain_engine.app` opens the editor in a browser.

Standard library only. Binds to 127.0.0.1, so it is not reachable from other
machines. One photo is held in memory at a time.
"""

from __future__ import annotations

import io
import json
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image, ImageOps

from .film import DevelopParams, develop
from .render import FORMATS_MM, pixel_size_um

UI_DIR = Path(__file__).parent / "ui"
HOST, PORT = "127.0.0.1", 8765
MAX_UPLOAD = 300 * 1024 * 1024

Image.MAX_IMAGE_PIXELS = 400_000_000


class Session:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.full: np.ndarray | None = None
        self.name = "photo"
        self.previews: dict[int, np.ndarray] = {}
        self.caches: dict[int, dict] = {}   # stage cache per preview size
        self.render_lock = threading.Lock()  # one render at a time

    def load(self, data: bytes, name: str) -> dict:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        with self.lock:
            self.full = arr
            self.name = Path(name).stem or "photo"
            self.previews = {}
            self.caches = {}
        h, w = arr.shape[:2]
        return {"width": w, "height": h, "name": self.name}

    def preview(self, long_edge: int) -> np.ndarray:
        with self.lock:
            if self.full is None:
                raise ValueError("no photo loaded")
            h, w = self.full.shape[:2]
            if long_edge <= 0 or long_edge >= max(h, w):
                return self.full
            if long_edge not in self.previews:
                scale = long_edge / max(h, w)
                im = Image.fromarray(to_u8(self.full)).resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS
                )
                self.previews[long_edge] = np.asarray(im, dtype=np.float32) / 255.0
            return self.previews[long_edge]


SESSION = Session()


def to_u8(a: np.ndarray) -> np.ndarray:
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def encode(a: np.ndarray, fmt: str, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(to_u8(a))
    if fmt == "png":
        im.save(buf, "PNG", compress_level=3)
    elif fmt == "tiff":
        im.save(buf, "TIFF", compression="tiff_lzw")
    else:
        im.save(buf, "JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


CONTENT_TYPES = {"jpeg": "image/jpeg", "png": "image/png", "tiff": "image/tiff"}


class Handler(BaseHTTPRequestHandler):
    server_version = "grain-engine"

    def log_message(self, fmt, *args):  # quieter console
        pass

    # --- helpers -----------------------------------------------------------
    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _error(self, status: int, msg: str) -> None:
        self._json({"error": msg}, status)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length", 0))
        if n > MAX_UPLOAD:
            raise ValueError("file too large")
        return self.rfile.read(n)

    # --- routes ------------------------------------------------------------
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (UI_DIR / "index.html").read_bytes()
            return self._send(200, body, "text/html; charset=utf-8")
        if self.path == "/api/info":
            loaded = None
            if SESSION.full is not None:
                h, w = SESSION.full.shape[:2]
                loaded = {"width": w, "height": h, "name": SESSION.name}
            return self._json({"formats": list(FORMATS_MM), "loaded": loaded})
        if self.path.startswith("/api/original"):
            long_edge = int(self.path.rsplit("=", 1)[-1]) if "=" in self.path else 1600
            try:
                img = SESSION.preview(long_edge)
            except ValueError as e:
                return self._error(400, str(e))
            return self._send(200, encode(img, "jpeg", 95), "image/jpeg")
        self._error(404, "not found")

    def do_POST(self):
        try:
            if self.path == "/api/upload":
                name = unquote(self.headers.get("X-Filename", "photo"))
                return self._json(SESSION.load(self._body(), name))
            if self.path in ("/api/render", "/api/export"):
                req = json.loads(self._body() or b"{}")
                params = DevelopParams.from_dict(req.get("params", {}))
                if SESSION.full is None:
                    return self._error(400, "no photo loaded")
                full_long = max(SESSION.full.shape[:2])
                export = self.path == "/api/export"
                long_edge = int(req.get("long_edge", 1600))
                src = SESSION.full if export else SESSION.preview(long_edge)
                cache = None if export else SESSION.caches.setdefault(long_edge, {})
                t = time.perf_counter()
                # Preview is rendered as the whole frame at its own resolution:
                # same film, coarser pixels (resolution independent).
                with SESSION.render_lock:
                    out = develop(src, params, cache=cache)
                ms = round((time.perf_counter() - t) * 1000)
                fmt = req.get("format", "jpeg") if export else "jpeg"
                if fmt not in CONTENT_TYPES:
                    fmt = "jpeg"
                body = encode(out, fmt, 95 if export else 90)
                ext = {"jpeg": "jpg"}.get(fmt, fmt)
                headers = {
                    "X-Render-Ms": str(ms),
                    "X-Pixel-Um": f"{pixel_size_um(params.grain.film_format, max(src.shape[:2])):.2f}",
                    "X-Full-Pixel-Um": f"{pixel_size_um(params.grain.film_format, full_long):.2f}",
                }
                if export:
                    headers["Content-Disposition"] = f'attachment; filename="{SESSION.name}_gold200_xa2.{ext}"'
                return self._send(200, body, CONTENT_TYPES[fmt], headers)
            self._error(404, "not found")
        except Exception as e:  # report to the page instead of dropping the connection
            self._error(HTTPStatus.BAD_REQUEST, f"{type(e).__name__}: {e}")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}/"
    print(f"grain-engine UI running at {url}")
    print("Close this window to stop it.")
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
