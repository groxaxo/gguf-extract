#!/usr/bin/env python3
"""
GGUF Local Sink Server
======================
Listens on 127.0.0.1:PORT, accepts browser-side fetch() POSTs from any page
(including HTTPS HuggingFace pages) and saves extracted GGUF data locally.

Chrome's localhost exception allows HTTPS pages to POST to http://127.0.0.1
without triggering mixed-content blocks. Full CORS support is included so
fetch() responses are accepted by the browser too.

Endpoints
---------
  GET  /health   → {"ok": true, "version": 2}
  POST /save     → saves file, returns {"ok": true, "path": ..., "tensor_count": ..., "metadata_count": ...}
  OPTIONS *      → CORS preflight

POST body (JSON preferred):
  {"filename": "model.gguf", "payload": "<json string>"}

POST body (form-urlencoded fallback):
  filename=model.gguf&payload=<url-encoded json string>

Usage
-----
  python3 sink_server.py                     # default port 8123
  python3 sink_server.py --port 9000
  python3 sink_server.py --downloads /tmp/gguf --index /tmp/results.json

The server is designed to be started once and left running. It logs to a
file so it can safely be launched with nohup.
"""

import argparse
import json
import logging
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

# ── defaults ────────────────────────────────────────────────────────────────
_HOME = Path.home()
DOWNLOADS_DEFAULT = _HOME / "Downloads"
INDEX_DEFAULT = _HOME / "ud_results.json"
LOG_DEFAULT = _HOME / "gguf_local_sink.log"
HOST = "127.0.0.1"
PORT_DEFAULT = 8123
VERSION = 2

# ── module-level mutable config (set in main()) ──────────────────────────────
DOWNLOADS = DOWNLOADS_DEFAULT
INDEX_FILE = INDEX_DEFAULT

# ── logging ──────────────────────────────────────────────────────────────────
log = logging.getLogger("gguf-sink")


def _setup_logging(log_file: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)


# ── helpers ──────────────────────────────────────────────────────────────────


def _add_cors(handler: "Handler") -> None:
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.send_header("Cache-Control", "no-cache")


def _send_json(handler: "Handler", status: int, obj: dict) -> None:
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    _add_cors(handler)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _atomic_write(path: Path, text: str) -> None:
    """Write to a temp file then rename — safe against partial writes."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _update_index(key: str, payload_obj: dict) -> None:
    merged = {}
    if INDEX_FILE.exists():
        try:
            merged = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    merged[key] = payload_obj
    _atomic_write(INDEX_FILE, json.dumps(merged, indent=2, ensure_ascii=False))


# ── request handler ──────────────────────────────────────────────────────────


class Handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self) -> None:
        self.send_response(200)
        _add_cors(self)
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("", "/health"):
            _send_json(self, 200, {"ok": True, "version": VERSION})
        else:
            _send_json(self, 404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:
        if self.path not in ("/save", "/save/"):
            _send_json(self, 404, {"ok": False, "error": "unknown path — use /save"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        ctype = self.headers.get("Content-Type", "")

        # ── parse body ───────────────────────────────────────────────────────
        if "application/json" in ctype:
            try:
                body = json.loads(raw)
            except json.JSONDecodeError as e:
                _send_json(self, 400, {"ok": False, "error": f"JSON parse error: {e}"})
                return
            filename = body.get("filename", "")
            payload = body.get("payload", "")
            if isinstance(payload, (dict, list)):
                payload = json.dumps(payload, ensure_ascii=False)
        else:
            form = parse_qs(raw, keep_blank_values=True)
            filename = form.get("filename", [""])[0]
            payload = form.get("payload", [""])[0]

        if not filename or not payload:
            _send_json(
                self, 400, {"ok": False, "error": "missing 'filename' or 'payload'"}
            )
            return

        # ── sanitize filename ────────────────────────────────────────────────
        safe_name = Path(filename).name
        if not safe_name or safe_name.startswith("."):
            _send_json(self, 400, {"ok": False, "error": "invalid filename"})
            return

        # ── write file ───────────────────────────────────────────────────────
        out_path = DOWNLOADS / f"{safe_name}.json"
        try:
            _atomic_write(out_path, payload)
        except OSError as e:
            log.error("write failed %s: %s", out_path, e)
            _send_json(self, 500, {"ok": False, "error": str(e)})
            return

        # ── update aggregate index ───────────────────────────────────────────
        tensor_count = metadata_count = None
        try:
            payload_obj = json.loads(payload)
            tensor_count = payload_obj.get("tensor_count")
            metadata_count = payload_obj.get("metadata_count")
            _update_index(safe_name, payload_obj)
        except Exception as e:
            log.warning("index update failed for %s: %s", safe_name, e)

        log.info(
            "saved  %-50s  tensors=%-4s  meta=%s",
            safe_name,
            tensor_count,
            metadata_count,
        )
        _send_json(
            self,
            200,
            {
                "ok": True,
                "path": str(out_path),
                "tensor_count": tensor_count,
                "metadata_count": metadata_count,
            },
        )

    def log_message(self, fmt, *args):
        pass  # suppress built-in access log; we use our own


# ── entry point ──────────────────────────────────────────────────────────────


def main() -> None:
    global DOWNLOADS, INDEX_FILE

    p = argparse.ArgumentParser(description=f"GGUF local sink server v{VERSION}")
    p.add_argument(
        "--port",
        type=int,
        default=PORT_DEFAULT,
        help="Port to listen on (default: %(default)s)",
    )
    p.add_argument(
        "--downloads",
        type=Path,
        default=DOWNLOADS_DEFAULT,
        help="Directory for per-file JSONs",
    )
    p.add_argument(
        "--index", type=Path, default=INDEX_DEFAULT, help="Aggregate index JSON path"
    )
    p.add_argument("--log", type=Path, default=LOG_DEFAULT, help="Log file path")
    args = p.parse_args()

    DOWNLOADS = args.downloads
    INDEX_FILE = args.index
    DOWNLOADS.mkdir(parents=True, exist_ok=True)

    _setup_logging(args.log)
    log.info("GGUF Local Sink v%d  →  http://%s:%d", VERSION, HOST, args.port)
    log.info("Downloads  %s", DOWNLOADS)
    log.info("Index      %s", INDEX_FILE)

    server = HTTPServer((HOST, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Stopped.")


if __name__ == "__main__":
    main()
