"""The A/B rounds' page server: `python -m mcpsynth.abserver DIR PORT`. Standard library only (it must start fast).

It runs as its own process, not inside the MCP server: hosts stop an idle agent session with everything it started,
and the page went down while the user was still listening (2026-12-13). It quits after IDLE_S without a request."""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 47810
IDLE_S = 24 * 3600.0


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):  # in-process, stdio is the MCP channel: keep quiet
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, body: dict) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        self.server.last = time.monotonic()
        if self.path == "/ping":  # which folder this server shows
            self._json({"mcpsynth_ab": str(self.directory)})
            return
        super().do_GET()

    def do_POST(self):
        self.server.last = time.monotonic()
        parts = self.path.strip("/").split("/")
        rd = Path(self.directory) / parts[0] if len(parts) == 2 and parts[1] == "submit" else None
        if rd is None or not (rd / "round.json").is_file() or "/" in parts[0] or parts[0].startswith("."):
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(min(n, 1 << 20)))
            assert isinstance(body, dict) and isinstance(body.get("tiers"), dict)
        except (ValueError, AssertionError):
            self.send_error(400)
            return
        prev = rd / "result.json"
        body["submission"] = json.loads(prev.read_text()).get("submission", 0) + 1 if prev.is_file() else 1
        body["submitted_at"] = time.time()
        tmp = rd / "result.json.tmp"
        tmp.write_text(json.dumps(body, indent=1))
        tmp.replace(prev)
        self._json({"ok": True, "submission": body["submission"]})


def make(base, port: int = 0) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer(("127.0.0.1", port), lambda *a, **k: Handler(*a, directory=str(base), **k))
    httpd.daemon_threads = True
    httpd.last = time.monotonic()
    return httpd


def main() -> None:
    httpd = make(sys.argv[1], int(sys.argv[2]))

    def watch():
        while time.monotonic() - httpd.last < IDLE_S:
            time.sleep(60)
        httpd.shutdown()

    threading.Thread(target=watch, daemon=True).start()
    httpd.serve_forever()


if __name__ == "__main__":
    main()
