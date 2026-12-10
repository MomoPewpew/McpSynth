"""By-ear A/B rounds: a local web page where the user ranks rendered examples in tiers.

open_round copies the examples (and any reference recordings) into renders/ab/<round>/ at matched loudness, writes
the page and serves it from a small HTTP server on 127.0.0.1 inside this process. The page posts the tiers back
to <round>/result.json; results() reads them, waiting for them if asked, and maps the blind letters back to the
examples."""
from __future__ import annotations

import json
import random
import secrets
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .analysis import loudness_lufs

TARGET_LUFS = -23.0
PEAK_MAX = 0.98
MAX_EXAMPLES = 40
DEFAULT_TIERS = ["S", "A", "B", "C", "D"]
PAGE = Path(__file__).resolve().parent / "abtest_page.html"
LETTERS = [chr(ord("A") + i) for i in range(26)] + [f"A{chr(ord('A') + i)}" for i in range(14)]

_server: dict = {}
_lock = threading.Lock()


def root() -> Path:
    from . import studio

    return studio.RENDERS / "ab"


def _read(path: str) -> tuple[int, np.ndarray]:
    sr, d = wavfile.read(path)
    if d.dtype.kind in "iu":
        d = d.astype(np.float64) / float(np.iinfo(d.dtype).max)
    d = np.asarray(d, dtype=np.float64)
    return sr, (d[None, :] if d.ndim == 1 else d.T)


def _matched(items: list[tuple[str, Path]]) -> None:
    """Write each (source, dest) at TARGET_LUFS, all scaled by one gain so the loudest peak stays under PEAK_MAX."""
    loaded = []
    for src, dst in items:
        sr, y = _read(src)
        lufs = loudness_lufs(y, sr)
        y = y * 10 ** ((TARGET_LUFS - lufs) / 20) if np.isfinite(lufs) else y
        loaded.append((sr, y, dst))
    peak = max((float(np.abs(y).max()) for _, y, _ in loaded), default=0.0)
    g = min(1.0, PEAK_MAX / peak) if peak > 0 else 1.0
    for sr, y, dst in loaded:
        wavfile.write(dst, sr, np.ascontiguousarray((y * g).T.astype(np.float32)))


class _Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):  # stdio is the MCP channel: keep quiet
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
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
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"ok": True, "submission": body["submission"]}).encode())


def serve() -> str:
    """Start (once per process) the page server on 127.0.0.1; returns its base URL."""
    with _lock:
        base = root()
        if _server.get("dir") != base:
            if _server.get("httpd"):
                _server["httpd"].shutdown()
            base.mkdir(parents=True, exist_ok=True)
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: _Handler(*a, directory=str(base), **k))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            _server.update(httpd=httpd, dir=base, url=f"http://127.0.0.1:{httpd.server_address[1]}")
        return _server["url"]


def _item(x, i: int, kind: str) -> dict:
    if isinstance(x, str):
        x = {"path": x}
    if not isinstance(x, dict) or not x.get("path"):
        raise ValueError(f"{kind} {i + 1}: give a WAV path (or {{'path': ..., 'label': ...}})")
    if not Path(x["path"]).is_file():
        raise FileNotFoundError(f"{kind} {i + 1}: no such file: {x['path']}")
    return {"path": str(x["path"]), "label": str(x.get("label") or Path(x["path"]).stem)}


def open_round(examples: list, references: list | None = None, question: str = "", tiers: list[str] | None = None,
               open_browser: bool = True, seed: int | None = None) -> dict:
    """Make a round: examples (WAV paths or {path, label}) ranked against the question, references playable on the
    page. Always blind: the page shows the examples in a shuffled order as letters, never their labels or file
    names (the user asked for this: knowing which one is the engine change biases them toward it)."""
    ex = [_item(x, i, "example") for i, x in enumerate(examples or [])]
    refs = [_item(x, i, "reference") for i, x in enumerate(references or [])]
    if not 2 <= len(ex) <= MAX_EXAMPLES:
        raise ValueError(f"give 2-{MAX_EXAMPLES} examples (got {len(ex)})")
    tiers = [str(t) for t in (tiers or DEFAULT_TIERS)]
    if not 2 <= len(tiers) <= 9 or len(set(tiers)) != len(tiers):
        raise ValueError("tiers: 2-9 distinct names, best first")
    rid = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    rd = root() / rid
    rd.mkdir(parents=True)
    order = list(range(len(ex)))
    random.Random(seed).shuffle(order)
    shown, jobs = [], []
    for pos, i in enumerate(order):
        sid = LETTERS[pos]
        shown.append({"id": sid, "file": f"ex-{sid}.wav", "label": sid, "index": i})
        jobs.append((ex[i]["path"], rd / f"ex-{sid}.wav"))
    rshown = []
    for j, r in enumerate(refs):
        rshown.append({"id": f"ref{j + 1}", "file": f"ref-{j + 1}.wav", "label": r["label"]})
        jobs.append((r["path"], rd / f"ref-{j + 1}.wav"))
    _matched(jobs)
    meta = {"round": rid, "question": question, "tiers": tiers, "blind": True, "created": time.time(),
            "examples": [{**s, **ex[s["index"]]} for s in shown], "references": rshown}
    (rd / "round.json").write_text(json.dumps(meta, indent=1))
    page = {"round": rid, "question": question, "tiers": tiers,
            "examples": [{k: s[k] for k in ("id", "file", "label")} for s in shown], "references": rshown}
    html = PAGE.read_text().replace("/*ROUND*/null", json.dumps(page).replace("</", "<\\/"))
    (rd / "index.html").write_text(html)
    url = f"{serve()}/{rid}/"
    opened = False
    if open_browser:
        try:
            opened = webbrowser.open(url)
        except webbrowser.Error:
            opened = False
    return {"round": rid, "url": url, "opened": opened, "examples": len(ex), "references": len(refs)}


def results(rid: str, wait_s: float = 0.0) -> dict:
    """The submitted tiers, best first, with each example's label and path; waits up to wait_s for a submission."""
    rd = root() / rid
    if "/" in rid or not (rd / "round.json").is_file():
        raise ValueError(f"no such round: {rid}")
    meta = json.loads((rd / "round.json").read_text())
    res = rd / "result.json"
    end = time.monotonic() + max(0.0, wait_s)
    while not res.is_file() and time.monotonic() < end:
        time.sleep(0.5)
    if not res.is_file():
        return {"round": rid, "submitted": False, "url": f"{serve()}/{rid}/"}
    body = json.loads(res.read_text())
    by_id = {e["id"]: e for e in meta["examples"]}
    plays = body.get("plays") or {}

    def entry(sid):
        e = by_id[sid]
        return {"id": sid, "label": e["label"], "path": e["path"], "plays": int(plays.get(sid, 0))}

    placed = set()
    tiers = []
    for t in meta["tiers"]:
        ids = [s for s in (body["tiers"].get(t) or []) if s in by_id and s not in placed]
        placed.update(ids)
        tiers.append({"tier": t, "examples": [entry(s) for s in ids]})
    return {"round": rid, "submitted": True, "submission": body.get("submission", 1), "question": meta["question"],
            "tiers": tiers, "unranked": [entry(s) for s in by_id if s not in placed],
            "comment": str(body.get("comment") or ""),
            "reference_plays": {k: int(v) for k, v in (body.get("reference_plays") or {}).items()}}
