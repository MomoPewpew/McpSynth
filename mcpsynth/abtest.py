"""By-ear A/B rounds: a local web page where the user ranks rendered examples in tiers.

open_round copies the examples (and any reference recordings) into renders/ab/<round>/ at matched loudness, writes
the page and serves it from a small HTTP server on 127.0.0.1 (abserver, its own process). The page posts the tiers back
to <round>/result.json; results() reads them, waiting for them if asked, and maps the blind letters back to the
examples."""
from __future__ import annotations

import json
import random
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from . import abserver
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


def _ping(url: str) -> str | None:
    try:
        with urllib.request.urlopen(url + "/ping", timeout=2) as r:
            return json.loads(r.read()).get("mcpsynth_ab")
    except (OSError, ValueError, AttributeError):
        return None


def _detached(base: Path) -> str | None:
    """The page server as its own process on abserver.PORT (started if it isn't up), or None if that fails. With
    systemd it runs as a user service: a host that stops the session's whole process group can't take it along."""
    url = f"http://127.0.0.1:{abserver.PORT}"
    here = _ping(url)
    if here is not None:
        return url if here == str(base) else None
    cmd = [sys.executable, "-m", "mcpsynth.abserver", str(base), str(abserver.PORT)]
    cwd = str(Path(__file__).resolve().parent.parent)
    quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    started = False
    if shutil.which("systemd-run"):
        try:
            started = subprocess.run(["systemd-run", "--user", "--collect", "--quiet", f"--working-directory={cwd}",
                                      *cmd], timeout=10, **quiet).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            pass
    if not started:
        try:
            subprocess.Popen(cmd, cwd=cwd, start_new_session=True, **quiet)
        except OSError:
            return None
    end = time.monotonic() + 20
    while time.monotonic() < end:
        if _ping(url) == str(base):
            return url
        time.sleep(0.2)
    return None


def serve() -> str:
    """The page server's base URL: its own process for the usual renders folder, so the page outlives this session;
    inside this process for any other folder, or when that can't start."""
    from . import studio

    with _lock:
        base = root()
        base.mkdir(parents=True, exist_ok=True)
        if base == studio.HOME / "renders" / "ab":
            url = _detached(base)
            if url:
                return url
        if _server.get("dir") != base:
            if _server.get("httpd"):
                _server["httpd"].shutdown()
            httpd = abserver.make(base)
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


def _sha(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _seconds(path) -> float:
    sr, d = wavfile.read(path)
    return len(d) / sr


def series_dir() -> Path:
    return root() / "series"


def _series(name: str, anchor=None) -> dict:
    """A series of rounds sharing one anchor: created with its anchor (copied, so a re-render at the same path can't
    change it), loaded after. An anchor given again must be the same sound."""
    import re
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60]
    if not slug:
        raise ValueError("series: give a name with letters or digits")
    d = series_dir()
    f = d / f"{slug}.json"
    a = _item(anchor, 0, "anchor") if anchor is not None else None
    if f.is_file():
        meta = json.loads(f.read_text())
        if a and _sha(a["path"]) != meta["sha"]:
            raise ValueError(f"series '{name}' already has an anchor ({meta['label']}) and this one sounds different: "
                             "leave anchor out to keep it, or start a new series")
        return meta
    if not a:
        raise ValueError(f"series '{name}' is new: give its anchor (a WAV of the same notes as the examples; "
                         "the saved preset's render is a good one)")
    d.mkdir(parents=True, exist_ok=True)
    wav = d / f"{slug}-anchor.wav"
    shutil.copyfile(a["path"], wav)
    meta = {"name": name, "slug": slug, "label": a["label"], "source": a["path"], "wav": str(wav), "sha": _sha(wav),
            "rounds": []}
    f.write_text(json.dumps(meta, indent=1))
    return meta


def open_round(examples: list, references: list | None = None, question: str = "", tiers: list[str] | None = None,
               open_browser: bool = True, seed: int | None = None, series: str | None = None,
               anchor=None) -> dict:
    """Make a round: examples (WAV paths or {path, label}) ranked against the question, references playable on the
    page. Always blind: the page shows the examples in a shuffled order as letters, never their labels or file
    names (the user asked for this: knowing which one is the engine change biases them toward it).
    series: rounds of one series all hold its anchor (given with the first round), as one more blind example, so
    results can place every version against the same sound across rounds."""
    ex = [_item(x, i, "example") for i, x in enumerate(examples or [])]
    refs = [_item(x, i, "reference") for i, x in enumerate(references or [])]
    if anchor is not None and not series:
        raise ValueError("an anchor belongs to a series: give series too")
    for e in ex:
        e["sha"] = _sha(e["path"])
    warnings = []
    sm, added = None, False
    if series:
        sm = _series(series, anchor)
        same = [e for e in ex if e["sha"] == sm["sha"]]
        if same:  # the anchor is already among the examples: mark it, don't play it twice
            same[0]["anchor"] = True
        else:
            ex.append({"path": sm["wav"], "label": f"anchor: {sm['label']}", "sha": sm["sha"], "anchor": True})
            added = True
        lens = [_seconds(e["path"]) for e in ex if not e.get("anchor")]
        if lens and abs(_seconds(sm["wav"]) - float(np.median(lens))) > 0.2 * float(np.median(lens)):
            warnings.append(f"the anchor is {_seconds(sm['wav']):.1f} s and the examples ~{float(np.median(lens)):.1f} s: "
                            "an anchor must play the same notes to be compared")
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
    if sm:
        meta["series"] = sm["slug"]
        sm["rounds"].append(rid)
        (series_dir() / f"{sm['slug']}.json").write_text(json.dumps(sm, indent=1))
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
    out = {"round": rid, "url": url, "opened": opened, "examples": len(ex), "references": len(refs)}
    if sm:
        out["series"] = sm["slug"]
        out["anchor_added"] = added
    if warnings:
        out["warnings"] = warnings
    return out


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
    out = {"round": rid, "submitted": True, "submission": body.get("submission", 1), "question": meta["question"],
           "tiers": tiers, "unranked": [entry(s) for s in by_id if s not in placed],
           "comment": str(body.get("comment") or ""),
           "reference_plays": {k: int(v) for k, v in (body.get("reference_plays") or {}).items()}}
    if meta.get("series"):
        out.update(_against_anchor(meta, tiers))
        out["series_table"] = series_table(meta["series"])
    if (rd / "predictions.json").is_file():
        out["prediction"] = prediction(json.loads((rd / "predictions.json").read_text()), tiers)
    return out


def prediction(pred: dict, tiers: list[dict]) -> dict:
    """How often a saved prediction ({"score": {label: distance}}, lower = closer) put two examples from different
    tiers in the user's order. Read only after they've sent: the round stays blind."""
    rank = {e["label"]: i for i, t in enumerate(tiers) for e in t["examples"]}
    got = [(rank[k], v) for k, v in pred.get("score", {}).items() if k in rank]
    ok = n = 0
    for i, (ta, sa) in enumerate(got):
        for tb, sb in got[i + 1:]:
            if ta != tb:
                n += 1
                ok += 0.5 if sa == sb else float((sa < sb) == (ta < tb))  # a tie in the score: half, as in eartest
    return {"agreed": ok, "pairs": n, "share": round(ok / n, 2) if n else None,
            "score": pred.get("score", {})}


def _against_anchor(meta: dict, tiers: list[dict]) -> dict:
    """Each example's place against the round's anchor: tiers above it (+), level (0) or below (-)."""
    by_id = {e["id"]: e for e in meta["examples"]}
    at = {e["id"]: i for i, t in enumerate(tiers) for e in t["examples"]}
    anc = next((e["id"] for e in meta["examples"] if e.get("anchor")), None)
    if anc is None or anc not in at:
        return {"anchor": {"tier": None, "note": "the anchor was left unranked: nothing to place against"}}
    for t in tiers:
        for e in t["examples"]:
            e["vs_anchor"] = at[anc] - at[e["id"]]
            if e["id"] == anc:
                e["anchor"] = True
    return {"anchor": {"tier": tiers[at[anc]]["tier"], "label": by_id[anc]["label"]}}


def series_table(slug: str) -> dict:
    """Every version from a series' sent rounds, placed against the anchor: one row per sound (the same file in
    several rounds is one row), its place in each round and the mean, best first; and the anchor's own tier per
    round (it moving is the context shifting, not the anchor)."""
    f = series_dir() / f"{slug}.json"
    if not f.is_file():
        raise ValueError(f"no such series: {slug}")
    sm = json.loads(f.read_text())
    rows, anchor_tiers = {}, []
    for rid in sm["rounds"]:
        rd = root() / rid
        if not (rd / "result.json").is_file():
            continue
        meta = json.loads((rd / "round.json").read_text())
        body = json.loads((rd / "result.json").read_text())
        at = {}
        for i, t in enumerate(meta["tiers"]):
            for x in body["tiers"].get(t) or []:
                at.setdefault(x, i)
        anc = next((e["id"] for e in meta["examples"] if e.get("anchor")), None)
        if anc not in at:
            continue
        anchor_tiers.append({"round": rid, "tier": meta["tiers"][at[anc]]})
        for e in meta["examples"]:
            if e.get("anchor") or e["id"] not in at:
                continue
            r = rows.setdefault(e.get("sha") or e["path"], {"label": e["label"], "path": e["path"], "rounds": []})
            r["rounds"].append({"round": rid, "vs_anchor": at[anc] - at[e["id"]]})
    out = []
    for r in rows.values():
        r["mean_vs_anchor"] = round(float(np.mean([x["vs_anchor"] for x in r["rounds"]])), 2)
        out.append(r)
    out.sort(key=lambda r: -r["mean_vs_anchor"])
    return {"series": sm["name"], "anchor": sm["label"], "anchor_tiers": anchor_tiers, "versions": out}
