"""The community preset library: a git repo (github.com/MomoPewpew/McpSynth-presets) with an index.json that its CI
rebuilds. Search and fetch over HTTPS; sharing opens a pull request with the GitHub CLI (`gh`)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from .schema import Patch

REPO = os.environ.get("MCPSYNTH_COMMUNITY_REPO", "MomoPewpew/McpSynth-presets")
RAW = f"https://raw.githubusercontent.com/{REPO}/main/"
CATEGORIES = ["pads", "bass", "leads", "keys", "plucks", "arps", "bells", "fx", "drums", "other"]
_cache: dict = {}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mcpsynth"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()


def index(max_age_s: float = 300) -> list[dict]:
    if not _cache or time.time() - _cache["t"] > max_age_s:
        _cache.update(t=time.time(), presets=json.loads(_get(RAW + "index.json"))["presets"])
    return _cache["presets"]


def fetch(path: str) -> dict:
    if not re.fullmatch(r"presets/[a-z]+/[a-z0-9-]+\.json", path):
        raise ValueError(f"not a community preset path: {path}")
    return json.loads(_get(RAW + path))


def search(query: str = "", category: str | None = None, limit: int = 20, include_patches: bool = False) -> list[dict]:
    """Entries whose name, description, tags or category contain every word of `query` (any order, case ignored)."""
    words = query.lower().split()
    out = []
    for e in index():
        if category and e["category"] != category:
            continue
        hay = " ".join([e["name"], e["description"], e["category"], *e["tags"]]).lower()
        if all(w in hay for w in words):
            out.append(dict(e))
        if len(out) >= limit:
            break
    if include_patches:
        for e in out:
            e["patch"] = fetch(e["path"])
    return out


def _run(*cmd: str, cwd: Path | None = None) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])} failed: {(r.stderr or r.stdout).strip()[:400]}")
    return r.stdout.strip()


def share(patch: dict, category: str, note: str = "", dry_run: bool = False) -> dict:
    """Open a pull request adding this preset to presets/<category>/ (forks the repo if needed)."""
    p = Patch.model_validate(patch)
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
    if not p.name or p.name == "untitled" or len(p.description) < 10 or not p.tags:
        raise ValueError("a shared preset needs a name, a one-sentence description and tags")
    from .fetch import share_problems
    problems = share_problems(p)
    if problems:
        raise ValueError("; ".join(problems))
    if any(e["name"].lower() == p.name.lower() for e in index(0)):
        raise ValueError(f"the community library already has a preset named {p.name!r}: pick another name")
    slug = re.sub(r"[^a-z0-9]+", "-", p.name.lower()).strip("-")
    rel = f"presets/{category}/{slug}.json"
    login = _run("gh", "api", "user", "-q", ".login")
    owner = REPO.split("/")[0]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _run("gh", "repo", "clone", REPO, str(d / "r"), "--", "--depth", "1")
        r = d / "r"
        branch = f"add-{slug}"
        _run("git", "checkout", "-b", branch, cwd=r)
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        data = {"name": p.name, "description": p.description, "tags": p.tags,
                **{k: v for k, v in patch.items() if k not in ("name", "description", "tags")}}
        (r / rel).write_text(json.dumps(data, indent=2) + "\n")
        _run("git", "add", rel, cwd=r)
        _run("git", "commit", "-m", f"Add {p.name}", cwd=r)
        if dry_run:
            return {"ok": True, "dry_run": True, "file": rel, "branch": branch, "as": login}
        if login != owner:
            _run("gh", "repo", "fork", REPO, "--clone=false")
            _run("git", "remote", "add", "fork", f"https://github.com/{login}/{REPO.split('/')[1]}.git", cwd=r)
            _run("git", "push", "fork", branch, cwd=r)
            head = f"{login}:{branch}"
        else:
            _run("git", "push", "origin", branch, cwd=r)
            head = branch
        body = (f"{p.description}\n\n{note}\n\n- [x] Released under CC0 (public domain).\n\n"
                "Opened with McpSynth's share_preset at the user's request.")
        url = _run("gh", "pr", "create", "--repo", REPO, "--head", head, "--title", f"Add {p.name}", "--body", body,
                   cwd=r)
    return {"ok": True, "pull_request": url, "file": rel}
