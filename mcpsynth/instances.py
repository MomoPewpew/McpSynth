"""Agent side of the plugin file protocol (mirror of rust/plugin/src/protocol.rs, see docs/PLUGIN_PLAN.md).

~/.mcpsynth/library/**/*.json              saved presets (plugin: left list; user-made folders)
~/.mcpsynth/instances/<id>/instance.json   heartbeat + state, written by each plugin instance
~/.mcpsynth/instances/<id>/test/*.json     test bin (plugin: right list), written here
~/.mcpsynth/instances/<id>/rejected/*.json presets the user rejected in the plugin
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from .schema import Patch

ALIVE_SECS = 10


def data_dir() -> Path:
    return Path(os.environ.get("MCPSYNTH_DATA", Path.home() / ".mcpsynth"))


def library_dir() -> Path:
    return data_dir() / "library"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "untitled"


def _read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _all_instances() -> list[tuple[Path, dict]]:
    root = data_dir() / "instances"
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            info = _read_json(d / "instance.json")
            if info:
                out.append((d, info))
    return out


def list_instances(include_dead: bool = False) -> list[dict]:
    now = time.time()
    out = []
    for d, info in _all_instances():
        alive = now - info.get("heartbeat_unix", 0) < ALIVE_SECS
        if not alive and not include_dead:
            continue
        out.append({
            "name": info.get("name"),
            "alive": alive,
            "loaded": info.get("loaded", {}).get("name"),
            "test_bin_count": len(info.get("test", [])),
            "unsupported_in_plugin": info.get("unsupported", []),
            "id": info.get("id", d.name),
        })
    return out


def find_instance(name: str) -> Path:
    """Resolve an instance by name (case-insensitive). Prefers alive instances; errors if ambiguous or unknown."""
    now = time.time()
    matches = [(d, i) for d, i in _all_instances() if str(i.get("name", "")).lower() == name.strip().lower()]
    alive = [(d, i) for d, i in matches if now - i.get("heartbeat_unix", 0) < ALIVE_SECS]
    pick = alive or matches
    if not pick:
        names = sorted({i.get("name") for _, i in _all_instances() if now - i.get("heartbeat_unix", 0) < ALIVE_SECS})
        raise ValueError(f"no plugin instance named '{name}'. Running instances: {names or 'none (is the DAW open?)'}")
    if not alive and len(pick) > 1:
        # none running (DAW closed): the old registrations of one name are usually the same instance seen over
        # several sessions; take the one heard from last
        pick = [max(pick, key=lambda t: t[1].get("heartbeat_unix", 0))]
    if len(pick) > 1:
        raise ValueError(f"{len(pick)} instances are named '{name}'; ask the user to rename one in the plugin header")
    return pick[0][0]


def plugin_unsupported(p: Patch) -> list[str]:
    """Patch features the plugin's real-time engine ignores (mirror of Patch::unsupported in rust/core/src/patch.rs).
    Everything is implemented now; kept so future features can be ported incrementally."""
    return []


def send_to_instance(name: str, patches: list, replace: bool = False) -> dict:
    """Validate patches and write them into the instance's test bin, numbered after what's already there."""
    d = find_instance(name)
    test = d / "test"
    test.mkdir(parents=True, exist_ok=True)
    parsed = [Patch.model_validate(p) for p in patches]  # raises on invalid: write nothing
    if replace:
        for f in test.glob("*.json"):
            f.unlink()
    nums = [int(m.group(1)) for f in test.glob("*.json") if (m := re.match(r"(\d+)-", f.name))]
    n = max(nums, default=0)
    files = []
    for p in parsed:
        n += 1
        fname = f"{n:02d}-{_slug(p.name)}.json"
        _write_atomic(test / fname, json.dumps(p.model_dump(by_alias=True, exclude_none=True), indent=2) + "\n")
        files.append(fname)
    info = _read_json(d / "instance.json") or {}
    alive = time.time() - info.get("heartbeat_unix", 0) < ALIVE_SECS
    unsupported = sorted({u for p in parsed for u in plugin_unsupported(p)})
    return {"instance": info.get("name", name), "alive": alive, "written": files,
            "unsupported_in_plugin": unsupported}


def get_instance(name: str, include_patches: bool = True) -> dict:
    """Test bin (in display order, 1-based), loaded preset, its macro knobs (where the user has them now and where the
    preset starts them), rejected presets."""
    d = find_instance(name)
    info = _read_json(d / "instance.json") or {}
    test = []
    for i, f in enumerate(sorted((d / "test").glob("*.json")), start=1):
        p = _read_json(f) or {}
        e = {"index": i, "file": f.name, "name": p.get("name"), "description": p.get("description", "")}
        if include_patches:
            e["patch"] = p
        test.append(e)
    rejected = [(_read_json(f) or {}).get("name", f.stem) for f in sorted((d / "rejected").glob("*.json"))]
    return {
        "name": info.get("name"),
        "alive": time.time() - info.get("heartbeat_unix", 0) < ALIVE_SECS,
        "loaded": info.get("loaded"),
        "macros": info.get("macros", []),
        "unsupported_in_plugin": info.get("unsupported", []),
        "test_bin": test,
        "rejected": rejected,
    }
