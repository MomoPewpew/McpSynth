"""High-level operations shared by the CLI and the MCP server."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from pydantic import ValidationError
from scipy.io import wavfile

from . import engine
from .analysis import analyze
from .notes import PREVIEWS, resolve_notes
from .plot import contact_sheet, spectrogram_png
from .schema import Patch, format_validation_error

HOME = Path(os.environ.get("MCPSYNTH_HOME", Path(__file__).resolve().parent.parent))
RENDERS = HOME / "renders"
PRESETS = HOME / "presets"


class PatchError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "untitled"


def parse_patch(data: dict | str | Patch) -> Patch:
    if isinstance(data, Patch):
        return data
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as e:
            raise PatchError([f"invalid JSON: {e}"]) from None
    try:
        return Patch.model_validate(data)
    except ValidationError as e:
        raise PatchError(format_validation_error(e)) from None


def patch_to_dict(p: Patch) -> dict:
    return p.model_dump(by_alias=True, exclude_none=True)


def render_patch(patch, preview: str | None = None, notes: list | None = None, out_dir: Path | None = None,
                 image: bool = True, tempo_bpm: float = 120.0) -> dict:
    """Validate, render, analyze; write WAV (+PNG, +JSON). Returns a result dict."""
    p = parse_patch(patch)
    nts = resolve_notes(preview, notes)
    t0 = time.perf_counter()
    if not 20 <= tempo_bpm <= 300:
        raise ValueError("tempo_bpm must be between 20 and 300")
    audio = engine.render(p, nts, tempo_bpm)
    render_s = time.perf_counter() - t0

    canon = json.dumps({"p": patch_to_dict(p), "n": [n.model_dump() for n in nts], "bpm": tempo_bpm}, sort_keys=True)
    h = hashlib.sha1(canon.encode()).hexdigest()[:8]
    out = Path(out_dir) if out_dir else RENDERS
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{slugify(p.name)}-{preview or 'custom'}-{h}"
    wav = stem.with_suffix(".wav")
    wavfile.write(wav, engine.SR, np.ascontiguousarray(audio.T))

    a = analyze(audio, engine.SR, nts)
    result = {"name": p.name, "wav": str(wav), "render_seconds": round(render_s, 2), "analysis": a}
    if image:
        sub = (f"{a['loudness_lufs']} LUFS · peak {a['peak_dbfs']} dBFS · centroid {a.get('spectral_centroid_hz')} Hz"
               f" · {', '.join(a.get('descriptors', []))}")
        result["png"] = spectrogram_png(audio, engine.SR, str(stem.with_suffix(".png")),
                                        title=f"{p.name}  [{preview or 'custom notes'}]", notes=nts, subtitle=sub)
    stem.with_suffix(".json").write_text(json.dumps({"patch": patch_to_dict(p), "result": result}, indent=2))
    return result


def render_batch(patches: list, preview: str | None = None, notes: list | None = None, tempo_bpm: float = 120.0) -> dict:
    """Render several patches; returns per-patch results (or errors) and one contact-sheet PNG."""
    results, pngs, labels = [], [], []
    for i, pt in enumerate(patches):
        try:
            r = render_patch(pt, preview=preview, notes=notes, tempo_bpm=tempo_bpm)
            results.append(r)
            pngs.append(r["png"])
            labels.append(f"{i + 1}. {r['name']}")
        except (PatchError, ValueError) as e:
            results.append({"index": i, "errors": getattr(e, "errors", [str(e)])})
    sheet = None
    if pngs:
        RENDERS.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha1("|".join(pngs).encode()).hexdigest()[:8]
        sheet = contact_sheet(pngs, labels, str(RENDERS / f"batch-{h}.png"))
    return {"results": results, "contact_sheet": sheet}


def analyze_file(path: str) -> dict:
    sr, data = wavfile.read(path)
    x = data.astype(np.float64)
    if data.dtype.kind == "i":
        x /= np.iinfo(data.dtype).max
    x = x.T if x.ndim == 2 else np.stack([x, x])
    return analyze(x[:2], sr)


def save_preset(patch, name: str | None = None, overwrite: bool = False, folder: str | None = None) -> str:
    """Save into the shared library (~/.mcpsynth/library), which the plugin shows on its left side.
    folder: optional library folder such as "stranger things" or "pads/dark" (created if missing)."""
    from .instances import library_dir

    p = parse_patch(patch)
    if name:
        p = p.model_copy(update={"name": name})
    d = library_dir()
    if folder:
        parts = [s.strip() for s in folder.replace("\\", "/").split("/") if s.strip()]
        if any(s in ("..", ".") or s.startswith(".") for s in parts):
            raise ValueError("folder must be a plain relative path like 'pads' or 'pads/dark'")
        d = d.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{slugify(p.name)}.json"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path.name} already exists in the library; pass overwrite=true or choose another name")
    path.write_text(json.dumps(patch_to_dict(p), indent=2) + "\n")
    return str(path)


def _preset_roots() -> dict[str, Path]:
    from .instances import library_dir

    return {"library": library_dir(), "repo": PRESETS}


def list_presets() -> list[dict]:
    """The user's library (shown in the plugin) plus the repo's example/demo presets."""
    out = []
    for root_name, root in _preset_roots().items():
        files = sorted(root.rglob("*.json"))
        if root_name == "library":  # skip hidden folders such as .trash
            files = [f for f in files if not any(part.startswith(".") for part in f.relative_to(root).parts)]
        for f in files:
            path = f"{root_name}/{f.relative_to(root)}"
            try:
                d = json.loads(f.read_text())
                out.append({"path": path, "name": d.get("name"), "tags": d.get("tags", []),
                            "description": d.get("description", "")})
            except (json.JSONDecodeError, OSError):
                out.append({"path": path, "error": "unreadable"})
    return out


def load_preset(path: str) -> dict:
    root_name, _, rel = path.partition("/")
    roots = _preset_roots()
    if root_name not in roots:
        raise ValueError("path must start with 'library/' or 'repo/' (as list_presets shows it)")
    root = roots[root_name].resolve()
    f = (root / rel).resolve()
    if root not in f.parents:
        raise ValueError("preset path must stay inside its folder")
    if f.suffix != ".json":
        f = f.with_suffix(".json")
    return json.loads(f.read_text())


_PLAYERS = (["pw-play"], ["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"])
_playback: dict = {"cancel": None, "proc": None}


def _player() -> list[str]:
    for cmd in _PLAYERS:
        if shutil.which(cmd[0]):
            return cmd
    raise RuntimeError("no audio player found (tried pw-play, paplay, aplay, ffplay)")


def stop() -> str:
    """Stop the current playlist, if any."""
    cancel, proc = _playback["cancel"], _playback["proc"]
    if cancel is None:
        return "nothing playing"
    cancel.set()
    if proc is not None and proc.poll() is None:
        proc.terminate()
    return "stopped"


def play(paths: str | list[str], gap_s: float = 0.6, wait: bool = False) -> str:
    """Play WAVs one after another (never overlapping). A new call stops the previous playlist.
    wait=False returns immediately (server); wait=True blocks until done (CLI)."""
    import threading

    paths = [paths] if isinstance(paths, str) else list(paths)
    for p in paths:
        if not Path(p).is_file():
            raise FileNotFoundError(f"no such file: {p}")
    cmd = _player()
    stop()
    cancel = threading.Event()
    _playback["cancel"] = cancel

    def run():
        for i, p in enumerate(paths):
            if cancel.is_set():
                break
            proc = subprocess.Popen(cmd + [p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _playback["proc"] = proc
            proc.wait()
            if i < len(paths) - 1 and cancel.wait(gap_s):
                break

    if wait:
        run()
        return "done"
    threading.Thread(target=run, daemon=True).start()
    def dur(p):
        sr, data = wavfile.read(p, mmap=True)
        return len(data) / sr

    total = sum(dur(p) for p in paths)
    order = "; ".join(f"{i + 1}. {Path(p).name}" for i, p in enumerate(paths))
    return f"playing {len(paths)} file(s) with {cmd[0]}, ~{total + gap_s * (len(paths) - 1):.0f} s total: {order}"


def previews() -> dict:
    return {k: v[0] for k, v in PREVIEWS.items()}
