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
                 image: bool = True) -> dict:
    """Validate, render, analyze; write WAV (+PNG, +JSON). Returns a result dict."""
    p = parse_patch(patch)
    nts = resolve_notes(preview, notes)
    t0 = time.perf_counter()
    audio = engine.render(p, nts)
    render_s = time.perf_counter() - t0

    canon = json.dumps({"p": patch_to_dict(p), "n": [n.model_dump() for n in nts]}, sort_keys=True)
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


def render_batch(patches: list, preview: str | None = None, notes: list | None = None) -> dict:
    """Render several patches; returns per-patch results (or errors) and one contact-sheet PNG."""
    results, pngs, labels = [], [], []
    for i, pt in enumerate(patches):
        try:
            r = render_patch(pt, preview=preview, notes=notes)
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


def save_preset(patch, name: str | None = None, folder: str | None = None, overwrite: bool = False) -> str:
    p = parse_patch(patch)
    if name:
        p = p.model_copy(update={"name": name})
    d = PRESETS / folder if folder else PRESETS
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{slugify(p.name)}.json"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=true or choose another name")
    path.write_text(json.dumps(patch_to_dict(p), indent=2) + "\n")
    return str(path)


def list_presets() -> list[dict]:
    out = []
    for f in sorted(PRESETS.rglob("*.json")):
        try:
            d = json.loads(f.read_text())
            out.append({"path": str(f.relative_to(PRESETS)), "name": d.get("name"), "tags": d.get("tags", []),
                        "description": d.get("description", "")})
        except (json.JSONDecodeError, OSError):
            out.append({"path": str(f.relative_to(PRESETS)), "error": "unreadable"})
    return out


def load_preset(path: str) -> dict:
    f = (PRESETS / path).resolve()
    if PRESETS.resolve() not in f.parents:
        raise ValueError("preset path must be inside the presets folder")
    if f.suffix != ".json":
        f = f.with_suffix(".json")
    return json.loads(f.read_text())


def play(path: str) -> str:
    for cmd in (["pw-play"], ["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
        if shutil.which(cmd[0]):
            subprocess.Popen(cmd + [path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"playing with {cmd[0]}"
    raise RuntimeError("no audio player found (tried pw-play, paplay, aplay, ffplay)")


def previews() -> dict:
    return {k: v[0] for k, v in PREVIEWS.items()}
