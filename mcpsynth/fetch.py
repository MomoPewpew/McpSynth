"""Rebuild recipes: how a sampler preset brings its samples to another computer without re-hosting them.

A sampler oscillator's `source` names the pack's own download (its publisher's URL), the .sfz inside it and the
import settings. Importing is deterministic (samples are named by content hash, instruments by their zone map), so
the same pack imported with the same settings gives the same instrument id: fetch_patch downloads the pack, imports
it and checks the id. Nothing is re-hosted, so the pack's license travels with it from its source.

Downloads keep to http(s), stop at MAX_DOWNLOAD bytes, and extract (zip, tar, and 7z when 7-Zip is installed) with every path kept inside the
download folder; the files are only ever parsed as SFZ and audio, never run.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from . import samples, sfz
from .schema import GranularOsc, Patch, SamplerOsc

MAX_DOWNLOAD = 8 << 30
"""Bytes a pack download may be (the biggest multi-layer pianos are a few GB)."""


def download_dir() -> Path:
    return Path(os.environ.get("MCPSYNTH_DATA", Path.home() / ".mcpsynth")) / "downloads"


def source_template(sfz_path, max_layers, max_seconds, keys, url: str | None = None, cc: dict | None = None) -> dict:
    """The `source` an import_sfz result suggests (the url is the pack's download; the sfz path keeps its last two
    parts, which find it again inside the download)."""
    parts = Path(sfz_path).parts
    out = {"sfz": "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1], "max_layers": max_layers}
    if max_seconds is not None:
        out["max_seconds"] = max_seconds
    if tuple(keys) != (0, 127):
        out["lowest_key"], out["highest_key"] = int(keys[0]), int(keys[1])
    if cc:
        out["cc"] = {str(k): float(v) for k, v in cc.items()}
    if url:
        out["url"] = url
    return out


def _download(url: str, dest: Path) -> None:
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError(f"{url}: only http(s) downloads")
    req = urllib.request.Request(url, headers={"User-Agent": "McpSynth"})
    tmp = dest.with_suffix(".part")
    n = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:  # noqa: S310 (scheme checked)
        while chunk := r.read(1 << 20):
            n += len(chunk)
            if n > MAX_DOWNLOAD:
                raise ValueError(f"{url}: bigger than {MAX_DOWNLOAD >> 30} GB")
            f.write(chunk)
    os.replace(tmp, dest)


def _inside(root: Path, name: str) -> Path:
    p = (root / name).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(f"archive entry {name!r} points outside the download folder")
    return p


def _extract(archive: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                dst = _inside(out, info.filename)
                if info.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
        return
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            members = []
            for m in t.getmembers():
                _inside(out, m.name)
                if m.isfile() or m.isdir():  # no links or devices
                    members.append(m)
            try:
                t.extractall(out, members=members, filter="data")
            except TypeError:  # Python before 3.11.4: the paths are checked above
                t.extractall(out, members=members)
        return
    with open(archive, "rb") as f:
        magic = f.read(6)
    tool = shutil.which("7z") or shutil.which("7za") or shutil.which("7zr")
    if magic == b"7z\xbc\xaf\x27\x1c" and tool:
        # 7z through the system's 7-Zip: every path checked before extracting, links dropped after
        listing = subprocess.run([tool, "l", "-slt", "-ba", str(archive)], capture_output=True, text=True, check=True)
        for line in listing.stdout.splitlines():
            if line.startswith("Path = "):
                _inside(out, line[7:])
        subprocess.run([tool, "x", "-y", f"-o{out}", str(archive)], capture_output=True, check=True)
        for q in list(out.rglob("*")):
            if q.is_symlink():
                q.unlink()
        return
    if magic == b"7z\xbc\xaf\x27\x1c":
        raise ValueError(f"{archive.name}: a 7z archive; install 7-Zip (the 7z command) to fetch it")
    raise ValueError(f"{archive.name}: not a zip, tar or 7z archive (rar packs: download and extract them yourself, "
                     f"then import the .sfz with import_sfz)")


def _find_sfz(root: Path, rel: str) -> Path:
    rel = rel.replace("\\", "/").strip("/")
    found = sorted(root.rglob("*.sfz"), key=lambda p: len(p.parts))
    for p in found:
        if p.as_posix().endswith("/" + rel):
            return p
    base = rel.split("/")[-1]
    for p in found:
        if p.name == base:
            return p
    raise ValueError(f"no {rel} in the download (it has: {', '.join(p.name for p in found[:8]) or 'no .sfz files'})")


def fetch_source(src: dict, expected: str | None = None) -> dict:
    """Download (once; kept extracted under download_dir) and import one source. Returns {"instrument", "matches"
    (the id equals `expected`), "zones", "notes"}."""
    url = src["url"]
    d = download_dir() / hashlib.sha256(url.encode()).hexdigest()[:16]
    x = d / "x"
    if not (d / "done").exists():
        d.mkdir(parents=True, exist_ok=True)
        archive = d / "archive"
        _download(url, archive)
        if x.exists():
            shutil.rmtree(x)
        _extract(archive, x)
        archive.unlink()
        (d / "done").write_text(url)
    path = _find_sfz(x, src["sfz"])
    r = sfz.import_sfz(path, max_layers=src.get("max_layers", 4), max_seconds=src.get("max_seconds"),
                       keys=(src.get("lowest_key", 0), src.get("highest_key", 127)), cc=src.get("cc"))
    return {"instrument": r["instrument"], "matches": expected is None or r["instrument"] == expected,
            "zones": r["zones"], "memory_mb": r["memory_mb"], "notes": r["notes"]}


def _instrument_present(inst: str) -> bool:
    return (samples.sample_dir() / f"{inst}.json").is_file()


def fetch_patch(patch: dict) -> dict:
    """Bring in every sampler instrument the patch needs that isn't in the store, from its source. Returns
    {"oscillators": [{"osc", "status", ...}], "patch": the patch (instrument ids updated where a rebuild gave a
    different one)}."""
    p = Patch.model_validate(patch)
    out = []
    new = dict(patch)
    new["oscillators"] = [dict(o) for o in patch.get("oscillators", [])]
    for oi, osc in enumerate(p.oscillators):
        if not isinstance(osc, SamplerOsc) or not osc.instrument:
            continue
        row = {"osc": oi + 1, "instrument": osc.instrument}
        if _instrument_present(osc.instrument):
            row["status"] = "present"
        elif osc.source is None:
            row["status"] = "missing, and the preset has no source to rebuild it from"
        else:
            try:
                r = fetch_source(osc.source.model_dump(exclude_none=True), osc.instrument)
            except Exception as e:  # network, archive, SFZ
                row.update(status="failed", error=str(e))
            else:
                row.update(status="fetched" if r["matches"] else "fetched, but the pack changed: new instrument id",
                           memory_mb=r["memory_mb"])
                if not r["matches"]:
                    row["new_instrument"] = r["instrument"]
                    new["oscillators"][oi]["instrument"] = r["instrument"]
        out.append(row)
    return {"oscillators": out, "patch": new}


def share_problems(p: Patch) -> list[str]:
    """Why a patch can't go to the community library as it is: samples that would not travel with it."""
    errs = []
    for oi, osc in enumerate(p.oscillators):
        where = f"osc{oi + 1}"
        if isinstance(osc, SamplerOsc):
            if osc.zones is not None:
                errs.append(f"{where} plays samples from your store directly (zones): other people won't have them; "
                            f"only SFZ instruments with a source (where to download the pack) can be shared")
            elif osc.source is None:
                errs.append(f"{where}: instrument {osc.instrument} has no source (the pack's download URL and .sfz), "
                            f"so other people couldn't get its samples")
        if isinstance(osc, GranularOsc) and (osc.sample or osc.input_preview):
            errs.append(f"{where} reads a sample from your store (sample / input_preview), which other people won't "
                        f"have: remove it (input_preview only matters for offline previews) or use a table")
        if isinstance(osc, GranularOsc) and osc.source is not None:
            errs += [f"{where}.source: {e}" for e in share_problems(osc.source.patch)]
    return errs
