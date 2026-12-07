"""SFZ import: turn an SFZ instrument into sampler zones, copying its samples into the sample store.

Read: <control> (default_path, note_offset, octave_offset, set_ccN), <global>, <master>, <group>, <region> with
inheritance; #define and #include. Mapped opcodes: sample, key, lokey, hikey, pitch_keycenter, lovel, hivel, tune,
transpose, volume, pan, offset, loop_mode, loop_start/loopstart, loop_end/loopend, pitch_keytrack, lorand, hirand,
seq_length, seq_position, trigger (attack, first, legato; release and release_key become release zones), rt_decay,
and locc/hicc conditions (evaluated at the instrument's default controller values).
Skipped with a note: regions started by controllers (on_locc..),
and every other opcode (envelopes, filters, effects: the patch does those).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import samples

NOTE_NAMES = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


def note_value(v: str) -> int | None:
    """An SFZ key: a number or a name like c4, c#4, db4 (c4 = 60)."""
    v = v.strip().lower()
    try:
        return int(float(v))
    except ValueError:
        pass
    m = re.fullmatch(r"([a-g])([#b]?)(-?\d+)", v)
    if not m:
        return None
    k = NOTE_NAMES[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]
    return k + 12 * (int(m.group(3)) + 1)


def _preprocess(path: Path, defines: dict, depth: int = 0) -> str:
    if depth > 8:
        raise ValueError("SFZ #include nesting too deep")
    text = path.read_text(errors="replace")
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    out = []
    for line in text.splitlines():
        line = re.sub(r"(^|\s)//.*$", "", line)
        m = re.match(r'\s*#define\s+(\$\w+)\s+(.*?)\s*$', line)
        if m:
            defines[m.group(1)] = m.group(2)
            continue
        m = re.match(r'\s*#include\s+"(.*?)"', line)
        if m:
            out.append(_preprocess(path.parent / m.group(1).replace("\\", "/"), defines, depth + 1))
            continue
        for k in sorted(defines, key=len, reverse=True):
            line = line.replace(k, defines[k])
        out.append(line)
    return "\n".join(out)


def parse(path) -> tuple[list[dict], dict]:
    """(regions as flat opcode dicts with inheritance applied, control opcodes)."""
    path = Path(path)
    text = _preprocess(path, {})
    control: dict = {}
    levels = {"global": {}, "master": {}, "group": {}}
    regions: list[dict] = []
    parts = re.split(r"<(\w+)>", text)
    for i in range(1, len(parts), 2):
        header, body = parts[i].lower(), parts[i + 1]
        ops = {}
        ms = list(re.finditer(r"([A-Za-z0-9_]+)=", body))
        for j, m in enumerate(ms):
            end = ms[j + 1].start() if j + 1 < len(ms) else len(body)
            val = body[m.end():end].strip()
            if m.group(1) != "sample" and not m.group(1).lower().startswith("label_"):
                val = val.split()[0] if val.split() else ""
            ops[m.group(1).lower()] = val
        if header == "control":
            control.update(ops)
        elif header == "global":
            levels = {"global": ops, "master": {}, "group": {}}
        elif header == "master":
            levels["master"], levels["group"] = ops, {}
        elif header == "group":
            levels["group"] = ops
        elif header == "region":
            regions.append({**levels["global"], **levels["master"], **levels["group"], **ops})
    return regions, control


def _f(r: dict, *keys, default=0.0) -> float:
    for k in keys:
        if k in r:
            try:
                return float(r[k])
            except ValueError:
                pass
    return default


def import_sfz(path, max_layers: int | None = 4, max_seconds: float | None = None, keys: tuple[int, int] = (0, 127),
               cc: dict | None = None) -> dict:
    """Import an SFZ instrument. max_layers: keep at most this many velocity layers (evenly chosen, ranges widened
    to cover the gaps); max_seconds: trim samples (with a fade) to save memory; cc: controller values that override
    the instrument's defaults (set_ccN) for its locc/hicc conditions, e.g. {20: 127} to switch on an option the SFZ
    labels on CC20 ("controls" in the result lists the labels). Returns {"instrument": id,
    "zones": count, "samples": count, "memory_mb", "notes": [...], "hints": {...}}."""
    path = Path(path)
    regions, control = parse(path)
    notes: list[str] = []
    base = path.parent / control.get("default_path", "").replace("\\", "/")
    note_offset = int(_f(control, "note_offset")) + 12 * int(_f(control, "octave_offset"))
    labels = {int(k[8:]): v for k, v in control.items() if k.startswith("label_cc") and k[8:].isdigit()}
    cc_values = {int(k[6:]): float(v) for k, v in control.items() if k.startswith("set_cc") and k[6:].isdigit()}
    cc_values.update({int(k): float(v) for k, v in (cc or {}).items()})
    cc = cc_values
    skipped = Counter()
    keep = []
    for r in regions:
        if "sample" not in r:
            skipped["no sample"] += 1
            continue
        trig = r.get("trigger", "attack")
        if trig not in ("attack", "first", "legato", "release", "release_key"):
            skipped[f"trigger={trig}"] += 1
            continue
        r["_rel"] = trig in ("release", "release_key")
        if any(k.startswith("on_locc") or k.startswith("on_hicc") for k in r):
            skipped["started by a controller"] += 1
            continue
        ok = True
        for k, v in r.items():
            m = re.fullmatch(r"(lo|hi)cc(\d+)", k)
            if m:
                val = cc.get(int(m.group(2)), 0.0)
                lim = float(v)
                if (m.group(1) == "lo" and val < lim) or (m.group(1) == "hi" and val > lim):
                    ok = False
        if not ok:
            skipped["off at the default controller values"] += 1
            continue
        if "key" in r:
            k = note_value(r["key"])
            r.setdefault("lokey", str(k))
            r.setdefault("hikey", str(k))
            r.setdefault("pitch_keycenter", str(k))
        lo = note_value(r.get("lokey", "0"))
        hi = note_value(r.get("hikey", "127"))
        if lo is None or hi is None or hi < 0 or lo > 127:
            skipped["no key range"] += 1
            continue
        lo, hi = max(lo + note_offset, keys[0]), min(hi + note_offset, keys[1])
        if lo > hi:
            continue
        r["_lo"], r["_hi"] = lo, hi
        r["_lv"], r["_hv"] = int(_f(r, "lovel", default=1)), int(_f(r, "hivel", default=127))
        keep.append(r)
    for why, n in skipped.items():
        notes.append(f"skipped {n} regions ({why})")

    # velocity layers: keep max_layers of them, widened so every velocity still lands on one
    # (release regions keep their own ranges)
    layers = sorted({(r["_lv"], r["_hv"]) for r in keep if not r["_rel"]})
    if max_layers and len(layers) > max_layers:
        chosen = [layers[int(round(i))] for i in np.linspace(0, len(layers) - 1, max_layers)]
        remap = {}
        prev_hi = 0
        for k, (lv, hv) in enumerate(chosen):
            remap[(lv, hv)] = (prev_hi + 1, 127 if k == len(chosen) - 1 else hv)
            prev_hi = hv
        keep = [r for r in keep if r["_rel"] or (r["_lv"], r["_hv"]) in remap]
        for r in keep:
            if not r["_rel"]:
                r["_lv"], r["_hv"] = remap[(r["_lv"], r["_hv"])]
        notes.append(f"kept {max_layers} of {len(layers)} velocity layers (max_layers)")

    zones = []
    hashes: dict[str, tuple] = {}
    mem = 0
    missing = []
    for r in keep:
        f = (base / r["sample"].replace("\\", "/")).resolve()
        key = str(f)
        if key not in hashes:
            if not f.is_file():
                missing.append(r["sample"])
                hashes[key] = None
                continue
            h, w = samples.import_file(f, max_seconds=max_seconds)
            hashes[key] = (h, w)
            mem += w.data.size * 4
        if hashes[key] is None:
            continue
        h, w = hashes[key]
        frames = w.data.shape[1]
        mode = r.get("loop_mode", "")
        ls = _f(r, "loop_start", "loopstart", default=-1)
        le = _f(r, "loop_end", "loopend", default=-1)
        if ls < 0 and w.loops:
            ls, le = w.loops[0][0], w.loops[0][1] - 1
            mode = mode or "loop_continuous"
        loop = {"loop_continuous": "forward", "loop_sustain": "sustain"}.get(mode, "none")
        z = {"sample": h, "root": float(note_value(r.get("pitch_keycenter", "60")) or 60) + note_offset,
             "lo_key": r["_lo"], "hi_key": r["_hi"],
             "lo_vel": 0.0 if r["_lv"] <= 1 else round((r["_lv"] - 0.5) / 127, 6),
             "hi_vel": 1.0 if r["_hv"] >= 127 else round((r["_hv"] + 0.5) / 127, 6),
             "tune_cents": _f(r, "tune") + 100 * _f(r, "transpose"), "gain_db": _f(r, "volume"),
             "pan": max(-1.0, min(1.0, _f(r, "pan") / 100)),
             "keytrack": max(0.0, min(2.0, _f(r, "pitch_keytrack", default=100) / 100)),
             "offset": int(min(_f(r, "offset"), frames - 1))}
        if loop != "none" and 0 <= ls < le:
            z.update(loop=loop, loop_start=int(ls), loop_end=int(le) + 1)
        if "lorand" in r or "hirand" in r:
            z.update(rand_lo=_f(r, "lorand"), rand_hi=_f(r, "hirand", default=1.0))
        if r["_rel"]:
            z.update(trigger="release", rt_decay=max(0.0, min(200.0, _f(r, "rt_decay"))))
            z.pop("loop", None)
        if "seq_length" in r:
            z.update(seq_length=max(1, int(_f(r, "seq_length", default=1))),
                     seq_position=max(1, int(_f(r, "seq_position", default=1))))
            z["seq_position"] = min(z["seq_position"], z["seq_length"])
        zones.append({k: v for k, v in z.items() if v != _DEFAULTS.get(k)})
    if missing:
        notes.append(f"{len(missing)} sample files not found, e.g. {missing[0]}")
    if any(z.get("trigger") == "release" for z in zones):
        notes.append(f"{sum(z.get('trigger') == 'release' for z in zones)} release zones: they play at key-up")
    if not zones:
        raise ValueError("no playable regions in " + path.name + ("; " + "; ".join(notes) if notes else ""))
    if any(r.get("loop_mode") == "one_shot" for r in keep):
        notes.append("one_shot regions play until the amp envelope's release ends them: give the patch a long "
                     "release (or sustain 1 and a long release) so they ring out")
    hints = {}
    if "ampeg_release" in (regions[0] if regions else {}):
        hints["amp_release_s"] = _f(regions[0], "ampeg_release")
    if "amp_veltrack" in (regions[0] if regions else {}):
        hints["amp_veltrack"] = _f(regions[0], "amp_veltrack") / 100
    inst = samples.store_zones(zones)
    return {"instrument": inst, "zones": len(zones), "samples": len({v[0] for v in hashes.values() if v}),
            "controls": {str(k): {"label": v, "value": cc.get(k, 0.0)} for k, v in sorted(labels.items())},
            "memory_mb": round(mem / 2 ** 20, 1), "keys": [min(z.get("lo_key", 0) for z in zones),
                                                          max(z.get("hi_key", 127) for z in zones)],
            "notes": notes, "hints": hints}


_DEFAULTS = {"tune_cents": 0.0, "gain_db": 0.0, "pan": 0.0, "keytrack": 1.0, "offset": 0, "lo_key": 0, "hi_key": 127,
             "lo_vel": 0.0, "hi_vel": 1.0}
