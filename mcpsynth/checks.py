"""Checks a patch should pass before a user plays it: every macro audibly changes the sound, and the loudest
playing doesn't clip (nor is the patch far too quiet). Warnings, not errors: tools attach them to their results.

Both came from a DAW test: a fit had pushed the piano's hammer hardness to its maximum, so its Hammer knob did
nothing; and loudness-matched demos had hidden that Matched Glass peaked at four times full scale."""
from __future__ import annotations

import json
import math

import numpy as np

from .engine import SR

BANDS = np.geomspace(50.0, 16000.0, 13)
WINDOWS = ((0.0, 0.2), (0.2, 0.8), (0.8, 2.0))
"""Seconds from the note-on: strike, body, release tail (the note is let go at 0.6 s)."""
MACRO_MIN_DB = 1.5
"""A macro whose ends differ by less than this in every band and window is reported as doing (almost) nothing."""
PEAK_MAX = 0.98
QUIET_LUFS = -32.0


def _render(patch: dict, notes, seconds: float) -> np.ndarray:
    from .schema import Note, Patch
    from .studio import _render_fast
    y = _render_fast(Patch.model_validate(patch), [Note(**n) for n in notes], 120.0, None)
    return y[:, :int(seconds * SR)]


def _bands(y: np.ndarray) -> np.ndarray:
    m = y.mean(0)
    out = []
    for a, b in WINDOWS:
        s = m[int(a * SR):int(b * SR)]
        if len(s) < 256:
            out.append(np.full(len(BANDS) - 1, -200.0))
            continue
        S = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2 / len(s)
        f = np.fft.rfftfreq(len(s), 1 / SR)
        out.append([10 * math.log10(float(S[(f >= lo) & (f < hi)].sum()) + 1e-20) for lo, hi in zip(BANDS, BANDS[1:])])
    return np.array(out)


def _uses_input(patch: dict) -> bool:
    return any(o.get("live_input") for o in patch.get("oscillators", []))


def macro_reach(patch: dict) -> list[str]:
    """Macros whose two ends (0 and 1) sound about the same on a C4 at a usual velocity (0.7): they'd do nothing
    where the user plays. (A macro that works only on soft notes is reported too: that's where a saturated target
    still has room.)"""
    out = []
    macros = patch.get("macros", [])
    mods = patch.get("modulation", [])
    for i, mc in enumerate(macros, 1):
        routes = [m for m in mods if f"macro{i}" in (m.get("source"), m.get("via"))]
        if not routes:
            out.append(f"macro {i} ({mc.get('name', '')}) has no routes")
            continue
        if _uses_input(patch) and all(".freeze" in m.get("target", "") or ".position" in m.get("target", "")
                                      for m in routes):
            continue  # reads the live input: offline renders can't hear it
        diff = {}
        for vel in (0.7, 0.3):
            ends = []
            for v in (0.0, 1.0):
                p = json.loads(json.dumps(patch))
                p["macros"][i - 1]["value"] = v
                ends.append(_bands(_render(p, [{"note": 60, "start": 0.0, "dur": 0.6, "vel": vel}], 2.0)))
            a, b = ends
            top = max(a.max(), b.max())
            use = (a > top - 50) | (b > top - 50)
            diff[vel] = float(np.abs(a - b)[use].max()) if use.any() else 0.0
            if vel == 0.7 and diff[vel] >= MACRO_MIN_DB:
                break
        if diff[0.7] < MACRO_MIN_DB:
            soft = (f"; on soft notes (velocity 0.3) it moves {diff[0.3]:.1f} dB, so a target is saturated at usual "
                    "velocities" if diff.get(0.3, 0.0) >= MACRO_MIN_DB else "")
            out.append(f"macro {i} ({mc.get('name', '')}) barely changes the sound ({diff[0.7]:.1f} dB at most between "
                       f"0 and 1 at velocity 0.7{soft}): its targets are probably at the end of their range (a fit "
                       "may have moved a base value there) or its amounts are tiny; move the base value so the macro "
                       "has room, keeping the sound at its default")
    return out


def _peak(patch: dict) -> float:
    chord = [{"note": k, "start": 0.0, "dur": 1.5, "vel": 1.0} for k in (48, 55, 60, 64, 67)]
    reps = [{"note": 60, "start": 0.4 * i, "dur": 0.35, "vel": 1.0} for i in range(16)]
    return max(float(np.abs(_render(patch, chord, 3.0)).max()), float(np.abs(_render(patch, reps, 7.0)).max()))


def levels(patch: dict) -> list[str]:
    """Clipping at the loudest playing (a full-velocity chord, and 16 repeated full-velocity notes so random ranges
    reach their extremes), with the macros where they're saved, all at 0 and all at 1; and patches far too quiet at
    a mid velocity (saved macros)."""
    out = []
    peak = _peak(patch)
    worst, where = peak, ""
    if patch.get("macros"):
        for v in (0.0, 1.0):
            p = json.loads(json.dumps(patch))
            for mc in p["macros"]:
                mc["value"] = v
            pk = _peak(p)
            if pk > worst:
                worst, where = pk, f" with every macro at {v:g}"
    if worst > PEAK_MAX:
        db = 20 * math.log10(worst / 0.9)
        out.append(f"clips: peaks at {worst:.2f} ({20 * math.log10(worst):+.1f} dBFS) on a full-velocity chord or "
                   f"repeated notes{where}; lower master.level_db by about {db:.1f} dB (loudness-matched previews "
                   "hide this)")
    from .analysis import loudness_lufs
    lufs = loudness_lufs(_render(patch, [{"note": 60, "start": 0.0, "dur": 1.5, "vel": 0.8}], 2.5), SR)
    room = 20 * math.log10(0.9 / max(worst, 1e-9))
    if lufs < QUIET_LUFS and worst <= PEAK_MAX and room >= 3.0:
        out.append(f"quiet: a C4 at velocity 0.8 is {lufs:.0f} LUFS; master.level_db can rise by up to {room:.1f} dB "
                   "before the loudest playing clips")
    return out


def check(patch: dict) -> list[str]:
    """All the checks; [] when the patch passes."""
    try:
        return macro_reach(patch) + levels(patch)
    except Exception as e:  # a check must never break the tool it rides on
        return [f"checks could not run: {e}"]
