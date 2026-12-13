"""Harmonics from recordings: fit a layer's own settings (and the amp envelope) to the harmonic levels of recorded
notes over time, at several keys.

For layers that make many partials at once (a physical string, a saw through a filter, FM), where match_partials can
only follow the strongest: each note's harmonics (1-16, allowing a stiff string's stretch) are read in four time
windows (strike, early, body, tail), each re the note's strongest harmonic at the strike. The layer's settings are
searched (random draws over their ranges, then a local refinement of the best few) to bring the patch's tables to
the recording's. Ear-tested on the Salamander piano: "best piano tone so far"."""
from __future__ import annotations

import json

import numpy as np
from scipy.optimize import minimize

from .engine import SR

WINDOWS = ((0.0, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.0))
"""Seconds after the onset: the strike, the early drop, the body, the tail."""
HELD_WINDOWS = ((0.15, 0.4), (0.4, 0.7), (0.7, 1.0))
"""For held notes (a bow, a pad, an organ): the sound once it's there. A slow attack has no strike to measure from."""
HARMONICS = 16
FLOOR_DB = 45.0
"""Harmonics further than this under the strongest are left out of the score (noise, masked)."""
CLIP_DB = 30.0
STEP_S = 1.6
HOLD_S = 1.3
CANDIDATES = 3
DISTINCT = 0.3
"""Candidates differ by at least this much in their settings (distance over the 0..1-scaled ranges)."""
EFFORT = {"quick": (40, 1, 60), "normal": (200, 3, 150), "thorough": (400, 4, 250)}
"""random draws, local refinements, evaluations per refinement."""


def table(m: np.ndarray, key: int, held: bool = False) -> np.ndarray:
    """Harmonic levels (dB) of a mono note: WINDOWS x HARMONICS, nan above 16 kHz, re the strongest at the strike.
    held: over HELD_WINDOWS, each harmonic's energy (a vibrato spreads its peak), re the strongest of all."""
    f0 = 440.0 * 2 ** ((key - 69) / 12)
    on = int(np.argmax(np.abs(m) > 0.1 * np.abs(m).max()))
    out = []
    for a, b in HELD_WINDOWS if held else WINDOWS:
        s = m[on + int(a * SR):on + int(b * SR)]
        if len(s) < int(0.02 * SR):
            out.append([np.nan] * HARMONICS)
            continue
        S = np.abs(np.fft.rfft(s * np.hanning(len(s)), 8 * len(s))) ** 2 / len(s)
        f = np.fft.rfftfreq(8 * len(s), 1 / SR)
        row = []
        if held:
            for k in range(1, HARMONICS + 1):
                sel = np.abs(f / (k * f0) - 1) < 0.03
                row.append(10 * np.log10(S[sel].sum() + 1e-20) if sel.any() and k * f0 < 16000 else np.nan)
            out.append(row)
            continue
        for k in range(1, HARMONICS + 1):
            # a stiff string's partials sit sharp of k f0 (more so higher up): look from just under to well over
            sel = (f > k * f0 * 0.985) & (f < k * f0 * (1.03 + 0.0008 * k * k))
            row.append(10 * np.log10(S[sel].max() + 1e-20) if sel.any() and k * f0 < 16000 else np.nan)
        out.append(row)
    T = np.array(out)
    return T - (np.nanmax(T) if held else np.nanmax(T[0]))


def is_held(notes: dict[int, np.ndarray]) -> bool:
    """Whether most of the notes are held (bowed, blown, organ) rather than struck or plucked."""
    from . import audiomatch as am
    h = [not am.analyze_note(am.pick_note(x)[0]).decaying for x in notes.values()]
    return sum(h) * 2 > len(h)


def score_tables(R: dict[int, np.ndarray], T: dict[int, np.ndarray]) -> dict[int, float]:
    """Mean absolute difference (dB, clipped) per key over the harmonics the recording has within FLOOR_DB."""
    out = {}
    for k in R:
        use = np.isfinite(R[k]) & np.isfinite(T[k]) & (R[k] > -FLOOR_DB)
        out[k] = float(np.mean(np.abs(np.clip(R[k] - T[k], -CLIP_DB, CLIP_DB))[use])) if use.any() else 0.0
    return out


def candidates(patch: dict, layer: int) -> list[tuple[tuple, float, float, bool]]:
    """(path, lo, hi, log scale) of the settings that shape a layer's harmonics over time, and the amp envelope."""
    o = patch["oscillators"][layer - 1]
    t = o.get("type")
    i = layer - 1
    out = []
    if t == "physical":
        out += [(("oscillators", i, "hardness"), 0.05, 1.0, False), (("oscillators", i, "brightness"), 0.05, 1.0, False),
                (("oscillators", i, "position"), 0.04, 0.4, False), (("oscillators", i, "decay_s"), 0.3, 30.0, True)]
        if o.get("body", "none") != "none":
            out.append((("oscillators", i, "body_mix"), 0.0, 1.0, False))
    elif t == "fm":
        out += [(("oscillators", i, "index"), 0.0, 10.0, False)]
    elif t == "wavetable":
        out += [(("oscillators", i, "position"), 0.0, 1.0, False)]
    for j, f in enumerate(patch.get("filters", [])):
        if f.get("type", "lowpass") in ("lowpass", "ladder", "bandpass", "highpass"):
            out += [(("filters", j, "cutoff_hz"), 100.0, 18000.0, True), (("filters", j, "resonance"), 0.0, 0.9, False)]
    amp = patch.setdefault("envelopes", {}).setdefault("amp", {})
    amp.setdefault("decay_s", 0.5)
    amp.setdefault("sustain", 1.0)
    out += [(("envelopes", "amp", "decay_s"), 0.05, 6.0, True), (("envelopes", "amp", "sustain"), 0.05, 1.0, False)]
    return out


def _get(p, path):
    for x in path:
        p = p[x]
    return p


def _put(p, path, v):
    for x in path[:-1]:
        p = p[x]
    p[path[-1]] = v


def _to_u(p, params):
    u = []
    for path, lo, hi, lg in params:
        v = float(np.clip(_get(p, path), lo, hi))
        u.append(np.log(v / lo) / np.log(hi / lo) if lg else (v - lo) / (hi - lo))
    return np.array(u)


def _from_u(base, params, u):
    p = json.loads(json.dumps(base))
    for (path, lo, hi, lg), x in zip(params, u):
        x = float(np.clip(x, 0.0, 1.0))
        _put(p, path, round(lo * (hi / lo) ** x if lg else lo + x * (hi - lo), 4))
    return p


def _strip_random(patch: dict) -> dict:
    p = json.loads(json.dumps(patch))
    p["modulation"] = [m for m in p.get("modulation", []) if not str(m.get("source", "")).startswith("note_random")]
    return p


def render_tables(patch: dict, keys: list[int], vel: float, held: bool = False) -> dict[int, np.ndarray]:
    from .schema import Note, Patch
    from .studio import _render_fast
    pv = Patch.model_validate(_strip_random(patch))
    per = max(1, int(55 // STEP_S))
    out = {}
    L = int(STEP_S * SR)
    for b in range(0, len(keys), per):
        ks = keys[b:b + per]
        y = _render_fast(pv, [Note(note=k, start=i * STEP_S, dur=HOLD_S, vel=vel) for i, k in enumerate(ks)],
                         120.0, None).mean(0)
        out.update({k: table(y[i * L:(i + 1) * L], k, held) for i, k in enumerate(ks)})
    return out


def pick_keys(notes: dict[int, np.ndarray], n: int = 5) -> list[int]:
    """n keys spread over the middle 70% of the sampled range: the extremes (a piano's wound bass, its top
    octave with a few harmonics) would pull the fit toward odd settings."""
    ks = sorted(notes)
    if len(ks) <= n:
        return ks
    return sorted({ks[int(round(i))] for i in np.linspace(0.15 * (len(ks) - 1), 0.85 * (len(ks) - 1), n)})


def fit(patch: dict, notes: dict[int, np.ndarray], layer: int = 1, vel: float = 0.8, effort: str = "normal",
        seed: int = 0, n_candidates: int = CANDIDATES) -> dict:
    """Fit layer `layer`'s settings and the amp envelope so the patch's harmonic tables match the recorded notes'
    (key -> stereo note at the engine rate). Returns the best patch, the settings before/after, the score per key,
    and up to n_candidates clearly different good candidates: the score misjudges by ear, so play them."""
    if not 1 <= layer <= len(patch.get("oscillators", [])):
        raise ValueError(f"layer {layer}: the patch has {len(patch.get('oscillators', []))} oscillators")
    if patch["oscillators"][layer - 1].get("exciter") == "friction":
        raise ValueError(f"layer {layer} is a bow: its settings can't make a recording's harmonics. Use "
                         "match_excitation (a tone curve per key), or match_audio for a first patch")
    keys = sorted(notes)
    held = is_held(notes)
    R = {k: table(notes[k].mean(0), k, held) for k in keys}
    base = json.loads(json.dumps(patch))
    params = candidates(base, layer)
    n_rand, n_ref, n_eval = EFFORT.get(effort, EFFORT["normal"])

    seen = []  # (score, u) of every setting tried

    def score_u(u):
        s = float(np.mean(list(score_tables(R, render_tables(_from_u(base, params, u), keys, vel, held)).values())))
        seen.append((s, np.clip(np.asarray(u, float), 0, 1)))
        return s

    u0 = _to_u(base, params)
    s0 = score_u(u0)
    best = [s0, u0.copy()]
    rng = np.random.default_rng(seed)
    draws = [u0] + list(rng.uniform(0, 1, (n_rand, len(params))))
    scores = []
    for u in draws:
        s = score_u(u)
        scores.append(s)
        if s < best[0]:
            best[:] = [s, u.copy()]
    for i in np.argsort(scores)[:n_ref]:
        start = draws[i]

        def f(u):
            if (u < -0.02).any() or (u > 1.02).any():
                return 1e3
            s = score_u(u)
            if s < best[0]:
                best[:] = [s, u.copy()]
            return s
        simplex = np.clip(start + 0.08 * np.vstack([np.zeros(len(params)), np.eye(len(params))]), 0, 1)
        minimize(f, start, method="Nelder-Mead", options={"maxfev": n_eval, "initial_simplex": simplex})
    out = _from_u(base, params, best[1]) if best[0] < s0 else base

    def name(path):
        return ("amp_env." if path[0] == "envelopes" else
                f"filter{path[1] + 1}." if path[0] == "filters" else f"osc{path[1] + 1}.") + path[-1]

    before = {name(pth): _get(base, pth) for pth, *_ in params}
    after = {name(pth): _get(out, pth) for pth, *_ in params}
    # clearly different good settings, best first (the first is the returned patch unless the start was best)
    picks = []
    for s, u in sorted(seen, key=lambda t: t[0]):
        if s >= s0 and picks:
            break
        if all(np.linalg.norm(u - v) / np.sqrt(len(params)) >= DISTINCT for _, v in picks):
            picks.append((s, u))
        if len(picks) >= n_candidates:
            break
    cands = []
    for s, u in picks:
        cp = _from_u(base, params, u)
        cands.append({"score": round(s, 2), "settings": {name(pth): _get(cp, pth) for pth, *_ in params},
                      "patch": cp})
    per_before = score_tables(R, render_tables(base, keys, vel, held))
    per_after = score_tables(R, render_tables(out, keys, vel, held))
    return {"patch": out, "report": {
        "keys": keys, "held": held, "settings_before": before, "settings_after": after,
        "changed": {k: v for k, v in after.items() if v != before[k]},
        "score_before": round(float(np.mean(list(per_before.values()))), 2),
        "score_after": round(float(np.mean(list(per_after.values()))), 2),
        "per_key": {int(k): [round(per_before[k], 2), round(per_after[k], 2)] for k in keys},
        "candidates": cands,
        "score": "mean |dB| difference of the harmonic levels over the note's windows (strike to tail; a held note's: 0.15-1 s); listen: it misjudges by ear"}}
