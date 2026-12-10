"""Commuted excitation from a multisampled instrument: shape a hammered string's blow per key so each partial
starts at the recording's level.

Blind rounds on the Salamander grand's bass (2026-12-10) traced the synthetic "boom" to the partials' level
pattern: the synth with the recording's partial levels (or the neighbouring note's) sounded like strings, its own
pattern or a random one like a large drum, and no smooth setting (hardness, position, brightness, a low cut)
reached it. The string model already decays and beats acceptably, so only the start levels are taken: the patch
and the instrument are measured at the same keys (each partial's level over WIN after the onset, re the median
partial), and their difference becomes each hammer oscillator's `excitation` table.
"""
import json

import numpy as np

from .engine import SR

FMAX = 8000.0
"""Partials are measured up to here (above, the table's last level holds)."""
WIN = (0.05, 0.3)
"""Seconds after the onset where the partial levels are read (the strike's start, before the strings' decay
splits them)."""
CLIP_DB = 24.0
"""The most a partial is raised or lowered."""
MIN_PARTIALS = 6
"""Keys with fewer measurable partials (the top octaves) get a flat curve: too few to tell a pattern, and a large
boost on a short string's few partials let the hammer run away."""
MAX_POINTS = 96
FLOOR_DB, FLOOR_HZ = 45.0, 4000.0
"""Partials above FLOOR_HZ more than FLOOR_DB under the recording's strongest are left out (the curve runs between
their neighbours). With them, F#5-C6's top partials were cut by up to 24 dB, 6-8 kHz 13 dB under the patch's own:
blind, a melody without them was closer to the recording (though by the numbers they matched it). The floor at
every frequency also dropped the bass's real notches and lost to the table with them (blind, C1-C3)."""
ABOVE_NOISE_DB = 12.0
"""Partials less than this over the recording's noise floor (the median spectrum between them) are left out."""
END_RATIO = 1.25
"""Past the last measured partial the curve goes back to 0 dB (the model's own level) by this ratio of it."""
NFFT = 1 << 17


def partial_levels(x: np.ndarray, f0: float) -> dict:
    """{k: (frequency / f0, level dB)} of a note's partials over WIN: the strongest bin near each harmonic,
    walking up with the string's stretch refitted (f = k g sqrt(1 + B k^2)) as partials are found."""
    m = np.asarray(x, float)
    m = m.mean(0) if m.ndim == 2 else m
    a = np.abs(m)
    if not a.max() > 0:
        return {}
    o = int(np.argmax(a > 0.02 * a.max()))
    seg = m[o + int(WIN[0] * SR):o + int(WIN[1] * SR)]
    if len(seg) < 256:
        return {}
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), NFFT))
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    g, B, got = f0, 0.0, {}
    for k in range(1, 400):
        pred = k * g * np.sqrt(1 + B * k * k)
        if pred > min(FMAX, 0.45 * SR):
            break
        sel = np.where(np.abs(f - pred) < 0.25 * f0)[0]
        if not len(sel):
            continue
        j = sel[np.argmax(S[sel])]
        got[k] = (f[j], S[j])
        if len(got) >= 3:
            kk = np.array(list(got), float)
            ff = np.array([v[0] for v in got.values()])
            sol, *_ = np.linalg.lstsq(np.c_[kk ** 2, kk ** 4], ff ** 2, rcond=None)
            if sol[0] > 0:
                g, B = float(np.sqrt(sol[0])), max(0.0, float(sol[1] / sol[0]))
    lv = {k: (fr / f0, 20 * np.log10(v + 1e-12)) for k, (fr, v) in got.items()}
    if got:
        hi = max(v[0] for v in got.values())
        band = (f > 0.5 * f0) & (f < hi)
        lv["noise"] = (0.0, 20 * np.log10(np.median(S[band]) + 1e-12))
    return lv


def _strip(patch: dict) -> dict:
    p = json.loads(json.dumps(patch))
    for o in p.get("oscillators", []):
        o.pop("excitation", None)
    return p


def _hammers(patch: dict) -> list[int]:
    return [i for i, o in enumerate(patch.get("oscillators", []))
            if o.get("type") == "physical" and o.get("exciter") == "hammer"]


def _render(patch: dict, keys: list[int], vel: float, hold_s: float = 0.6, step: float = 0.8) -> dict:
    from .schema import Note, Patch
    from .studio import _render_fast
    pv = Patch.model_validate(patch)
    L = int(step * SR)
    per = max(1, int(55 // step))
    out = {}
    for b in range(0, len(keys), per):
        ks = keys[b:b + per]
        y = _render_fast(pv, [Note(note=k, start=i * step, dur=hold_s, vel=vel) for i, k in enumerate(ks)], 120.0,
                         None)
        out.update({k: y[:, i * L:(i + 1) * L] for i, k in enumerate(ks)})
    return out


def _partials(x, f0) -> dict:
    lv = partial_levels(x, f0)
    lv.pop("noise", None)
    return lv


def _corr(R: dict, P: dict, K: int = 24) -> float | None:
    """Correlation of the first K partials' levels (dB, floored 50 dB under the strongest)."""
    ks = sorted(set(R) & set(P))[:K]
    if len(ks) < 4:
        return None
    a = np.maximum([R[k][1] for k in ks], max(R[k][1] for k in ks) - 50)
    b = np.maximum([P[k][1] for k in ks], max(P[k][1] for k in ks) - 50)
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def fit(patch: dict, notes: dict[int, np.ndarray], vel: float = 0.6) -> dict:
    """The patch with an excitation table on each hammer oscillator, from recorded notes {key: (2, n)}; a per-key
    report of how well the partial pattern matches the recording before and after (correlation of the levels)."""
    hs = _hammers(patch)
    if not hs:
        raise ValueError("the patch has no hammer oscillator (physical, exciter 'hammer') to shape")
    keys = sorted(notes)
    base = _strip(patch)
    syn = _render(base, keys, vel)
    table, rows = [], []
    for k in keys:
        f0 = 440 * 2 ** ((k - 69) / 12)
        R, P = partial_levels(notes[k], f0), partial_levels(syn[k], f0)
        noise = R.pop("noise", (0, -400))[1]
        P.pop("noise", None)
        top = max(v[1] for v in R.values()) if R else 0.0
        ks = sorted(j for j in set(R) & set(P) if R[j][1] > noise + ABOVE_NOISE_DB
                    and (R[j][0] * f0 < FLOOR_HZ or R[j][1] > top - FLOOR_DB))
        if len(ks) < 2:
            continue
        if len(ks) < MIN_PARTIALS:
            table.append({"key": k, "points": [[1.0, 0.0]]})
            rows.append({"key": k, "partials": 0, "before": _corr(R, P)})
            continue
        d = np.array([R[j][1] - P[j][1] for j in ks])
        # the note's energy kept: the gains' mean, weighted by the patch's partial powers, is 0 dB
        w = 10 ** (np.array([P[j][1] for j in ks]) / 10)
        for _ in range(3):  # (clipping moves the mean: settle it)
            d = np.clip(d - 10 * np.log10(np.sum(w * 10 ** (d / 10)) / np.sum(w)), -CLIP_DB, CLIP_DB)
        pts, last = [], 0.0
        for j, v in zip(ks, d):
            r = round(float(R[j][0]), 4)
            if r > last + 1e-3 and len(pts) < MAX_POINTS:
                pts.append([r, round(float(v), 2)])
                last = r
        pts.append([round(pts[-1][0] * END_RATIO, 4), 0.0])
        table.append({"key": k, "points": pts})
        rows.append({"key": k, "partials": len(pts), "before": _corr(R, P)})
    if not table:
        raise ValueError("no key had partials to compare (are the notes pitched?)")
    out = json.loads(json.dumps(patch))
    for i in hs:
        out["oscillators"][i]["excitation"] = table
    after = _render(out, [r["key"] for r in rows], vel)
    for r in rows:
        f0 = 440 * 2 ** ((r["key"] - 69) / 12)
        r["after"] = _corr(*(_partials(x, f0) for x in (notes[r["key"]], after[r["key"]])))
    return {"patch": out, "keys": rows,
            "notes": [f"excitation set on osc{i + 1}" for i in hs]}
