"""Partials from recordings: tune, level and fade a patch's layers to the partials of recorded hits of one note.

The recording's partials (the strongest peaks of its hits' spectrum) are tracked over time: frequency, level re the
strongest partial, and fade (dB per second). The patch is tracked the same way, each of its partials is traced to
the layer that makes it (by rendering each layer alone), and that layer is retuned, re-levelled and its decay set,
a few passes until they agree. A recorded partial the patch lacks gets a sine layer in a free oscillator slot.
Random ranges are measured without their per-note randoms (they stay in the patch)."""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.signal import find_peaks

from .engine import SR
from . import roundrobin as rr

FRAMES = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2)
"""Times (s after the onset) at which each partial's level is read, each over FRAME_S."""
FRAME_S = 0.06
MAX_PARTIALS = 8
FLOOR_DB = 45.0
"""Partials more than this far under the strongest (at the start) are left out."""
MATCH_CENTS = 60.0
"""A patch partial this close to a recorded one is taken as the same partial."""
TRACK_CENTS = 25.0
HOLD_S = 1.5
GAP_S = 3.0
SHAPE_EVALS = 300
"""Renders per layer when a layer making several recorded partials has its settings searched (shape): ~7 s for a
physical string; on a known string 300 recovered the settings exactly, 60 got halfway."""
SHAPE_CLIP_DB = 30.0
SHAPE_DRAWS = 40
"""Random settings tried first: the best one, if it beats the layer's own, starts a second local search (the
better end wins). On the Salamander C4 the search from the layer's own settings alone got stuck (7.2 -> 6.8); on a
known string only it came back exactly."""
SHAPE_STARTS = 5
"""The best draws the search also starts from (one was too few once the strings' upper partials were tuned with
more allpass stages, three once the strike position counted the stiffness: the search settled in another
minimum, position 0.37 for 0.11)."""
CENTS_PER_DB = 10.0
"""In the shape score, this many cents off count as much as 1 dB."""
ABOVE_WEIGHT = 3
"""The energy above the tracked partials counts as this many partials in the shape score: at 1 the Salamander search
still brightened the string until it buzzed; 3 and 7 sounded the same by ear, and the best."""


def _onset(m: np.ndarray) -> int:
    return int(np.argmax(np.abs(m) > 0.1 * np.abs(m).max()))


def _spec(s: np.ndarray, pad: int = 8):
    S = np.abs(np.fft.rfft(s * np.hanning(len(s)), pad * len(s))) ** 2
    return S, np.fft.rfftfreq(pad * len(s), 1 / SR)


def _avg_spectrum(hits: list[np.ndarray]):
    """The hits' averaged power spectrum over their first 0.3 s, in dB re its peak; and the frequencies."""
    acc = None
    for h in hits:
        m = h.mean(0)
        on = _onset(m)
        s = m[on + int(0.005 * SR):on + int(0.3 * SR)]
        S, f = _spec(s)
        acc = S if acc is None else acc[:len(S)] + S[:len(acc)]
    f = f[:len(acc)]
    return f, 10 * np.log10(acc / acc.max() + 1e-20)


def _refine(f, dB, k) -> float:
    a, b, c = dB[k - 1], dB[k], dB[k + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float(f[k] + d * f[1])


def find_partials(hits: list[np.ndarray]) -> np.ndarray:
    """Frequencies of the strongest peaks of the hits' averaged spectrum (first 0.3 s)."""
    f, dB = _avg_spectrum(hits)
    hz_per_bin = f[1]
    pk, _ = find_peaks(dB, height=-FLOOR_DB, prominence=6.0, distance=max(1, int(30 / hz_per_bin)))
    pk = [k for k in pk if 60 < f[k] < 16000]
    pk = sorted(pk, key=lambda k: -dB[k])[:MAX_PARTIALS]
    return np.array(sorted(_refine(f, dB, k) for k in pk))  # each refined through its top three bins


def peaks_near(hits: list[np.ndarray], freqs: np.ndarray, cents: float = MATCH_CENTS) -> np.ndarray:
    """For each frequency, the strongest peak of the hits' spectrum within `cents` of it (nan when there is none
    above -70 dB): a patch's partial is looked for where the recording has one, however weak."""
    f, dB = _avg_spectrum(hits)
    out = []
    for fr in freqs:
        sel = np.flatnonzero((f > fr * 2 ** (-cents / 1200)) & (f < fr * 2 ** (cents / 1200)))
        k = sel[np.argmax(dB[sel])] if len(sel) else None
        ok = k is not None and 0 < k < len(f) - 1 and dB[k] > -70 and dB[k] >= dB[k - 1] and dB[k] >= dB[k + 1]
        out.append(_refine(f, dB, k) if ok else np.nan)
    return np.array(out)


def track(hits: list[np.ndarray], freqs: np.ndarray, rel: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per partial: the measured frequency (median over hits) and its level at FRAMES (dB, median over hits),
    re the strongest partial's level at the start (rel) or absolute."""
    L, F = [], []
    # a frame long enough to tell the closest two partials apart (a Hann window's main lobe is +-2/T wide), and
    # each partial read only up to halfway to its neighbours
    fs = np.sort(freqs)
    gap = np.diff(fs).min() if len(fs) > 1 else 1e9
    frame = float(np.clip(4.0 / max(gap, 1e-9), FRAME_S, 0.25))
    half = [min(fr * (2 ** (TRACK_CENTS / 1200) - 1), 0.5 * min([abs(fr - g) for g in freqs if g != fr] or [1e9]))
            for fr in freqs]
    for h in hits:
        m = h.mean(0)
        on = _onset(m)
        lv = np.full((len(FRAMES), len(freqs)), np.nan)
        fq = np.full(len(freqs), np.nan)
        for i, t in enumerate(FRAMES):
            s = m[on + int(t * SR):on + int(t * SR) + int(frame * SR)]
            if len(s) < int(frame * SR):
                break
            S, f = _spec(s)
            for j, fr in enumerate(freqs):
                band = (f > fr - half[j]) & (f < fr + half[j])
                k = np.argmax(S[band])
                lv[i, j] = 10 * math.log10(float(S[band][k]) + 1e-30)
                if i == 1:
                    fq[j] = f[band][k]
        L.append(lv)
        F.append(fq)
    L = np.nanmedian(np.array(L), axis=0)
    if rel:
        L -= np.nanmax(L[0])
    return np.nanmedian(np.array(F), axis=0), L


def above(hits: list[np.ndarray], fmax: float, fref: float, frames: int = 5) -> np.ndarray:
    """Energy above the highest tracked partial (fmax, up to 16 kHz) at the first FRAMES, in dB re the peak at fref
    (median over hits): the partials and noise the tracked ones leave out, e.g. the buzz of too bright a string."""
    out = []
    for h in hits:
        m = h.mean(0)
        on = _onset(m)
        row = np.full(frames, np.nan)
        for i, t in enumerate(FRAMES[:frames]):
            s = m[on + int(t * SR):on + int(t * SR) + int(FRAME_S * SR)]
            if len(s) < int(FRAME_S * SR):
                break
            S, f = _spec(s)
            hi = S[(f > fmax * 1.08) & (f < 16000)].sum()
            ref = S[(f > fref * 2 ** (-TRACK_CENTS / 1200)) & (f < fref * 2 ** (TRACK_CENTS / 1200))].max()
            row[i] = 10 * math.log10(float(hi) + 1e-30) - 10 * math.log10(float(ref) + 1e-30)
        out.append(row)
    return np.nanmedian(np.array(out), axis=0)


def decay_rate(levels: np.ndarray) -> float:
    """dB per second the partial falls, over the frames until it is 45 dB down (or under -80)."""
    t = np.array(FRAMES[:len(levels)])
    ok = np.isfinite(levels) & (levels > max(levels[0] - 45.0, -80.0))
    ok &= np.cumprod(ok).astype(bool)  # up to the first frame that drops out
    if ok.sum() < 2:
        return float("nan")
    return float(-np.polyfit(t[ok], levels[ok], 1)[0])


def _strip_random(patch: dict) -> dict:
    p = json.loads(json.dumps(patch))
    p["modulation"] = [m for m in p.get("modulation", []) if not str(m.get("source", "")).startswith("note_random")]
    return p


def _hits(patch: dict, key: int, vel: float, n: int = 3) -> list[np.ndarray]:
    return rr._render_hits(_strip_random(patch), key, HOLD_S, GAP_S, n, vel)


PITCHED = ("va", "wavetable", "physical", "fm", "additive", "sample")


def _solo(patch: dict, i: int) -> dict:
    p = json.loads(json.dumps(patch))
    for j, o in enumerate(p["oscillators"]):
        if j != i:
            o["level_db"] = -60.0
    return p


def _owners(patch: dict, key: int, vel: float, freqs: np.ndarray) -> list[int | None]:
    """Which oscillator makes each of the patch's partials (the loudest one there when each plays alone)."""
    lv = []
    for i, o in enumerate(patch["oscillators"]):
        if o.get("type") not in PITCHED:
            lv.append(np.full(len(freqs), -np.inf))
            continue
        _, L = track(_hits(_solo(patch, i), key, vel, 1), freqs, rel=False)
        lv.append(L[0])
    lv = np.array(lv)
    return [int(np.argmax(lv[:, j])) if np.isfinite(lv[:, j]).any() else None for j in range(len(freqs))]


QUIET_DB = 40.0
"""A layer whose strongest partial is this far under the patch's strongest is near silent: replaceable."""


def _quiet_layers(patch: dict, key: int, vel: float, pfreq: np.ndarray, matched: dict) -> list[tuple[int, float]]:
    """Pitched layers that make none of the matched partials, modulate no other oscillator, and whose strongest
    partial alone is QUIET_DB or more under the patch's strongest; quietest first, with how far under."""
    oscs = patch["oscillators"]
    used = {o.get(f) for o in oscs for f in ("fm_from", "ring_with", "sync_to")}
    used |= {f.get("fm_from") for f in patch.get("filters", [])}
    found = np.array([pfreq[k] for k in matched.values()])
    own = set(_owners(patch, key, vel, found)) if len(found) else set()
    hs = _hits(patch, key, vel, 1)
    top = np.nanmax(track(hs, find_partials(hs), rel=False)[1][0])
    out = []
    for i, o in enumerate(oscs):
        if o.get("type") not in PITCHED or i in own or (i + 1) in used or o.get("audible") is False:
            continue
        sh = _hits(_solo(patch, i), key, vel, 1)
        pf = find_partials(sh)
        lv = np.nanmax(track(sh, pf, rel=False)[1][0]) - top if len(pf) else -np.inf
        if lv <= -QUIET_DB:
            out.append((i, float(lv)))
    return sorted(out, key=lambda t: t[1])


def _decay_knob(o: dict):
    env = o.get("amp_env")
    if env and env.get("sustain", 1.0) == 0.0:
        return env, "decay_s"
    if o.get("type") == "physical" and "decay_s" in o:
        return o, "decay_s"
    return None, None


def _set_decay(o: dict, ratio: float) -> bool:
    d, k = _decay_knob(o)
    if d is None:
        return False
    d[k] = round(float(np.clip(d[k] * ratio, 0.01, 30.0)), 4)
    return True


def _new_sine(freq: float, key: int, level_db: float, decay_s: float) -> dict:
    c = 1200 * math.log2(freq / (440.0 * 2 ** ((key - 69) / 12)))
    semi = int(round(c / 100))
    return {"type": "va", "wave": "sine", "level_db": round(float(np.clip(level_db, -60, 0)), 2),
            "semitones": semi, "cents": round(c - 100 * semi, 2),
            "amp_env": {"attack_s": 0.0005, "decay_s": round(decay_s, 4), "sustain": 0.0, "release_s": 0.1}}


def _shape_params(patch: dict, i: int) -> list:
    """The layer's own settings that shape its partials against each other (no filters or amp envelope: those are
    shared by every layer)."""
    from . import harmonics
    o = patch["oscillators"][i]
    out = [c for c in harmonics.candidates(json.loads(json.dumps(patch)), i + 1) if c[0][0] == "oscillators"]
    if o.get("type") == "physical" and o.get("model") == "string":
        out.append((("oscillators", i, "stiffness"), 0.0, 1.0, False))
    return out


def _shape_score(rfreq, RL, pf, PL, js, r_above=None, p_above=None) -> float:
    """How far a layer's partials (recorded partials js, the patch's at the same index) are from the recording's:
    levels over time re the layer's strongest partial (dB, clipped) plus cents off / CENTS_PER_DB; a partial the
    patch lacks costs SHAPE_CLIP_DB. With r_above/p_above (`above`), the energy above the tracked partials counts
    as one more partial: without it a search can brighten a string until it buzzes (heard on the Salamander)."""
    jr = max(js, key=lambda j: RL[0, j])
    if not np.isfinite(pf[jr]) or not np.isfinite(PL[0, jr]):
        return SHAPE_CLIP_DB
    errs = []
    for j in js:
        if j == jr:
            continue
        if not np.isfinite(pf[j]):
            errs.append(SHAPE_CLIP_DB)
            continue
        r = RL[:, j] - RL[0, jr]
        q = PL[:, j] - PL[0, jr]
        use = np.isfinite(r) & np.isfinite(q) & (RL[:, j] > -FLOOR_DB)
        lv = float(np.mean(np.abs(np.clip(r[use] - q[use], -SHAPE_CLIP_DB, SHAPE_CLIP_DB)))) if use.any() else 0.0
        cents = abs(1200 * math.log2(pf[j] / rfreq[j])) - abs(1200 * math.log2(pf[jr] / rfreq[jr]))
        errs.append(lv + abs(cents) / CENTS_PER_DB)
    if r_above is not None and p_above is not None:
        use = np.isfinite(r_above) & np.isfinite(p_above)
        if use.any():
            errs += [float(np.mean(np.abs(np.clip(r_above[use] - p_above[use], -SHAPE_CLIP_DB, SHAPE_CLIP_DB))))] * \
                ABOVE_WEIGHT
    return float(np.mean(errs)) if errs else 0.0


def fit(patch: dict, recorded: list[np.ndarray], key: int, vel: float = 0.8, add_missing: bool = True,
        passes: int = 4, shape: bool = True) -> dict:
    """Tune, level and fade `patch`'s layers to the partials of the recorded hits of `key`. Returns the patch, the
    partial table (recorded, before, after), the changes and anything it couldn't do."""
    rf = find_partials(recorded)
    if len(rf) == 0:
        raise ValueError("no partials found in the recording (is it pitched?)")
    _, RL = track(recorded, rf)
    rfreq = rf  # the peaks of the 0.3 s spectrum (refined): finer than a frame's
    rdec = np.array([decay_rate(RL[:, j]) for j in range(len(rf))])
    out = json.loads(json.dumps(patch))
    notes = []

    def measure(p):
        """The patch's partials: first one per recorded partial (nan where it has none), then its other strong
        peaks (for extra_partials)."""
        hs = _hits(p, key, vel)
        near = peaks_near(hs, rfreq)
        others = [x for x in find_partials(hs)
                  if not any(np.isfinite(n) and abs(1200 * math.log2(x / n)) < MATCH_CENTS for n in near)]
        pf = np.concatenate([near, np.array(others)])
        ok = np.isfinite(pf)
        PL = np.full((len(FRAMES), len(pf)), np.nan)
        if ok.any():
            PL[:, ok] = track(hs, pf[ok], rel=False)[1]
            PL -= np.nanmax(PL[0])
        return pf, PL

    def pair(pfreq):
        """recorded partial j -> index of the patch's partial found near it (the first len(rfreq) entries)."""
        return {j: j for j in range(len(rfreq)) if np.isfinite(pfreq[j])}

    pfreq, PL = measure(out)
    before = (pfreq.copy(), PL.copy())
    m = pair(pfreq)
    # recorded partials the patch lacks: a sine layer each, in free slots (strongest first)
    missing = [j for j in np.argsort(-RL[0]) if j not in m]
    if add_missing:
        quiet = _quiet_layers(out, key, vel, pfreq, m) if len(out["oscillators"]) >= 4 and missing else []
        for j in missing:
            dec = rdec[j] if np.isfinite(rdec[j]) and rdec[j] > 0 else 20.0
            # an amp_env decay of d seconds falls about 40/d dB per second (the passes refine it)
            new = _new_sine(rfreq[j], key, -6.0 + RL[0, j], 40.0 / dec)
            if len(out["oscillators"]) < 4:
                out["oscillators"].append(new)
                notes.append(f"added a sine layer (osc{len(out['oscillators'])}) for the partial at {rfreq[j]:.0f} Hz")
            elif quiet:
                i, lv = quiet.pop(0)
                old = out["oscillators"][i].get("type")
                out["oscillators"][i] = new
                gone = [md for md in out.get("modulation", []) if str(md.get("target", "")).startswith(f"osc{i + 1}.")]
                out["modulation"] = [md for md in out.get("modulation", []) if md not in gone]
                notes.append(f"replaced osc{i + 1} ({old}, {lv:.0f} dB under the strongest partial: near silent) with a "
                             f"sine for the partial at {rfreq[j]:.0f} Hz" +
                             (f"; removed its {len(gone)} modulation route(s)" if gone else ""))
            else:
                notes.append(f"no free oscillator for the partial at {rfreq[j]:.0f} Hz ({RL[0, j]:.0f} dB): free one "
                             "(e.g. a layer you can do without) and run again")
    elif missing:
        notes += [f"the patch has no partial at {rfreq[j]:.0f} Hz ({RL[0, j]:.0f} dB)" for j in missing]
    changes: dict[int, dict] = {}

    def run_passes(n):
        own = []
        for _ in range(n):
            pfreq, PL = measure(out)
            m = pair(pfreq)
            own[:] = _owners(out, key, vel, pfreq)
            ref_j = int(np.nanargmax(RL[0]))
            done_layers = set()
            # strongest recorded partials first: a layer that makes several partials follows its strongest
            for j in sorted(m, key=lambda j: -RL[0, j]):
                k = m[j]
                i = own[k]
                if i is None or i in done_layers:
                    continue
                done_layers.add(i)
                o = out["oscillators"][i]
                ch = changes.setdefault(i, {})
                off = 1200 * math.log2(pfreq[k] / rfreq[j])
                if abs(off) > 0.3:
                    c = o.get("cents", 0.0) - off
                    semi = o.get("semitones", 0.0) + round(c / 100)
                    o["semitones"], o["cents"] = semi, round(c - 100 * round(c / 100), 2)
                    ch["cents"] = round(ch.get("cents", 0.0) - off, 1)
                # level: the strongest partial is the reference (its layer keeps its level)
                if j != ref_j and np.isfinite(PL[0, k]):
                    d = RL[0, j] - PL[0, k]
                    if abs(d) > 0.3:
                        o["level_db"] = round(float(np.clip(o.get("level_db", -6.0) + d, -60, 6)), 2)
                        ch["level_db"] = round(float(ch.get("level_db", 0.0) + d), 1)
                pd = decay_rate(PL[:, k])
                if np.isfinite(pd) and np.isfinite(rdec[j]) and pd > 0 and rdec[j] > 0 and abs(math.log(pd / rdec[j])) > 0.05:
                    if _set_decay(o, pd / rdec[j]):
                        ch["decay_x"] = round(float(ch.get("decay_x", 1.0) * pd / rdec[j]), 3)
                    elif "decay" not in ch:
                        ch["decay"] = "no decay to set (the layer sustains): give it an amp_env with sustain 0"
        return own

    own = run_passes(passes) if passes > 0 else []
    shaped = {}
    if shape:
        from .harmonics import _from_u, _get, _to_u
        from scipy.optimize import minimize
        pfreq, PL = measure(out)
        m = pair(pfreq)
        if not own:
            own = _owners(out, key, vel, pfreq)
        by_layer: dict[int, list[int]] = {}
        for j, k in m.items():
            if own[k] is not None:
                by_layer.setdefault(own[k], []).append(j)
        for i, js in sorted(by_layer.items()):
            params = _shape_params(out, i)
            if len(js) < 2 or not params:
                continue
            base = json.loads(json.dumps(out))
            jr = max(js, key=lambda j: RL[0, j])
            r_above = above(recorded, float(rfreq.max()), float(rfreq[jr]))

            def score(u, base=base, params=params, js=js, jr=jr, r_above=r_above):
                if (np.asarray(u) < -0.02).any() or (np.asarray(u) > 1.02).any():
                    return 1e3
                q = _from_u(base, params, u)
                hs = _hits(q, key, vel, 1)
                near = peaks_near(hs, rfreq)
                ok = np.isfinite(near)
                QL = np.full((len(FRAMES), len(near)), np.nan)
                if ok.any():
                    QL[:, ok] = track(hs, near[ok], rel=False)[1]
                p_above = above(hs, float(rfreq.max()), float(near[jr])) if np.isfinite(near[jr]) else None
                return _shape_score(rfreq, RL, near, QL, js, r_above, p_above)

            u0 = _to_u(base, params)
            s0 = score(u0)
            starts = [u0]
            rng = np.random.default_rng(0)
            draws = rng.uniform(0, 1, (SHAPE_DRAWS, len(params)))
            if len(draws):
                ds = [score(u) for u in draws]
                starts += [draws[k] for k in np.argsort(ds)[:SHAPE_STARTS] if ds[k] < s0]
            best_u, best_s = u0, s0
            for st in starts:  # from the layer's own settings, and from the best draws that beat them
                simplex = np.clip(st + 0.1 * np.vstack([np.zeros(len(params)), np.eye(len(params))]), 0, 1)
                r = minimize(score, st, method="Nelder-Mead",
                             options={"maxfev": SHAPE_EVALS, "initial_simplex": simplex})
                if r.fun < best_s:
                    best_u, best_s = r.x, float(r.fun)
            if best_s < s0 - 0.2:
                new = _from_u(base, params, best_u)
                out["oscillators"][i] = new["oscillators"][i]
                shaped[i] = {"partials": len(js), "score_db": [round(s0, 2), round(float(best_s), 2)],
                             "params": params, "before": base}
        if shaped:
            run_passes(2)
        for i, sh in shaped.items():  # settings as they end up (the last passes may move decay and tuning again)
            sh["settings"] = {pth[-1]: [_get(sh["before"], pth), _get(out, pth)] for pth, *_ in sh.pop("params")
                              if _get(sh["before"], pth) != _get(out, pth)}
            del sh["before"]
        shaped = {f"osc{i + 1}": sh for i, sh in shaped.items()}

    pfreq, PL = measure(out)
    m = pair(pfreq)
    table = []
    bf, BL = before
    bm = pair(bf)
    for j in range(len(rfreq)):
        row = {"hz": round(float(rfreq[j]), 1), "level_db": round(float(RL[0, j]), 1),
               "fade_db_s": round(float(rdec[j]), 1) if np.isfinite(rdec[j]) else None}
        for tag, (ff, LL, mm) in (("before", (bf, BL, bm)), ("after", (pfreq, PL, m))):
            if j in mm:
                k = mm[j]
                dr = decay_rate(LL[:, k])
                row[tag] = {"cents_off": round(1200 * math.log2(ff[k] / rfreq[j]), 1),
                            "level_db": round(float(LL[0, k]), 1),
                            "fade_db_s": round(dr, 1) if np.isfinite(dr) else None}
            else:
                row[tag] = None
        table.append(row)
    extra = [{"hz": round(float(pfreq[k]), 1), "level_db": round(float(PL[0, k]), 1)}
             for k in range(len(pfreq)) if k not in m.values() and PL[0, k] > -30]
    rep = {"partials": table,
           "changes": {f"osc{i + 1}": c for i, c in sorted(changes.items()) if c}}
    if shaped:
        rep["shaped"] = shaped
    if extra:
        rep["extra_partials"] = extra
        notes.append("the patch has partials the recording doesn't (extra_partials): lower or retune their layers")
    if notes:
        rep["notes"] = notes
    return {"patch": out, "report": rep}
