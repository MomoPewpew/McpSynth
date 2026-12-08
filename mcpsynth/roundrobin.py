"""Synthesis round robins: how recorded hits of one note differ, turned into per-note random ranges on a patch.

Each hit is measured (level, pitch, brightness, decay). Their differences are split into a few independent
directions (principal components, in units of what the ear can just notice): one direction often moves several
measures together (a harder hit is louder, rings longer and is darker or brighter). Each direction becomes one
random source (note_random, note_random2, note_random3: uniform -1..1, drawn per note) driving patch parameters.
Which parameters, and how far, comes from rendering the patch with small nudges to each candidate parameter and
measuring what moves (a Jacobian), so the ranges are in the patch's own terms whatever its layout.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np
from scipy.optimize import lsq_linear

from . import audiomatch as am
from .engine import SR

FEATURES = ("level_db", "cents", "bright_oct", "decay_oct", "attack_oct", "timbre_db")
JND = np.array([1.0, 3.0, 0.05, 0.1, 0.3, 1.5])
"""Roughly the smallest change the ear notices in each feature: differences are measured in these units."""
SOURCES = ("note_random", "note_random2", "note_random3")
MIN_STD = 1.0
"""A direction is kept when the hits spread at least this far along it (in JND units, one standard deviation)."""
CENTS_OUTLIER = 50.0
"""A pitch further than this from the median is a detection slip (another partial), not a variation."""
DECAY_WIN = 1.5
"""Seconds after the onset the decay measure looks at (renders and recordings alike)."""
BANDS = np.geomspace(100.0, 16000.0, 17)
"""Edges of the 16 bands the timbre measure compares (first 0.2 s of each hit)."""
BAND_SLACK_DB = 2.0
"""How far (dB) the middle 80% of the patch's notes may span past the recorded hits' range in a band before the
timbre ranges shrink."""
TIMBRE_FLOOR = 40.0
"""dB under the strongest band below which the timbre measure ignores a band."""
UNIFORM_STD = 1 / math.sqrt(3)
"""Standard deviation of a uniform -1..1 source: amount a spreads a parameter by a / sqrt(3)."""


def hit_features(x: np.ndarray, axis: np.ndarray | None = None, bands: bool = False):
    """level (LUFS over the decay window), pitch (cents re A440 grid, with the midi), brightness (log2 spectral centroid over
    the first 0.2 s), decay (log2 seconds), attack (log2 of the 10-90% rise time) and timbre (the hit's band
    levels, less their mean, along `axis`: the main way the recorded hits' spectra differ; nan without one).
    x: stereo (2, n) at the engine rate, one hit. bands=True also returns the band levels."""
    ns = am.find_notes(x)  # one hit: measure from its first onset (a decay can look like a second, "clearer" note)
    s0 = max(0, ns[0]["start"] - int(am.PREROLL_S * SR)) if ns else 0
    note = x[:, s0:s0 + int(am.MAX_NOTE_S * SR)]
    a = am.analyze_note(note)
    m = note.mean(0)
    on = int(np.argmax(np.abs(m) > 0.1 * np.abs(m).max()))
    # level: perceived loudness (LUFS, K-weighted) over the decay window, as the ear weighs it (a raw level misjudges
    # a hit whose layers shift between bands)
    from .analysis import loudness_lufs
    seg = note[:, on:on + int(DECAY_WIN * SR)]
    level = float(loudness_lufs(seg, SR)) if seg.shape[1] >= int(0.4 * SR) else \
        10 * math.log10(float(np.mean(m[on:on + int(0.3 * SR)] ** 2)) + 1e-20)
    s = m[on:on + int(0.2 * SR)]
    S = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    f = np.fft.rfftfreq(len(s), 1 / SR)
    bright = math.log2(float((S * f).sum() / (S.sum() + 1e-30)) + 1e-9)
    pitch = 1200 * math.log2(a.f0 / 440.0) if a.pitched and a.f0 > 0 else float("nan")
    # decay: where the hit's energy sits in time over a fixed window (smooth in every decay setting, where a fitted
    # decay time jumps between layers that fade at different rates)
    e = m[on:on + int(DECAY_WIN * SR)] ** 2
    if a.decaying and len(e) >= int(0.5 * DECAY_WIN * SR):
        t = np.arange(len(e)) / SR
        decay = math.log2(float((t * e).sum() / (e.sum() + 1e-30)) + 1e-4)
    else:
        decay = float("nan")
    # attack: 10% to 90% of the peak of a 1 ms envelope, from just before the onset
    w = int(0.001 * SR)
    a0 = max(0, on - int(0.01 * SR))
    seg = m[a0:a0 + int(0.3 * SR)]
    env = np.sqrt(np.convolve(seg ** 2, np.ones(w) / w, mode="same"))
    pk = int(np.argmax(env))
    t10 = int(np.argmax(env[:pk + 1] >= 0.1 * env[pk]))
    t90 = int(np.argmax(env[:pk + 1] >= 0.9 * env[pk]))
    attack = math.log2(max(t90 - t10, w // 5) / SR)
    # timbre: band levels over the first 0.2 s re the strongest band (level apart), floored TIMBRE_FLOOR down: what
    # sits further below is mostly masked, and a band the patch has nothing in would otherwise dominate the measure
    bl = np.array([10 * math.log10(float(S[(f >= lo) & (f < hi)].sum()) + 1e-20) for lo, hi in zip(BANDS, BANDS[1:])])
    bl = np.maximum(bl - bl.max(), -TIMBRE_FLOOR)
    timbre = float(bl @ axis) if axis is not None else float("nan")
    feat = np.array([level, pitch, bright, decay, attack, timbre])
    return (feat, bl) if bands else feat


def timbre_axis(recorded: list[np.ndarray]) -> np.ndarray | None:
    """The main way the hits' band levels differ (first principal component, unit length)."""
    B = np.array([hit_features(x, bands=True)[1] for x in recorded])
    if len(B) < 3:
        return None
    _, _, vt = np.linalg.svd(B - B.mean(0), full_matrices=False)
    return vt[0]


def _clean(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Missing values filled with the median, pitch slips (another partial) set to the median; and which features
    were measured at all."""
    F = F.copy()
    ok = ~np.all(np.isnan(F), axis=0)
    for j in range(F.shape[1]):
        col = F[:, j]
        med = np.nanmedian(col) if ok[j] else 0.0
        col = np.where(np.isnan(col), med, col)
        if j == FEATURES.index("cents"):
            col = np.where(np.abs(col - med) > CENTS_OUTLIER, med, col)
        F[:, j] = col
    return F, ok


def components(F: np.ndarray, base_std: np.ndarray | None = None,
               jnd: np.ndarray | None = None) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """The independent directions the hits vary in. F: hits x FEATURES; base_std: the spread the patch already has
    on its own (free LFOs, noise), taken off first. Returns ([feature change for a source at +1 per direction, in
    feature units], the per-feature spread (std) of the hits, which features could be used)."""
    JND_ = JND if jnd is None else jnd
    F, ok = _clean(F)
    D = (F - F.mean(0)) / JND_
    D[:, ~ok] = 0.0
    n = len(D)
    if n < 3:
        return [], F.std(0), ok
    C = D.T @ D / (n - 1)
    if base_std is not None:
        C -= np.diag(np.where(ok, base_std / JND_, 0.0) ** 2)
    lam, vec = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    dirs = []
    for k in order[:len(SOURCES)]:
        std = math.sqrt(max(lam[k], 0.0))
        if std >= MIN_STD:
            dirs.append(vec[:, k] * std / UNIFORM_STD * JND_)
    return dirs, F.std(0, ddof=1), ok


def candidates(patch: dict) -> list[tuple[str, float, float]]:
    """Parameters that can carry a random range: (target, the nudge used to measure it, the largest range)."""
    out = [("amp.level", 3.0, 12.0), ("pitch", 0.1, 1.0)]
    oscs = patch.get("oscillators", [])
    if len(oscs) > 1:  # in a layered patch, each layer's level shifts the balance (the timbre)
        lv = [o.get("level_db", -6.0) for o in oscs]
        # the loudest layer is most of the loudness (a wide range on it skews it); quiet layers can swing further
        out += [(f"osc{i}.level", 2.0, 6.0 if l > max(lv) - 10 else 12.0) for i, l in enumerate(lv, 1)]
    for i, f in enumerate(patch.get("filters", []), 1):
        out.append((f"filter{i}.cutoff", 0.5, 2.0))
    for i, o in enumerate(patch.get("oscillators", []), 1):
        t = o.get("type")
        if t == "physical":
            # 0..1 settings vary both ways only as far as their ends (at 0.95 a range would be cut off on top)
            for name in ("hardness", "brightness"):
                room = min(o.get(name, 0.6), 1 - o.get(name, 0.6))
                if room >= 0.1:
                    out.append((f"osc{i}.{name}", min(0.1, room), room))
            out.append((f"osc{i}.decay", 0.5, 1.5))
            room = min(o.get("position", 0.2), 1 - o.get("position", 0.2))  # where it's struck or plucked
            if room >= 0.04:
                out.append((f"osc{i}.position", min(0.04, room), room))
        elif t == "fm":
            out.append((f"osc{i}.index", 0.5, 3.0))
        elif t == "wavetable":
            room = min(o.get("position", 0.0), 1 - o.get("position", 0.0))
            if room >= 0.05:
                out.append((f"osc{i}.position", min(0.05, room), room))
    for i, f in enumerate(patch.get("filters", []), 1):
        room = min(f.get("resonance", 0.0), 0.9 - f.get("resonance", 0.0))
        if room >= 0.05:
            out.append((f"filter{i}.resonance", min(0.05, room), room))
    amp = patch.get("envelopes", {}).get("amp", {})
    if amp.get("sustain", 1.0) < 0.5:
        out.append(("amp_env.decay", 0.5, 1.5))
    out.append(("amp_env.attack", 0.5, 1.5))
    return out


def _render_hits(patch: dict, key: int, hold_s: float, gap_s: float, n: int, vel: float = 0.8) -> list[np.ndarray]:
    """n separate notes (each its own note ordinal, so its own random draw), cut apart."""
    from .schema import Note, Patch
    from .studio import _render_fast
    step = hold_s + gap_s
    L = int(step * SR)
    per = max(1, int(55 // step))  # note starts stay within a render's 60 s
    out = []
    for b in range(0, n, per):
        # each batch its own seed, so its notes draw new randoms (ordinals restart per render)
        p = Patch.model_validate({**patch, "seed": int(patch.get("seed", 0)) + 7919 * (b // per)})
        m = min(per, n - b)
        y = _render_fast(p, [Note(note=key, start=i * step, dur=hold_s, vel=vel) for i in range(m)], 120.0, None)
        out += [y[:, i * L:(i + 1) * L] for i in range(m) if y[:, i * L:(i + 1) * L].shape[1] > SR // 10]
    return out


def _probe(patch: dict, target: str, amount: float, key: int, hold_s: float, gap_s: float,
           feat=hit_features) -> np.ndarray:
    """Features with a constant offset on target (a probe macro at 1)."""
    p = json.loads(json.dumps(patch))
    macros = p.setdefault("macros", [])
    if len(macros) >= 4:
        raise ValueError("the patch uses all 4 macros: free one to fit round robins")
    macros.append({"name": "Probe", "value": 1.0})
    p.setdefault("modulation", []).append({"source": f"macro{len(macros)}", "target": target, "amount": amount})
    return feat(_render_hits(p, key, hold_s, gap_s, 1)[0])


def jacobian(patch: dict, key: int, hold_s: float, gap_s: float, feat=hit_features):
    """Feature change per unit of each candidate target (central differences)."""
    cands = candidates(patch)
    cols = []
    for tgt, d, _ in cands:
        hi = _probe(patch, tgt, d, key, hold_s, gap_s, feat)
        lo = _probe(patch, tgt, -d, key, hold_s, gap_s, feat)
        cols.append(np.nan_to_num((hi - lo) / (2 * d)))
    return [t for t, _, _ in cands], np.array(cols).T, np.array([r for _, _, r in cands])


RIDGE = 0.3
"""Weight of the penalty on random ranges (in JND units at a target's largest range) in the joint solve."""


def _solve_cols(names: list[str], J: np.ndarray, usable: np.ndarray, cap: np.ndarray,
                jnd: np.ndarray | None = None) -> tuple[list[int], dict]:
    """Every candidate that moves some usable feature by a noticeable step over its range goes into the joint solve
    (amp.level and pitch always); its role (for the correction) is the feature it moves most, past level and pitch
    for the others."""
    W = J / (JND if jnd is None else jnd)[:, None] * cap[None, :]
    li, pi = names.index("amp.level"), names.index("pitch")
    cols, role = [li, pi], {li: 0, pi: 1}
    for j in range(len(names)):
        if j in (li, pi):
            continue
        w = np.where(usable, np.abs(W[:, j]), 0.0)
        if w[2:].max() >= 1.0:
            cols.append(j)
            role[j] = 2 + int(np.argmax(w[2:]))
    return cols, role


def fit(patch: dict, recorded: list[np.ndarray], key: int, vel: float = 0.8, check_notes: int = 40) -> dict:
    """Random ranges on `patch` that spread its notes the way the recorded hits of `key` spread. recorded: hits as
    stereo arrays at the engine rate. Returns the new patch, the routes and a report."""
    # measures: the fixed ones, plus each strong partial's level (when the recording has clear partials those
    # replace the band timbre: each partial is matched in its own right, none can stand in for another)
    rf, pj = recorded_partials(recorded)
    ax = None if pj else timbre_axis(recorded)
    names_f = list(FEATURES) + [f"partial_{rf[j]:.0f}hz_db" for j in pj]
    jnd = np.concatenate([JND, np.full(len(pj), PARTIAL_JND)])

    def feat(x):
        b = hit_features(x, axis=ax)
        return np.concatenate([b, partial_levels(x, rf)[pj]]) if pj else b
    F = np.array([feat(x) for x in recorded])
    durs = [x.shape[1] / SR for x in recorded]
    hold_s = float(min(4.0, max(np.median(durs), DECAY_WIN)))
    gap_s = 3.0  # a ringing tail under the next hit would lift its level (quiet hits read louder than they are)
    base = _clean(np.array([feat(y) for y in _render_hits(patch, key, hold_s, gap_s, max(check_notes, 12), vel)]))[0]
    base_std = base.std(0, ddof=1)
    dirs, rec_std, usable = components(F, base_std, jnd)
    used = {m.get("source") for m in patch.get("modulation", [])}
    free = [s for s in SOURCES if s not in used]
    out = json.loads(json.dumps(patch))
    routes = []
    names, J, cap = (jacobian(patch, key, hold_s, gap_s, feat) if dirs else
                     ([], np.zeros((len(names_f), 0)), np.zeros(0)))
    short = set()
    role_of = {}
    for k, v in enumerate(dirs[:len(free)]):
        cols, role = _solve_cols(names, J, usable, cap, jnd)
        role_of.update({names[j]: f for j, f in role.items()})
        A = J[:, cols] / jnd[:, None]
        rhs = np.where(usable, v / jnd, 0.0)
        # a small penalty on each range (relative to its largest) prefers fewer, smaller ranges among equal fits
        R = RIDGE * np.diag(1 / cap[cols])
        a = lsq_linear(np.vstack([A, R]), np.concatenate([rhs, np.zeros(len(cols))]),
                       bounds=(-cap[cols], cap[cols])).x
        got = A @ a
        for f in range(len(names_f)):
            if abs(rhs[f]) >= 1 and abs(got[f]) < 0.5 * abs(rhs[f]):
                short.add(names_f[f])
        for j, amt in zip(cols, a):
            if abs(J[:, j] * amt / jnd).max() < 0.3:  # less than a third of a noticeable step: leave it out
                continue
            routes.append({"source": free[k], "target": names[j], "amount": round(float(amt), 3)})
    out.setdefault("modulation", []).extend(routes)
    report = {"hits": len(recorded), "directions": len(dirs), "recorded_spread": _named(rec_std, usable, names_f),
              "patch_spread_before": _named(base_std, usable, names_f)}
    if short:
        report["not_reached"] = sorted(short)
        report["hint"] = ("nothing in the patch moves " + ", ".join(sorted(short)) + " far enough within sensible "
                          "ranges: e.g. a lowpass filter gives brightness a handle, an amp envelope decay (sustain 0) "
                          "or a physical decay gives decay one, a strike position or a resonant filter gives timbre one; "
                          "a partial_*hz measure needs a layer making that partial (match_partials adds one)")
    if routes and check_notes:
        def spread(p):
            G = np.array([feat(y) for y in _render_hits(p, key, hold_s, gap_s, check_notes, vel)])
            return _clean(G)[0].std(0, ddof=1)
        # one correction: the nudges are small and a parameter's effect isn't linear over its whole range, so
        # each target is scaled by how far its feature's added spread is from the recording's
        caps = dict(zip(names, cap))
        for _ in range(2):  # twice: one route's spread also shows in the others' features (layer levels in loudness)
            got = spread(out)
            for r in routes:
                f = role_of.get(r["target"])
                if f is None:
                    continue
                want = math.sqrt(max(rec_std[f] ** 2 - base_std[f] ** 2, 0.0))
                have = math.sqrt(max(got[f] ** 2 - base_std[f] ** 2, 1e-12))
                g = min(max(want / have, 1 / 3), 3.0)
                r["amount"] = round(float(np.clip(r["amount"] * g, -caps[r["target"]], caps[r["target"]])), 3)
        # (routes are the same dicts as in out["modulation"]: scaled in place)
        # no band may vary more than in the recording: a patch missing some of the recorded bands would otherwise
        # reach the timbre score by over-driving the bands it has (one partial swinging past the fundamental)
        RB = np.array([hit_features(x, bands=True)[1] for x in recorded])
        rec_span = RB.max(0) - RB.min(0)  # a few recorded hits span about the middle 80% of the instrument's
        # every route that changes the balance across the spectrum (not overall level, pitch, decay or attack)
        timbre_routes = [r for r in routes if r["target"] not in ("amp.level", "pitch")
                         and not r["target"].endswith((".decay", ".attack"))]
        for _ in range(4):
            if not timbre_routes:
                break
            PB = np.array([hit_features(y, bands=True)[1] for y in _render_hits(out, key, hold_s, gap_s, check_notes,
                                                                                vel)])
            span = np.percentile(PB, 90, axis=0) - np.percentile(PB, 10, axis=0)
            over = float(np.max((span - BAND_SLACK_DB) / np.maximum(rec_span, 3.0)))
            if over <= 1.0:
                break
            report.setdefault("band_limited", []).append(round(over, 2))
            for r in timbre_routes:
                r["amount"] = round(r["amount"] / over, 3)
        report["patch_spread"] = _named(spread(out), usable, names_f)
    return {"patch": out, "routes": routes, "report": report}


def _named(v: np.ndarray, usable: np.ndarray, names=FEATURES) -> dict:
    return {f: round(float(x), 2) for f, x, u in zip(names, v, usable) if u}


PARTIAL_JND = 1.5
MAX_PARTIAL_FEATURES = 4
PARTIAL_FLOOR_DB = 40.0


def partial_levels(x: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Each partial's level (dB) over the hit's first 0.2 s, re the strongest of them, floored PARTIAL_FLOOR_DB
    down. Each is read within 25 cents (or halfway to its neighbour)."""
    m = x.mean(0)
    on = int(np.argmax(np.abs(m) > 0.1 * np.abs(m).max()))
    s = m[on:on + int(0.2 * SR)]
    S = np.abs(np.fft.rfft(s * np.hanning(len(s)), 8 * len(s))) ** 2
    f = np.fft.rfftfreq(8 * len(s), 1 / SR)
    lv = []
    for fr in freqs:
        half = min(fr * (2 ** (25 / 1200) - 1), 0.5 * min([abs(fr - g) for g in freqs if g != fr] or [1e9]))
        sel = (f > fr - half) & (f < fr + half)
        lv.append(10 * math.log10(float(S[sel].max()) + 1e-30) if sel.any() else np.nan)
    lv = np.array(lv)
    return np.maximum(lv - np.nanmax(lv), -PARTIAL_FLOOR_DB)


def recorded_partials(recorded: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """The recording's partials (as match_partials finds them) and which of them become measures: the strongest
    few after the strongest one (it is the reference), within PARTIAL_FLOOR_DB of it."""
    from . import partials
    rf = partials.find_partials(recorded)
    if len(rf) < 2:
        return rf, []
    L = np.median([partial_levels(x, rf) for x in recorded], axis=0)
    order = [j for j in np.argsort(-L) if L[j] > -PARTIAL_FLOOR_DB + 1]
    return rf, sorted(order[1:1 + MAX_PARTIAL_FEATURES])


def instrument_hits(instrument: str, key: int, vel: float = 1.0) -> list[np.ndarray]:
    """The attack zones of a sampler instrument in the store that play `key` at velocity `vel` (its round robins),
    as stereo arrays at the engine rate."""
    from scipy.signal import resample_poly

    from . import samples
    hits = []
    for z in samples.load_zones(instrument):
        r = z.model_dump()
        if r.get("trigger", "attack") != "attack":
            continue
        if not (r.get("lo_key", 0) <= key <= r.get("hi_key", 127)):
            continue
        if not (r.get("lo_vel", 0.0) <= vel <= r.get("hi_vel", 1.0)):
            continue
        w = samples.load(r["sample"])
        x = w.data[:, r.get("offset", 0):]
        if x.shape[0] == 1:
            x = np.vstack([x, x])
        if w.sr != SR:
            x = resample_poly(x, SR, int(round(w.sr)), axis=1)
        hits.append(np.asarray(x[:2], dtype=np.float64))
    return hits


def file_hits(paths: list[str]) -> list[np.ndarray]:
    """Hits from WAV files: each file's notes (a file may hold several hits in a row)."""
    hits = []
    for p in paths:
        x = am.load_audio(p)
        ns = am.find_notes(x)
        for nt in ns or [{"start": 0, "end": x.shape[1]}]:
            hits.append(x[:, nt["start"]:nt["end"]])
    return hits


def by_key(zones: list[dict]) -> dict:
    """Round-robin groups of an instrument's zones: (lo_key, hi_key, lo_vel, hi_vel) -> count."""
    g = defaultdict(int)
    for r in zones:
        if r.get("trigger", "attack") == "attack":
            g[(r.get("lo_key", 0), r.get("hi_key", 127), r.get("lo_vel", 0.0), r.get("hi_vel", 1.0))] += 1
    return dict(g)


def demo_wavs(hits: list[np.ndarray], patch: dict, key: int, out_dir, name: str, n: int = 8, step: float = 0.55,
              vel: float = 0.8) -> dict:
    """n repeated hits, each at -20 LUFS: the recording (its hits in turn) and the patch (its own draws)."""
    from pathlib import Path

    from .analysis import loudness_lufs
    from scipy.io import wavfile
    from .schema import Note, Patch
    from .studio import _render_fast
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = np.zeros((2, int(SR * (n * step + 2))))
    for i in range(n):
        h = hits[(i * 3) % len(hits)] if len(hits) % 3 else hits[i % len(hits)]
        s = int(i * step * SR)
        h = h[:, :rec.shape[1] - s]
        rec[:, s:s + h.shape[1]] += h
    notes = [Note(note=key, start=i * step, dur=step - 0.05, vel=vel) for i in range(n)]

    def take(seed):
        y = _render_fast(Patch.model_validate({**patch, "seed": seed}), notes, 120.0, None)
        L = int(step * SR)
        lv = [loudness_lufs(y[:, i * L:i * L + int(0.5 * SR)], SR) for i in range(n)]
        return float(np.std(lv)), y

    # n draws are a small sample: of 16 seeds, play the one whose loudness spread is the median (a typical take,
    # not one seed's luck repeated in every demo)
    takes = sorted((take(int(patch.get("seed", 0)) + 101 * k) for k in range(16)), key=lambda t: t[0])
    syn = takes[len(takes) // 2][1]
    paths = {}
    for tag, y in (("recording", rec), ("patch", syn)):
        y = y * 10 ** ((-20 - loudness_lufs(y, SR)) / 20)
        p = out_dir / f"rr-{name}-{tag}.wav"
        wavfile.write(p, SR, y.T.astype(np.float32))
        paths[f"{tag}_wav"] = str(p)
    return paths
