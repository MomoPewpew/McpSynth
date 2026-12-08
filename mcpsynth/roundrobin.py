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

FEATURES = ("level_db", "cents", "bright_oct", "decay_oct")
JND = np.array([1.0, 3.0, 0.05, 0.1])
"""Roughly the smallest change the ear notices in each feature: differences are measured in these units."""
SOURCES = ("note_random", "note_random2", "note_random3")
MIN_STD = 1.0
"""A direction is kept when the hits spread at least this far along it (in JND units, one standard deviation)."""
CENTS_OUTLIER = 50.0
"""A pitch further than this from the median is a detection slip (another partial), not a variation."""
DECAY_WIN = 1.5
"""Seconds after the onset the decay measure looks at (renders and recordings alike)."""
UNIFORM_STD = 1 / math.sqrt(3)
"""Standard deviation of a uniform -1..1 source: amount a spreads a parameter by a / sqrt(3)."""


def hit_features(x: np.ndarray) -> np.ndarray:
    """level (dB, first 0.3 s), pitch (cents re A440 grid, with the midi), brightness (log2 spectral centroid over
    the first 0.2 s), decay (log2 seconds). x: stereo (2, n) at the engine rate, one hit."""
    ns = am.find_notes(x)  # one hit: measure from its first onset (a decay can look like a second, "clearer" note)
    s0 = max(0, ns[0]["start"] - int(am.PREROLL_S * SR)) if ns else 0
    note = x[:, s0:s0 + int(am.MAX_NOTE_S * SR)]
    a = am.analyze_note(note)
    m = note.mean(0)
    on = int(np.argmax(np.abs(m) > 0.1 * np.abs(m).max()))
    level = 10 * math.log10(float(np.mean(m[on:on + int(0.3 * SR)] ** 2)) + 1e-20)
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
    return np.array([level, pitch, bright, decay])


def _clean(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Missing values filled with the median, pitch slips (another partial) set to the median; and which features
    were measured at all."""
    F = F.copy()
    ok = ~np.all(np.isnan(F), axis=0)
    for j in range(F.shape[1]):
        col = F[:, j]
        med = np.nanmedian(col) if ok[j] else 0.0
        col = np.where(np.isnan(col), med, col)
        if FEATURES[j] == "cents":
            col = np.where(np.abs(col - med) > CENTS_OUTLIER, med, col)
        F[:, j] = col
    return F, ok


def components(F: np.ndarray, base_std: np.ndarray | None = None) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """The independent directions the hits vary in. F: hits x FEATURES; base_std: the spread the patch already has
    on its own (free LFOs, noise), taken off first. Returns ([feature change for a source at +1 per direction, in
    feature units], the per-feature spread (std) of the hits, which features could be used)."""
    F, ok = _clean(F)
    D = (F - F.mean(0)) / JND
    D[:, ~ok] = 0.0
    n = len(D)
    if n < 3:
        return [], F.std(0), ok
    C = D.T @ D / (n - 1)
    if base_std is not None:
        C -= np.diag(np.where(ok, base_std / JND, 0.0) ** 2)
    lam, vec = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    dirs = []
    for k in order[:len(SOURCES)]:
        std = math.sqrt(max(lam[k], 0.0))
        if std >= MIN_STD:
            dirs.append(vec[:, k] * std / UNIFORM_STD * JND)
    return dirs, F.std(0, ddof=1), ok


def candidates(patch: dict) -> list[tuple[str, float, float]]:
    """Parameters that can carry a random range: (target, the nudge used to measure it, the largest range)."""
    out = [("amp.level", 3.0, 12.0), ("pitch", 0.1, 1.0)]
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
        elif t == "fm":
            out.append((f"osc{i}.index", 0.5, 3.0))
    amp = patch.get("envelopes", {}).get("amp", {})
    if amp.get("sustain", 1.0) < 0.5:
        out.append(("amp_env.decay", 0.5, 1.5))
    return out


def _render_hits(patch: dict, key: int, hold_s: float, gap_s: float, n: int, vel: float = 0.8) -> list[np.ndarray]:
    """n separate notes (each its own note ordinal, so its own random draw), cut apart."""
    from .schema import Note, Patch
    from .studio import _render_fast
    p = Patch.model_validate(patch)
    step = hold_s + gap_s
    y = _render_fast(p, [Note(note=key, start=i * step, dur=hold_s, vel=vel) for i in range(n)], 120.0, None)
    L = int(step * SR)
    return [y[:, i * L:(i + 1) * L] for i in range(n) if y[:, i * L:(i + 1) * L].shape[1] > SR // 10]


def _probe(patch: dict, target: str, amount: float, key: int, hold_s: float, gap_s: float) -> np.ndarray:
    """Features with a constant offset on target (a probe macro at 1)."""
    p = json.loads(json.dumps(patch))
    macros = p.setdefault("macros", [])
    if len(macros) >= 4:
        raise ValueError("the patch uses all 4 macros: free one to fit round robins")
    macros.append({"name": "Probe", "value": 1.0})
    p.setdefault("modulation", []).append({"source": f"macro{len(macros)}", "target": target, "amount": amount})
    return hit_features(_render_hits(p, key, hold_s, gap_s, 1)[0])


def jacobian(patch: dict, key: int, hold_s: float, gap_s: float):
    """Feature change per unit of each candidate target (central differences)."""
    cands = candidates(patch)
    cols = []
    for tgt, d, _ in cands:
        hi = _probe(patch, tgt, d, key, hold_s, gap_s)
        lo = _probe(patch, tgt, -d, key, hold_s, gap_s)
        cols.append(np.nan_to_num((hi - lo) / (2 * d)))
    return [t for t, _, _ in cands], np.array(cols).T, np.array([r for _, _, r in cands])


def _pick(names: list[str], J: np.ndarray, usable: np.ndarray, cap: np.ndarray) -> tuple[list[int], dict]:
    """amp.level and pitch, plus the strongest mover of brightness and of decay among the rest (over its whole
    sensible range). Also returns which feature each chosen target is there for."""
    chosen = [names.index("amp.level"), names.index("pitch")]
    role = {chosen[0]: 0, chosen[1]: 1}
    W = J / JND[:, None] * cap[None, :]  # JND over the largest range
    for row in (2, 3):
        if not usable[row]:
            continue
        # only targets whose biggest effect (of brightness and decay) is this feature
        rest = [j for j in range(len(names)) if j not in chosen and 2 + int(np.argmax(np.abs(W[2:, j]))) == row]
        if not rest:
            break
        # per unit change of this feature, how much the others move along (less is cleaner)
        score = [abs(W[row, j]) / (1e-9 + np.abs(np.delete(W[:, j], [0, 1, row])).sum() + abs(W[row, j])) *
                 min(1.0, abs(W[row, j])) for j in rest]
        j = rest[int(np.argmax(score))]
        if abs(W[row, j]) >= 1.0:  # it can move the feature at least one noticeable step
            chosen.append(j)
            role[j] = row
    return chosen, role


def fit(patch: dict, recorded: list[np.ndarray], key: int, vel: float = 0.8, check_notes: int = 16) -> dict:
    """Random ranges on `patch` that spread its notes the way the recorded hits of `key` spread. recorded: hits as
    stereo arrays at the engine rate. Returns the new patch, the routes and a report."""
    F = np.array([hit_features(x) for x in recorded])
    durs = [x.shape[1] / SR for x in recorded]
    hold_s = float(min(4.0, max(np.median(durs), DECAY_WIN)))
    gap_s = 0.5
    base = _clean(np.array([hit_features(y) for y in _render_hits(patch, key, hold_s, gap_s, max(check_notes, 12), vel)]))[0]
    base_std = base.std(0, ddof=1)
    dirs, rec_std, usable = components(F, base_std)
    used = {m.get("source") for m in patch.get("modulation", [])}
    free = [s for s in SOURCES if s not in used]
    out = json.loads(json.dumps(patch))
    routes = []
    names, J, cap = (jacobian(patch, key, hold_s, gap_s) if dirs else ([], np.zeros((4, 0)), np.zeros(0)))
    short = set()
    role_of = {}
    for k, v in enumerate(dirs[:len(free)]):
        cols, role = _pick(names, J, usable, cap)
        role_of.update({names[j]: f for j, f in role.items()})
        A = J[:, cols] / JND[:, None]
        rhs = np.where(usable, v / JND, 0.0)
        a = lsq_linear(A, rhs, bounds=(-cap[cols], cap[cols])).x
        got = A @ a
        for f in range(4):
            if abs(rhs[f]) >= 1 and abs(got[f]) < 0.5 * abs(rhs[f]):
                short.add(FEATURES[f])
        for j, amt in zip(cols, a):
            if abs(J[:, j] * amt / JND).max() < 0.3:  # less than a third of a noticeable step: leave it out
                continue
            routes.append({"source": free[k], "target": names[j], "amount": round(float(amt), 3)})
    out.setdefault("modulation", []).extend(routes)
    report = {"hits": len(recorded), "directions": len(dirs), "recorded_spread": _named(rec_std, usable),
              "patch_spread_before": _named(base_std, usable)}
    if short:
        report["not_reached"] = sorted(short)
        report["hint"] = ("nothing in the patch moves " + ", ".join(sorted(short)) + " far enough within sensible "
                          "ranges: e.g. a lowpass filter gives brightness a handle, an amp envelope decay (sustain 0) "
                          "or a physical decay gives decay one")
    if routes and check_notes:
        def spread(p):
            G = np.array([hit_features(y) for y in _render_hits(p, key, hold_s, gap_s, check_notes, vel)])
            return _clean(G)[0].std(0, ddof=1)
        # one correction: the nudges are small and a parameter's effect isn't linear over its whole range, so
        # each target is scaled by how far its feature's added spread is from the recording's
        got = spread(out)
        caps = dict(zip(names, cap))
        for r in routes:
            f = role_of.get(r["target"])
            if f is None:
                continue
            want = math.sqrt(max(rec_std[f] ** 2 - base_std[f] ** 2, 0.0))
            have = math.sqrt(max(got[f] ** 2 - base_std[f] ** 2, 1e-12))
            g = min(max(want / have, 1 / 3), 3.0)
            r["amount"] = round(float(np.clip(r["amount"] * g, -caps[r["target"]], caps[r["target"]])), 3)
        # (routes are the same dicts as in out["modulation"]: scaled in place)
        report["patch_spread"] = _named(spread(out), usable)
    return {"patch": out, "routes": routes, "report": report}


def _named(v: np.ndarray, usable: np.ndarray) -> dict:
    return {f: round(float(x), 2) for f, x, u in zip(FEATURES, v, usable) if u}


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
    from .samples import write_wav_bytes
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
    syn = _render_fast(Patch.model_validate(patch), [Note(note=key, start=i * step, dur=step - 0.05, vel=vel)
                                                     for i in range(n)], 120.0, None)
    paths = {}
    for tag, y in (("recording", rec), ("patch", syn)):
        y = y * 10 ** ((-20 - loudness_lufs(y, SR)) / 20)
        p = out_dir / f"rr-{name}-{tag}.wav"
        p.write_bytes(write_wav_bytes(y, SR, 24))
        paths[f"{tag}_wav"] = str(p)
    return paths
