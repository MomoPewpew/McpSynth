"""Key tracking from a multisampled instrument: how level, brightness, decay and inharmonicity change from the
low keys to the high ones, turned into `key` modulation routes on a patch (amounts per octave from C4).

The instrument and the patch are measured at the same keys; the per-octave slope of their difference is what the
routes must add. Which parameters, and how much, comes from nudging the patch's candidate parameters at those keys
(as roundrobin does for round robins); one correction step follows from a rendered check.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.optimize import lsq_linear

from . import audiomatch as am
from . import roundrobin as rr
from .engine import SR

FEATURES = ("level_db", "bright_oct", "decay_oct", "stretch_oct")
JND = np.array([1.0, 0.05, 0.1, 0.3])
"""Smallest noticeable change of each feature: slopes are weighed in these units."""
CAPS = {"amp.level": 6.0, "cutoff": 1.0, "hardness": 0.25, "brightness": 0.25, "decay": 1.0, "index": 1.5,
        "amp_env.decay": 1.0, "stiffness": 0.3}
"""Largest sensible key-route amount per octave, by kind of target."""
STRETCH_FLOOR = 2e-5
NUDGE = {"amp.level": 3.0, "cutoff": 0.5, "hardness": 0.1, "brightness": 0.1, "decay": 0.5, "index": 0.5,
         "amp_env.decay": 0.5, "stiffness": 0.1}


def features(x: np.ndarray, key: int) -> np.ndarray:
    """level, brightness, decay (as roundrobin.hit_features) and log2 of the inharmonicity B (stiff strings),
    for one note sounding at `key`."""
    level, _, bright, decay = rr.hit_features(x)
    ns = am.find_notes(x)
    s0 = max(0, ns[0]["start"] - int(am.PREROLL_S * SR)) if ns else 0
    mono = x[:, s0:s0 + int(am.MAX_NOTE_S * SR)].mean(0)
    on = int(np.argmax(np.abs(mono) > 0.1 * np.abs(mono).max()))
    B = am._stretch(mono, 440.0 * 2 ** ((key - 69) / 12), on + int(0.01 * SR))
    return np.array([level, bright, decay, math.log2(max(B, STRETCH_FLOOR))])


def _kind(target: str) -> str:
    return target if target in CAPS else target.split(".")[-1]


def candidates(patch: dict) -> list[str]:
    out = ["amp.level"]
    out += [f"filter{i}.cutoff" for i in range(1, len(patch.get("filters", [])) + 1)]
    for i, o in enumerate(patch.get("oscillators", []), 1):
        if o.get("type") == "physical":
            out += [f"osc{i}.hardness", f"osc{i}.brightness", f"osc{i}.decay"]
            if o.get("model", "string") == "string" and o.get("exciter") != "friction":
                out.append(f"osc{i}.stiffness")
        elif o.get("type") == "fm":
            out.append(f"osc{i}.index")
    if patch.get("envelopes", {}).get("amp", {}).get("sustain", 1.0) < 0.5:
        out.append("amp_env.decay")
    return out


def _render_keys(patch: dict, keys: list[int], hold_s: float, gap_s: float = 0.6, vel: float = 0.8,
                 extra: list | None = None) -> np.ndarray:
    """Features of the patch at each key (one note each), with extra modulation routes (a probe macro at 1)."""
    from .schema import Note, Patch
    from .studio import _render_fast
    p = json.loads(json.dumps(patch))
    if extra:
        macros = p.setdefault("macros", [])
        if len(macros) >= 4:
            raise ValueError("the patch uses all 4 macros: free one to fit key tracking")
        macros.append({"name": "Probe", "value": 1.0})
        p.setdefault("modulation", []).extend({**r, "source": f"macro{len(macros)}"} for r in extra)
    step = hold_s + gap_s
    y = _render_fast(Patch.model_validate(p), [Note(note=k, start=i * step, dur=hold_s, vel=vel)
                                               for i, k in enumerate(keys)], 120.0, None)
    L = int(step * SR)
    return np.array([features(y[:, i * L:(i + 1) * L], k) for i, k in enumerate(keys)])


def _slopes(D: np.ndarray, octs: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Per-octave slope of each feature over the keys where it was measured: the median of the slopes between
    every pair of keys (Theil-Sen), so a few keys of another regime (a piano's wound bass strings) don't flatten
    the trend of the rest."""
    out = np.zeros(D.shape[1])
    for j in range(D.shape[1]):
        m = np.flatnonzero(ok[:, j])
        if len(m) < 3:
            continue
        sl = [(D[b, j] - D[a, j]) / (octs[b] - octs[a]) for i, a in enumerate(m) for b in m[i + 1:]
              if octs[b] != octs[a]]
        out[j] = float(np.median(sl)) if sl else 0.0
    return out


def fit(patch: dict, recorded: dict[int, np.ndarray], vel: float = 0.8, hold_s: float = 2.0) -> dict:
    """Key routes on `patch` that make it change across the keyboard as the recorded notes do. recorded: key ->
    a stereo note at the engine rate."""
    keys = sorted(recorded)
    if len(keys) < 3:
        raise ValueError("key tracking needs notes at 3 or more keys")
    octs = (np.array(keys) - 60) / 12.0
    R = np.array([features(recorded[k], k) for k in keys])
    P0 = _render_keys(patch, keys, hold_s, vel=vel)
    # inharmonicity counts only where both are measurably stretched (else it's under the floor, not a value)
    floor = math.log2(STRETCH_FLOOR) + 1e-9
    ok = ~(np.isnan(R) | np.isnan(P0))
    ok[:, 3] &= (R[:, 3] > floor) & (P0[:, 3] > floor)
    want = _slopes(R - P0, octs, ok)
    usable = ok.sum(0) >= 3
    names = candidates(patch)
    cols = []
    for t in names:
        d = NUDGE[_kind(t)]
        hi = _render_keys(patch, keys, hold_s, vel=vel, extra=[{"target": t, "amount": d}])
        lo = _render_keys(patch, keys, hold_s, vel=vel, extra=[{"target": t, "amount": -d}])
        g = (hi - lo) / (2 * d)
        g[:, 3] = np.where(ok[:, 3], g[:, 3], np.nan)
        cols.append(np.nan_to_num(np.nanmean(g, axis=0)))
    J = np.array(cols).T if cols else np.zeros((4, 0))  # feature change per unit of each target (a key route of
    # amount a adds a x octaves to the target, so the same J maps route amounts to feature slopes)
    cap = np.array([CAPS[_kind(t)] for t in names])
    rhs = np.where(usable, want / JND, 0.0)
    A = J / JND[:, None]
    a = lsq_linear(A, rhs, bounds=(-cap, cap)).x if len(names) else np.zeros(0)
    routes = [{"source": "key", "target": t, "amount": round(float(v), 3)} for t, v in zip(names, a)
              if np.abs(A[:, names.index(t)] * v).max() >= 0.3]
    out = json.loads(json.dumps(patch))
    mods = out.setdefault("modulation", [])
    for r in routes:  # a target the patch already tracks gets its route adjusted (the amount added)
        old = next((m for m in mods if m.get("source") == "key" and m.get("target") == r["target"]
                    and not m.get("via")), None)
        r["base"] = old["amount"] if old else 0.0
        if old is None:
            mods.append({"source": "key", "target": r["target"], "amount": r["amount"]})
    report = {"keys": keys, "wanted_slopes": _named(want, usable)}
    got = A @ a
    short = [FEATURES[f] for f in range(4) if usable[f] and abs(rhs[f]) >= 1 and abs(got[f]) < 0.5 * abs(rhs[f])]
    if routes:
        # one correction: scale each route by its main feature's achieved slope
        _apply(out, routes)
        P1 = _render_keys(out, keys, hold_s, vel=vel)
        achieved = _slopes(P1 - P0, octs, ok)
        for r in routes:
            j = names.index(r["target"])
            f = int(np.argmax(np.abs(A[:, j] * a[j])))
            if abs(achieved[f]) > 1e-9 and np.sign(achieved[f]) == np.sign(want[f]):
                g = min(max(want[f] / achieved[f], 1 / 3), 3.0)
                r["amount"] = round(float(np.clip(r["amount"] * g, -cap[j], cap[j])), 3)
        _apply(out, routes)
        P2 = _render_keys(out, keys, hold_s, vel=vel)
        report["slopes_after"] = _named(_slopes(P2 - P0, octs, ok), usable)
        report["per_key"] = {int(k): {"recorded": _named(R[i], usable), "before": _named(P0[i], usable),
                                      "after": _named(P2[i], usable)} for i, k in enumerate(keys)}
    if short:
        report["not_reached"] = short
    routes = [{"source": "key", "target": r["target"], "amount": round(r["base"] + r["amount"], 3),
               **({"was": r["base"]} if r["base"] else {})} for r in routes]
    return {"patch": out, "routes": routes, "report": report}


def _apply(patch: dict, routes: list) -> None:
    """Set each key route's amount in the patch to its base (an existing route's) plus the fitted change."""
    for r in routes:
        m = next(m for m in patch["modulation"] if m.get("source") == "key" and m.get("target") == r["target"]
                 and not m.get("via"))
        m["amount"] = round(r["base"] + r["amount"], 3)


def _named(v: np.ndarray, usable: np.ndarray) -> dict:
    return {f: round(float(x), 3) for f, x, u in zip(FEATURES, v, usable) if u}


def instrument_notes(instrument: str, vel: float = 0.8, step: int = 1) -> dict[int, np.ndarray]:
    """One note per sampled key of a sampler instrument in the store: each attack zone at its own root (no
    pitch shifting), in the velocity layer that holds `vel`. step: use every step-th root."""
    from scipy.signal import resample_poly

    from . import samples
    zs = [z for z in samples.load_zones(instrument)
          if z.trigger == "attack" and z.lo_vel <= vel <= z.hi_vel and float(z.root).is_integer()]
    by_root = {}
    for z in zs:
        by_root.setdefault(int(z.root), z)
    out = {}
    for k in sorted(by_root)[::step]:
        z = by_root[k]
        w = samples.load(z.sample)
        x = w.data[:, z.offset:z.offset + int(4 * w.sr)]
        if x.shape[0] == 1:
            x = np.vstack([x, x])
        if w.sr != SR:
            x = resample_poly(x, SR, int(round(w.sr)), axis=1)
        out[k] = np.asarray(x[:2], dtype=np.float64)
    return out


def demo_wavs(notes: dict[int, np.ndarray], patch: dict, out_dir, name: str, vel: float = 0.8,
              step: float = 1.3) -> dict:
    """An octave run (every sampled key 12 apart, from the lowest), at -20 LUFS: the instrument and the patch."""
    from pathlib import Path

    from scipy.io import wavfile

    from .analysis import loudness_lufs
    from .schema import Note, Patch
    from .studio import _render_fast
    ks = sorted(notes)
    keys = [k for k in ks if (k - ks[0]) % 12 == 0][:8] or ks[:8]
    rec = np.zeros((2, int(SR * (len(keys) * step + 2))))
    fade = np.linspace(1, 0, int(0.1 * SR))
    for i, k in enumerate(keys):
        h = notes[k][:, :int((step - 0.05) * SR)].copy()
        h[:, -min(len(fade), h.shape[1]):] *= fade[-min(len(fade), h.shape[1]):]
        s = int(i * step * SR)
        rec[:, s:s + h.shape[1]] += h
    syn = _render_fast(Patch.model_validate(patch), [Note(note=k, start=i * step, dur=step - 0.15, vel=vel)
                                                     for i, k in enumerate(keys)], 120.0, None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for tag, y in (("instrument", rec), ("patch", syn)):
        y = y * 10 ** ((-20 - loudness_lufs(y, SR)) / 20)
        f = out_dir / f"keys-{name}-{tag}.wav"
        wavfile.write(f, SR, y.T.astype(np.float32))
        paths[f"{tag}_wav"] = str(f)
    return paths
