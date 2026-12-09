"""Reverb from recordings: fit a reverb effect so a patch's sound in its room matches a recording's.

A recording in a room carries two cues the patch must match: how each octave band's level falls over time (the
tail, its length and its damping of the highs), and how unlike each other the two channels become (a room's
diffuse sound is uncorrelated between the ears; a dry, close source is not). The second keeps a source's own long
decay from being taken for reverb. The patch is played dry (its reverbs off) and with a reverb whose decay, mix,
damping, predelay and size are searched (random draws, then a local search) to bring both cues to the
recording's. Cells near the recording's floor (noise, or a fade at the end of the file) are left out."""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.optimize import minimize
from scipy.signal import stft

from .engine import SR

EDGES = np.geomspace(88.0, 11314.0, 8)
"""Octave bands centred 125 Hz-8 kHz."""
TIMES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.65, 0.9, 1.2, 1.6, 2.0, 2.6, 3.4)
"""Seconds after the onset at which each band is read."""
CELL_S = 0.08
RANGE_DB = 50.0
"""Cells further than this under the recording's loudest cell are left out (floor, fades)."""
CLIP_DB = 20.0
COH_DB = 12.0
"""A full step in the channels' coherence (0..1) counts as this many dB."""
PARAMS = (("decay_s", 0.2, 15.0, True), ("mix", 0.0, 1.0, False), ("damping_hz", 1000.0, 20000.0, True),
          ("predelay_ms", 0.0, 120.0, False), ("size", 0.0, 1.0, False))
DRAWS = 40
DEMO_S = 5.0
"""Demo WAVs are cut to this many seconds from the onset (faded out at the end)."""
EVALS = 200


def _onset(y: np.ndarray) -> int:
    a = np.abs(y).max(0)
    return int(np.argmax(a > 0.1 * a.max()))


def measure(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Band levels (dB re the loudest cell) and the channels' coherence (0..1) at TIMES x bands (nan past the end)."""
    y = np.asarray(y, float)
    if y.ndim == 1 or y.shape[0] == 1:
        y = np.vstack([y.reshape(-1), y.reshape(-1)])
    y = y[:, _onset(y):]
    n = int(CELL_S * SR)
    nb = len(EDGES) - 1
    L = np.full((len(TIMES), nb), np.nan)
    C = np.full((len(TIMES), nb), np.nan)
    for i, t in enumerate(TIMES):
        s = y[:, int(t * SR):int(t * SR) + n]
        if s.shape[1] < n:
            break
        f, _, Z = stft(s, SR, nperseg=1024, noverlap=768)
        P = np.abs(Z) ** 2
        X = Z[0] * np.conj(Z[1])
        for b in range(nb):
            sel = (f >= EDGES[b]) & (f < EDGES[b + 1])
            p0, p1 = P[0][sel].sum(), P[1][sel].sum()
            L[i, b] = 10 * math.log10(p0 + p1 + 1e-30)
            C[i, b] = abs(X[sel].sum()) / math.sqrt(p0 * p1 + 1e-60)
    return L - np.nanmax(L), C


def distance(R: tuple, Q: tuple) -> float:
    """Mean over the recording's cells within RANGE_DB of its loudest: |level difference| (clipped) and
    COH_DB x |coherence difference|."""
    RL, RC = R
    QL, QC = Q
    use = np.isfinite(RL) & np.isfinite(QL) & (RL > -RANGE_DB)
    if not use.any():
        return 0.0
    lv = np.abs(np.clip(RL[use] - QL[use], -CLIP_DB, CLIP_DB))
    co = COH_DB * np.abs(RC[use] - QC[use])
    return float(np.mean(lv + co))


def _dry(patch: dict) -> dict:
    p = json.loads(json.dumps(patch))
    for fx in p.get("fx", []):
        if fx.get("type") == "reverb":
            fx["mix"] = 0.0
    p["modulation"] = [m for m in p.get("modulation", []) if not str(m.get("target", "")).startswith("fx")]
    return p


def _slot(patch: dict) -> tuple[dict, int]:
    """The patch with a reverb to fit: its first reverb (others off), or one added at the end."""
    p = json.loads(json.dumps(patch))
    fx = p.setdefault("fx", [])
    idx = [i for i, f in enumerate(fx) if f.get("type") == "reverb"]
    if idx:
        for i in idx[1:]:
            fx[i]["mix"] = 0.0
        i = idx[0]
        fx[i]["shimmer"] = 0.0
        return p, i
    if len(fx) >= 8:
        raise ValueError("the patch has 8 effects and no reverb: remove one to make room")
    fx.append({"type": "reverb", "decay_s": 2.0, "size": 0.7, "predelay_ms": 10.0, "damping_hz": 6000.0,
               "width": 1.0, "mix": 0.0})
    return p, len(fx) - 1


def render(patch: dict, key: int, vel: float, hold_s: float, seconds: float) -> np.ndarray:
    from .schema import Note, Patch
    from .studio import _render_fast
    p = json.loads(json.dumps(patch))
    p["modulation"] = [m for m in p.get("modulation", []) if not str(m.get("source", "")).startswith("note_random")]
    y = _render_fast(Patch.model_validate(p), [Note(note=key, start=0.0, dur=hold_s, vel=vel)], 120.0, None)
    return y[:, :int(seconds * SR)]


def _params(max_decay_s: float | None = None, max_mix: float | None = None,
            max_predelay_ms: float | None = None) -> tuple:
    """PARAMS with their upper ends lowered where asked."""
    tops = {"decay_s": (max_decay_s, 0.25, 15.0), "mix": (max_mix, 0.05, 1.0),
            "predelay_ms": (max_predelay_ms, 1.0, 120.0)}
    out = []
    for k, lo, hi, lg in PARAMS:
        t = tops.get(k, (None,))[0]
        out.append((k, lo, float(np.clip(t, tops[k][1], tops[k][2])) if t is not None else hi, lg))
    return tuple(out)


def _apply(p: dict, i: int, u, params=PARAMS) -> dict:
    q = json.loads(json.dumps(p))
    for (k, lo, hi, lg), x in zip(params, u):
        x = float(np.clip(x, 0.0, 1.0))
        q["fx"][i][k] = round(lo * (hi / lo) ** x if lg else lo + x * (hi - lo), 4)
    return q


def _to_u(p: dict, i: int, params=PARAMS) -> np.ndarray:
    u = []
    for k, lo, hi, lg in params:
        v = float(np.clip(p["fx"][i].get(k, lo), lo, hi))
        u.append(math.log(v / lo) / math.log(hi / lo) if lg else (v - lo) / (hi - lo))
    return np.array(u)


def fit(patch: dict, recorded: np.ndarray, key: int = 60, vel: float = 1.0, hold_s: float = 0.5,
        seed: int = 0, max_decay_s: float | None = None, max_mix: float | None = None,
        max_predelay_ms: float | None = None) -> dict:
    """Fit a reverb so `patch` played at `key` matches the recording (stereo, engine rate) in its room. Returns the
    patch (its first reverb set, or one added; macros routed to that reverb's mix keep their routes), the reverb's
    settings, the distance dry / before / after, and per band the tail's fall (dB/s) and the channels' coherence for
    the recording, the patch dry and the patch fitted. max_decay_s / max_mix / max_predelay_ms cap the search: on
    the Salamander piano, uncapped, the reverb stood in for a string that died too fast (10.7 s: "a big hall"),
    and capped at 0.8 s alone it went fully wet, dark and 110 ms late; with mix <= 0.4 and predelay <= 20 ms it
    found the short stereo space that brought the piano's fullness back."""
    rec = np.asarray(recorded, float)
    if rec.ndim == 1:
        rec = np.vstack([rec, rec])
    seconds = min(rec.shape[1] / SR - _onset(rec) / SR, TIMES[-1] + CELL_S + 0.05)
    R = measure(rec)
    mono = bool(np.nanmin(R[1][R[0] > -RANGE_DB]) > 0.98) if (R[0] > -RANGE_DB).any() else True
    base, i = _slot(patch)
    params = _params(max_decay_s, max_mix, max_predelay_ms)
    for k, lo, hi, _ in params:  # the starting reverb within the limits
        base["fx"][i][k] = float(np.clip(base["fx"][i].get(k, lo), lo, hi))
    secs = seconds + 0.1

    def score_p(p):
        return distance(R, measure(render(p, key, vel, hold_s, secs)))

    dry = _dry(base)
    s_dry = score_p(dry)
    u0 = _to_u(base, i, params)
    s0 = score_p(base)
    seen = []

    def f(u):
        if (np.asarray(u) < -0.02).any() or (np.asarray(u) > 1.02).any():
            return 1e3
        s = score_p(_apply(base, i, u, params))
        seen.append((s, np.clip(u, 0, 1)))
        return s

    rng = np.random.default_rng(seed)
    draws = [u0] + list(rng.uniform(0, 1, (DRAWS, len(params))))
    ds = [f(u) for u in draws]
    starts = [draws[int(j)] for j in np.argsort(ds)[:2]]
    for st in starts:
        simplex = np.clip(st + 0.1 * np.vstack([np.zeros(len(params)), np.eye(len(params))]), 0, 1)
        minimize(f, st, method="Nelder-Mead", options={"maxfev": EVALS, "initial_simplex": simplex})
    s_best, u_best = min(seen, key=lambda t: t[0])
    out = _apply(base, i, u_best, params) if s_best < min(s0, s_dry) else (base if s0 <= s_dry else dry)
    s_after = min(s_best, s0, s_dry)

    def summary(M):
        L, C = M
        rows = {}
        for b in range(len(EDGES) - 1):
            hz = int(round(math.sqrt(EDGES[b] * EDGES[b + 1]), -1))
            ok = np.isfinite(L[:, b]) & (R[0][:, b] > -RANGE_DB) & (np.array(TIMES) >= 0.2)
            t = np.array(TIMES)[ok]
            fall = float(-np.polyfit(t, L[ok, b], 1)[0]) if ok.sum() >= 3 else None
            rows[hz] = {"fall_db_s": round(fall, 1) if fall is not None else None,
                        "coherence": round(float(np.nanmean(C[ok, b])), 2) if ok.any() else None}
        return rows

    Q_dry = measure(render(dry, key, vel, hold_s, secs))
    Q_out = measure(render(out, key, vel, hold_s, secs))
    rec_rows, dry_rows, out_rows = summary(R), summary(Q_dry), summary(Q_out)
    bands = {hz: {"recording": rec_rows[hz], "dry": dry_rows[hz], "fitted": out_rows[hz]} for hz in rec_rows}
    rv = out["fx"][i] if out is not dry else None
    notes = []
    if mono:
        notes.append("the recording is mono (both channels the same): the reverb is judged by its tail alone, so a "
                     "long decay of the source itself may be taken for room")
    if rv is None or rv.get("mix", 0) < 0.03 or s_dry - s_after < 0.3:
        notes.append("the recording sounds dry: no reverb improved the match")
    return {"patch": out, "report": {
        "reverb": {k: rv[k] for k, *_ in params} if rv else None, "fx_index": i + 1,
        "distance": {"dry": round(s_dry, 2), "before": round(s0, 2), "after": round(s_after, 2)},
        "bands": bands, "notes": notes,
        "distance_is": "mean |dB| over octave bands x time of the levels, plus 12 dB per unit of coherence"}}


def demo_wavs(recorded: np.ndarray, patch: dict, fitted: dict, key: int, vel: float, hold_s: float, out_dir,
              name: str) -> dict:
    """The recording, the patch dry and the patch with the fitted reverb, each at -20 LUFS."""
    from pathlib import Path

    from scipy.io import wavfile

    from .analysis import loudness_lufs
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = np.asarray(recorded, float)
    if rec.ndim == 1:
        rec = np.vstack([rec, rec])
    on = _onset(rec)
    secs = min(rec.shape[1] - on, int(DEMO_S * SR)) / SR
    rec = rec[:, on:on + int(secs * SR)]
    ys = {"recording": rec, "dry": render(_dry(_slot(patch)[0]), key, vel, hold_s, secs),
          "fitted": render(fitted, key, vel, hold_s, secs)}
    n = int(secs * SR)
    fade = np.linspace(1.0, 0.0, int(0.3 * SR))
    for k, y in ys.items():  # one length for all (a long recording would hold the others back), faded out
        y = np.pad(y, ((0, 0), (0, max(0, n - y.shape[1]))))[:, :n].copy()
        y[:, -len(fade):] *= fade
        ys[k] = y
    ys = {k: y * 10 ** ((-20 - loudness_lufs(y, SR)) / 20) for k, y in ys.items()}
    pk = max(float(np.abs(y).max()) for y in ys.values())
    g = 0.98 / pk if pk > 0.98 else 1.0  # one gain for all: they stay at matched loudness
    paths = {}
    for tag, y in ys.items():
        p = out_dir / f"reverb-{name}-{tag}.wav"
        wavfile.write(p, SR, np.ascontiguousarray((y * g).T.astype(np.float32)))
        paths[f"{tag}_wav"] = str(p)
    return paths
