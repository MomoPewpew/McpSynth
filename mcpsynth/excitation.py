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
B_MAX = 0.002
"""The largest stretch coefficient a partial walk will fit (a piano's top treble ~0.001; C1's walk once ran to
0.08 on weak peaks and read partials 2-5 at 2.24, 5.05, 7.07 and 9.7 times the fundamental)."""
STRETCH_FROM_DB = 30.0
"""The stretch is fitted from the partials within this of the strongest found so far."""

# A friction bow (a sustained, vibrato note) is measured differently: blind rounds on a solo violin (VSCO-2-CE,
# 2026-12-13, PLUGIN_PLAN milestone 44) found the synth's per-note brightness shape wrong (the real notes with the
# synth's levels sank to the synth's rank), but the exact real pattern held static sounded worse than none (on a
# real violin vibrato drags every partial across the body's peaks; frozen, the detail is a filter). Each key's
# smooth trend over its harmonics, per channel, was the only change that moved the synth up a tier.
BOW_WIN = (0.35, 2.0)
"""Seconds after the onset read on a bowed note: its held part (the stroke's start excluded)."""
BOW_FMAX = 16000.0
"""Bowed notes are measured up to here: the synth's string had 7-12 dB too much 8-16 kHz (heard as fuzz)."""
BOW_BAND = 0.4
"""Each harmonic's energy is summed within this many fundamentals of it (vibrato smears a peak, not a band)."""
BOW_FLOOR_DB = 10.0
"""Harmonics less than this over the energy between harmonics are left out."""
BOW_DEG = 2
"""The trend: a polynomial of this degree in log2(harmonic number), fitted to the level differences weighted by the
square root of the recording's harmonic amplitudes. (Weighted by the amplitude itself, one or two strong
harmonics steer the curve: up to 26 dB off on G3's top harmonics, and blind it lost to no table at all.)"""
BOW_HOLD, BOW_STEP = 2.4, 3.0
BOW_TAKES = 5
"""A patch with bow_noise is measured over this many takes per key (the median level of each harmonic): the noise
is drawn per note and now and then knocks a note into another way of vibrating (on E5, 2 of 6 takes: up to 10 dB
apart at some harmonics; the rest agree within 0.2 dB, as with no noise). The median is the usual one."""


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
        sel = np.where(np.abs(f - pred) < 0.2 * f0)[0]
        if not len(sel):
            continue
        j = sel[np.argmax(S[sel])]
        got[k] = (f[j], S[j])
        if len(got) >= 3:
            # the stretch from the strong partials only (a weak one is often another peak), within a piano's range
            top = max(v[1] for v in got.values())
            strong = {kk: v for kk, v in got.items() if v[1] > top * 10 ** (-STRETCH_FROM_DB / 20)}
            if len(strong) >= 3:
                kk = np.array(list(strong), float)
                ff = np.array([v[0] for v in strong.values()])
                sol, *_ = np.linalg.lstsq(np.c_[kk ** 2, kk ** 4], ff ** 2, rcond=None)
                if sol[0] > 0:
                    g2, B2 = float(np.sqrt(sol[0])), float(sol[1] / sol[0])
                    if abs(g2 / f0 - 1) < 0.03:  # a fit far off the key's pitch has latched onto other peaks
                        g, B = g2, min(max(0.0, B2), B_MAX)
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


def _bows(patch: dict) -> list[int]:
    return [i for i, o in enumerate(patch.get("oscillators", []))
            if o.get("type") == "physical" and o.get("exciter") == "friction"]


def bow_levels(x: np.ndarray, f0: float) -> dict:
    """{k: dB} of a sustained note's harmonics over BOW_WIN: each harmonic's energy within BOW_BAND fundamentals of
    k f0, kept when BOW_FLOOR_DB over the energy between harmonics."""
    m = np.asarray(x, float)
    a = np.abs(m)
    if not a.max() > 0:
        return {}
    o = int(np.argmax(a > 0.03 * a.max()))
    seg = m[o + int(BOW_WIN[0] * SR):o + int(BOW_WIN[1] * SR)]
    if len(seg) < int(0.3 * SR):
        return {}
    P = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), NFFT)) ** 2
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    out = {}
    for k in range(1, 400):
        if (k + BOW_BAND) * f0 > min(BOW_FMAX, 0.45 * SR):
            break
        e = P[np.abs(f - k * f0) < BOW_BAND * f0].sum()
        gap = P[np.abs(f - (k + 0.5) * f0) < 0.08 * f0]
        floor = gap.mean() * (2 * BOW_BAND / 0.16) if len(gap) else 0.0
        if e > floor * 10 ** (BOW_FLOOR_DB / 10):
            out[k] = 10 * np.log10(e + 1e-30)
    return out


def _bow_avg(xs: list, f0: float, ch: int | None) -> dict:
    """bow_levels over several takes: each harmonic's median level (measured in most takes)."""
    ls = [bow_levels(_pick(x, ch), f0) for x in xs]
    ks = {k for k in set().union(*ls) if sum(k in l for l in ls) * 2 > len(ls)} if ls else set()
    return {k: float(np.median([l[k] for l in ls if k in l])) for k in ks}


def _render_takes(patch: dict, keys: list[int], vel: float, takes: int) -> dict:
    """{key: [take, ...]}: each key rendered `takes` times (each a new note, so a new rosin draw)."""
    seq = [k for _ in range(takes) for k in keys]
    from .schema import Note, Patch
    from .studio import _render_fast
    pv = Patch.model_validate(patch)
    L = int(BOW_STEP * SR)
    per = max(1, int(55 // BOW_STEP))
    out = {k: [] for k in keys}
    for b in range(0, len(seq), per):
        ks = seq[b:b + per]
        y = _render_fast(pv, [Note(note=k, start=i * BOW_STEP, dur=BOW_HOLD, vel=vel) for i, k in enumerate(ks)],
                         120.0, None)
        for i, k in enumerate(ks):
            out[k].append(y[:, i * L:(i + 1) * L])
    return out


def _bow_corr(R: dict, P: dict) -> float | None:
    ks = sorted(set(R) & set(P))
    if len(ks) < 4:
        return None
    a = np.maximum([R[k] for k in ks], max(R[k] for k in ks) - 50)
    b = np.maximum([P[k] for k in ks], max(P[k] for k in ks) - 50)
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def _bow_table(notes: dict, syn: dict, ch: int | None) -> tuple[list, list]:
    """Each key's smooth trend of (recording - patch) over its harmonics, levels included (fit takes the common
    offset out); rows carry `gain`, what the curve does to the note's energy (dB)."""
    table, rows = [], []
    for k in sorted(notes):
        f0 = 440 * 2 ** ((k - 69) / 12)
        R, P = bow_levels(_pick(notes[k], ch), f0), _bow_avg(syn[k], f0, ch)
        ks = sorted(set(R) & set(P))
        if len(ks) < 2:
            continue
        row = {"key": k, "channel": {0: "left", 1: "right", None: "mid"}[ch], "harmonics": len(ks),
               "before": _bow_corr(R, P)}
        rows.append(row)
        d = np.array([R[j] - P[j] for j in ks])
        lh = np.log2(np.array(ks, float))
        w = 10 ** ((np.array([R[j] for j in ks]) - max(R.values())) / 40) + 0.05
        deg = min(BOW_DEG, len(ks) - 2)
        tr = np.polyval(np.polyfit(lh, d, deg, w=w), lh) if deg >= 1 else np.full(len(ks), np.average(d, weights=w))
        pw = 10 ** (np.array([P[j] for j in ks]) / 10)
        row["gain"] = float(10 * np.log10(np.sum(pw * 10 ** (tr / 10)) / np.sum(pw)))
        table.append({"key": k, "points": [[float(j), float(v)] for j, v in zip(ks, tr)][:MAX_POINTS]})
    return table, rows


def _render(patch: dict, keys: list[int], vel: float, hold_s: float = 0.6, step: float = 0.8) -> dict:
    """Each key rendered alone (hold_s held, step apart in batches): {key: (2, step s)}."""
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


def _channel(osc: dict) -> int | None:
    """The recording channel an oscillator is fitted to: left (0) or right (1) when panned past halfway (the twin
    strings of a stereo piano), else both (None: their mean)."""
    pan = float(osc.get("pan", 0.0))
    return 0 if pan <= -0.5 else 1 if pan >= 0.5 else None


def _pick(x: np.ndarray, ch: int | None) -> np.ndarray:
    return x.mean(0) if ch is None else x[ch]


def _table(notes: dict, syn: dict, ch: int | None) -> tuple[list, list]:
    table, rows = [], []
    for k in sorted(notes):
        f0 = 440 * 2 ** ((k - 69) / 12)
        R, P = partial_levels(_pick(notes[k], ch), f0), partial_levels(_pick(syn[k], ch), f0)
        noise = R.pop("noise", (0, -400))[1]
        P.pop("noise", None)
        top = max(v[1] for v in R.values()) if R else 0.0
        ks = sorted(j for j in set(R) & set(P) if R[j][1] > noise + ABOVE_NOISE_DB
                    and (R[j][0] * f0 < FLOOR_HZ or R[j][1] > top - FLOOR_DB))
        if len(ks) < 2:
            continue
        row = {"key": k, "channel": {0: "left", 1: "right", None: "mid"}[ch], "partials": 0, "before": _corr(R, P)}
        rows.append(row)
        if len(ks) < MIN_PARTIALS:
            table.append({"key": k, "points": [[1.0, 0.0]]})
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
        row["partials"] = len(pts)
    return table, rows


def _settle(tables: dict, rows: dict, centre: bool) -> None:
    """Bow tables keep the recording's balance between notes (the bow model's own is uneven: G3 5 dB too quiet, A4
    5 dB too loud, heard as "quieter"); one offset is taken out, per channel when centred (a player standing left
    of the microphones doesn't move the patch left), else shared by the channels."""
    g = {c: np.mean([r["gain"] for r in rows[c]]) for c in tables}
    if not centre:
        g = dict.fromkeys(g, np.mean(list(g.values())))
    for c, table in tables.items():
        for e in table:
            e["points"] = [[j, round(float(np.clip(v - g[c], -CLIP_DB, CLIP_DB)), 2)] for j, v in e["points"]]
        for r in rows[c]:
            r["gain"] = round(r["gain"] - float(g[c]), 1)


def fit(patch: dict, notes: dict[int, np.ndarray], vel: float = 0.6, centre: bool = True) -> dict:
    """The patch with an excitation table on each hammer oscillator, from recorded notes {key: (2, n)}; a per-key
    report of how well the partial pattern matches the recording before and after (correlation of the levels). A
    hammer panned left (right) past halfway is fitted to the recording's left (right) channel: the recording's
    stereo image (each microphone hears its own partial pattern) is the bass's "depth" (blind: the real partials
    in mono lost it; the synth's with the real image gained it)."""
    hs, bows = _hammers(patch), _bows(patch)
    if not hs and not bows:
        raise ValueError("the patch has no hammer or friction oscillator (physical, exciter 'hammer' or 'friction') "
                         "to shape")
    if hs and bows:
        raise ValueError("the patch has both hammers and friction bows: fit one kind at a time (a copy without the "
                         "other)")
    bowed = bool(bows)
    hs = bows or hs
    keys = sorted(notes)
    takes = BOW_TAKES if any(patch["oscillators"][i].get("bow_noise") for i in bows) else 1
    syn = _render_takes(_strip(patch), keys, vel, takes) if bowed else _render(_strip(patch), keys, vel)
    out = json.loads(json.dumps(patch))
    chans = {i: _channel(patch["oscillators"][i]) for i in hs}
    rows, notes_out = [], []
    order = sorted(set(chans.values()), key=lambda c: -1 if c is None else c)
    made = {c: (_bow_table if bowed else _table)(notes, syn, c) for c in order}
    if not all(t for t, _ in made.values()):
        raise ValueError("no key had partials to compare (are the notes pitched?)")
    if bowed:
        _settle({c: t for c, (t, _) in made.items()}, {c: r for c, (_, r) in made.items()}, centre)
    for ch in order:
        table, r = made[ch]
        rows += r
        for i in hs:
            if chans[i] == ch:
                out["oscillators"][i]["excitation"] = table
                notes_out.append(f"excitation set on osc{i + 1} (fitted to the recording's "
                                 f"{ {0: 'left channel', 1: 'right channel', None: 'mid'}[ch] })")
    rk = sorted({r["key"] for r in rows})
    after = _render_takes(out, rk, vel, takes) if bowed else _render(out, rk, vel)
    for r in rows:
        f0 = 440 * 2 ** ((r["key"] - 69) / 12)
        ch = {"left": 0, "right": 1, "mid": None}[r["channel"]]
        if bowed:
            r["after"] = _bow_corr(bow_levels(_pick(notes[r["key"]], ch), f0), _bow_avg(after[r["key"]], f0, ch))
        else:
            r["after"] = _corr(*(_partials(_pick(x, ch), f0) for x in (notes[r["key"]], after[r["key"]])))
    return {"patch": out, "keys": rows, "notes": notes_out}


# A blown tube (a steady note without much vibrato) keeps the exact pattern. Blind rounds on a trumpet (VSCO-2-CE,
# 2026-12-13, PLUGIN_PLAN milestone 47): the recording with the synth's levels sank to the bottom tier; on the synth
# each harmonic's own level beat the smooth trend by a tier, and the recorded start of each harmonic added up to two
# more. Of that start, each harmonic's course over a few knots was enough; the loudness curve alone did nothing, and
# another note's start was worse than none.
BLOWN_HOLD, BLOWN_STEP = 2.2, 2.8
BLOWN_WIN = (0.6, 2.0)
"""Seconds after the onset read as the held sound (the start blooms until ONSET_KNOTS' last)."""
BLOWN_FLOOR_DB = 60.0
"""Harmonics this far under the recording's strongest are left out."""
ONSET_CLIP_DB = 24.0


def _lp(x, hz):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(2, hz / (SR / 2), output="sos"), x, axis=-1)


def tubes(patch: dict) -> list[int]:
    return [i for i, o in enumerate(patch.get("oscillators", []))
            if o.get("type") == "physical" and o.get("model") == "tube"]


def harmonic_env(m: np.ndarray, f0: float, n: int) -> np.ndarray:
    """Loudness over time of harmonics 1..n of a held note (mono, from its onset): each followed along the note's
    pitch (read from the strongest of the first three) through a 40 Hz lowpass."""
    P = int(0.25 * SR)  # the zero-phase lowpasses ring at hard edges
    m = np.pad(m, (P, P))
    t = np.arange(len(m)) / SR
    best = (-1.0, 1, None)
    for h in (1, 2, 3):
        c = m * np.exp(-2j * np.pi * h * f0 * t)
        b = _lp(c.real, f0 * 0.3) + 1j * _lp(c.imag, f0 * 0.3)
        e = float(np.abs(b).mean())
        if e > best[0]:
            best = (e, h, b)
    _, h, b = best
    f = _lp(h * f0 + np.gradient(np.unwrap(np.angle(b))) * SR / (2 * np.pi), 25) / h
    k = P + int(0.08 * SR)
    f[:k] = f[-k:] = np.median(f[k:-k])  # the onset's track is noise
    ph = 2 * np.pi * np.cumsum(f) / SR
    out = []
    for h in range(1, n + 1):
        c = m * np.exp(-1j * h * ph)
        bw = min(40.0, 0.35 * f0)
        out.append(2 * np.hypot(_lp(c.real, bw), _lp(c.imag, bw))[P:-P])
    return np.array(out)


def _blown_note(x: np.ndarray, f0: float) -> tuple:
    """({k: held level dB}, colour): colour[j][k-1] = harmonic k's dB over its held level at onset knot j, the whole
    note's own course (weighted by its held levels) taken out."""
    from .engine import ONSET_KNOTS
    m = x.mean(0) if x.ndim == 2 else x
    e = np.sqrt(np.maximum(_lp(m ** 2, 100), 0))
    o = int(np.argmax(e > 0.03 * e.max()))
    m = m[o:o + int((BLOWN_WIN[1] + 0.05) * SR)]
    if len(m) < int((BLOWN_WIN[0] + 0.4) * SR):
        return {}, None
    E = harmonic_env(m, f0, max(1, min(MAX_POINTS, int(min(BOW_FMAX, 0.45 * SR) / f0) - 1)))
    held = np.sqrt((E[:, int(BLOWN_WIN[0] * SR):int(BLOWN_WIN[1] * SR)] ** 2).mean(1))
    if not held.max() > 0:
        return {}, None
    lv = 20 * np.log10(np.maximum(held, 1e-12))
    r = int(0.01 * SR)
    at = [E[:, max(0, int(t * SR) - r):int(t * SR) + r].mean(1) for t in ONSET_KNOTS[:-1]]
    rel = np.array([20 * np.log10(np.maximum(a / np.maximum(held, 1e-12), 1e-3)) for a in at])
    return {k + 1: float(v) for k, v in enumerate(lv) if v > lv.max() - BLOWN_FLOOR_DB}, rel


def _course(rel: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.sum(weights * 10 ** (rel[:, :len(weights)] / 10), axis=1) / np.sum(weights))


def fit_blown(patch: dict, layers: dict[float, dict[int, np.ndarray]]) -> dict:
    """The patch with an excitation table on each tube or bow: per velocity layer {vel: {key: (2, n)}} and key, each
    harmonic's held level and how it gets there. One offset is taken out of the loudest layer (the recording's
    balance between notes stays); softer layers get each key's energy from it, as velocity already sets loudness.
    Oscillators panned past halfway are fitted to that side of the recording, each side centred. Bows get the held
    levels only: their string starts each note its own way (tongue 0: slow and uneven, as a violin's)."""
    driven = tubes(patch) or _bows(patch)
    if not driven or _hammers(patch) or (tubes(patch) and _bows(patch)):
        raise ValueError("fit one kind at a time: a patch with blown tubes, or with bows, and nothing hammered")
    chans = {i: _channel(patch["oscillators"][i]) for i in driven}
    bowed = not tubes(patch)
    bare = _strip(patch)
    for o in bare["oscillators"]:
        if "bow_noise" in o:
            o["bow_noise"] = 0.0  # (its random jitter now and then changes how a note vibrates: measure the usual way)
    syn = {vel: _render(bare, sorted(notes), vel, BLOWN_HOLD, BLOWN_STEP) for vel, notes in layers.items()}
    tables, rows = {}, []
    for ch in sorted(set(chans.values()), key=lambda c: -1 if c is None else c):
        tables[ch], r = _blown_table(layers, syn, ch)
        rows += r
    if bowed:  # blind on a violin, every fitted start (colour, loudness, or both) ranked under the string's own
        for table in tables.values():
            for e in table:
                e.pop("onset")
    out = json.loads(json.dumps(patch))
    for i in driven:
        out["oscillators"][i]["excitation"] = tables[chans[i]]
    from .audiomatch import LATE_MS, speaks_ms
    sides = {"left": 0, "right": 1, "mid": None}
    for vel, notes in layers.items():
        after = _render(out, sorted(notes), vel, BLOWN_HOLD, BLOWN_STEP)
        for r in rows:
            if r["vel"] == vel:
                k, ch = r["key"], sides[r["channel"]]
                f0 = 440 * 2 ** ((k - 69) / 12)
                r["after"] = _bow_corr(_blown_note(_pick(notes[k], ch), f0)[0], _blown_note(_pick(after[k], ch), f0)[0])
                r["speaks_ms"] = round(speaks_ms(after[k]))
    said = [f"excitation set on osc{i + 1}" for i in driven]
    slow = [r["key"] for r in rows if r["speaks_ms"] > 2 * LATE_MS]
    if slow:
        said.append(f"keys {sorted(set(slow))} take over {2 * LATE_MS:.0f} ms to sound after the key-down: they will "
                    f"feel late to play (tubes: raise tongue, or hardness, and fit again; bows: a shorter amp attack)")
    return {"patch": out, "keys": rows, "notes": said}


def _blown_table(layers: dict, syn: dict, ch: int | None) -> tuple[list, list]:
    table, rows, loud = [], [], {}
    for vel in sorted(layers, reverse=True):
        made = []
        for k in sorted(layers[vel]):
            f0 = 440 * 2 ** ((k - 69) / 12)
            (R, rr), (P, pr) = _blown_note(_pick(layers[vel][k], ch), f0), _blown_note(_pick(syn[vel][k], ch), f0)
            ks = sorted(set(R) & set(P))
            if len(ks) < 2:
                continue
            d = np.array([R[j] - P[j] for j in ks])
            w = np.array([10 ** (R[j] / 10) for j in ks])
            ix = np.array(ks) - 1
            rr, pr = rr[:, ix], pr[:, ix]
            pr[0] = pr[1]  # the synth is silent at the key-down: no colour to read yet
            on = np.clip((rr - _course(rr, w)[:, None]) - (pr - _course(pr, w)[:, None]), -ONSET_CLIP_DB, ONSET_CLIP_DB)
            gain = float(10 * np.log10(w.sum() / np.sum([10 ** (P[j] / 10) for j in ks])))
            made.append((k, ks, d, on, gain))
            rows.append({"key": k, "vel": vel, "channel": {0: "left", 1: "right", None: "mid"}[ch],
                         "harmonics": len(ks), "before": _bow_corr(R, P)})
        if not made:
            raise ValueError("no key had partials to compare (are the notes pitched and held for over a second?)")
        mean = float(np.mean([m[4] for m in made]))
        for k, ks, d, on, gain in made:
            if not loud:
                off = mean
            else:  # this key's energy as in the loudest layer
                near = min(loud, key=lambda q: abs(q - k))
                off = gain - loud[near]
            table.append({"key": k, "vel": vel, "points": [[float(j), round(float(np.clip(v - off, -40, 40)), 2)]
                                                           for j, v in zip(ks, d)],
                          "onset": [[round(float(v), 1) for v in row] for row in on]})
        loud = loud or {m[0]: m[4] - mean for m in made}
    table.sort(key=lambda e: (e["vel"], e["key"]))
    return table, rows
