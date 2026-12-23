"""Swap rounds: what gives a synth away on held notes (blown, bowed, sung)? Splits recorded notes into ingredients
(harmonics with their levels, onsets and pitch course; the noise between them), swaps one at a time with the
synth's, and lays every variant out as a note sequence for a blind round. Moved here from
tools/diagnose/ingredients.py (milestones 47-49), unchanged in what it computes.

The rebuild is the control: the recording summed back from its own ingredients. If it doesn't sound like the
original, the other variants prove nothing. The synth as it is rides along as the anchor. Every note is levelled to
the recording's, so the notes' balance is never what is being judged; releases are cut off."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import audiomatch
from .engine import SR

PRE = 0.02  # s kept before the onset
TAIL = 0.15  # s of fade after the note
ONSET_S = 0.6  # the part of the note that counts as its attack
SOFTEST_DB = -9  # soft takes are raised to this, so they can be judged beside the loud ones


def lp(x, hz):
    return sosfiltfilt(butter(2, hz / (SR / 2), output="sos"), x, axis=-1)


def stereo(y):
    y = np.atleast_2d(np.asarray(y, dtype=float).T)
    return np.vstack([y, y]) if y.shape[0] == 1 else y[:2]


def read(path):
    from scipy.io import wavfile
    sr, raw = wavfile.read(path)
    y = stereo(raw) / (np.iinfo(raw.dtype).max if raw.dtype.kind == "i" else 1.0)
    return y if sr == SR else resample_poly(y, SR // math.gcd(SR, sr), sr // math.gcd(SR, sr), axis=1)


def cut(y, n):
    """The note from just before its onset (3 % of its peak, over 5 ms), n samples long."""
    e = np.sqrt(np.maximum(lp(np.mean(y ** 2, axis=0), 100), 0))
    on = max(0, int(np.argmax(e > 0.03 * e.max())) - int(PRE * SR))
    y = y[:, on:on + n]
    return np.pad(y, ((0, 0), (0, n - y.shape[1])))


def track(y, f0):
    """f0(t), from the strongest of harmonics 1-3."""
    m = y.mean(0)
    t = np.arange(len(m)) / SR
    best = (-1, 1, None)
    for h in (1, 2, 3):
        c = m * np.exp(-2j * np.pi * h * f0 * t)
        b = lp(c.real, f0 * 0.3) + 1j * lp(c.imag, f0 * 0.3)
        e = np.mean(np.abs(b[int(0.2 * SR):]))
        if e > best[0]:
            best = (e, h, b)
    _, h, b = best
    f = lp(h * f0 + np.gradient(np.unwrap(np.angle(b))) * SR / (2 * np.pi), 25) / h
    k = int(0.08 * SR)
    f[:k] = np.median(f[k:int(0.3 * SR)])  # the onset's track is noise
    return f


def harmonics(y, f, nmax=None):
    """Complex envelopes (harmonic, channel, sample) along the pitch track, the residual, and the phase."""
    P = int(0.25 * SR)  # the zero-phase lowpasses ring at hard edges
    y = np.pad(y, ((0, 0), (P, P)))
    phase = 2 * np.pi * np.cumsum(np.pad(f, (P, P), mode="edge")) / SR
    f0 = float(np.median(f))
    nmax = nmax or int(min(16000, SR / 2 - 500) / f0)
    bw = min(40.0, 0.35 * f0)
    H, tot = [], np.zeros_like(y)
    for h in range(1, nmax + 1):
        c = y * np.exp(-1j * h * phase)
        z = 2 * (lp(c.real, bw) + 1j * lp(c.imag, bw))
        H.append(z[:, P:-P])
        tot += (z * np.exp(1j * h * phase)).real
    return np.array(H), (y - tot)[:, P:-P], phase[P:-P]


def tone(H, phase):
    out = np.zeros((2, H.shape[2]))
    for h, z in enumerate(H, 1):
        out += (z * np.exp(1j * h * phase)).real
    return out


def rms(x, a, b):
    return np.sqrt(np.mean(np.abs(x[..., int(a * SR):int(b * SR)]) ** 2, axis=-1))


def onset_shape(H, dur):
    """Each harmonic's loudness over time against its own held level, channels together."""
    e = np.sqrt(np.mean(np.abs(H) ** 2, axis=1))
    held = np.sqrt(np.mean(e[:, int(ONSET_S * SR):int(dur * SR)] ** 2, axis=1, keepdims=True))
    return lp(e, 30).clip(0) / np.maximum(held, 1e-12)


def variants(y, sy, f0, dur):
    f, fs = track(y, f0), track(sy, f0)
    H, res, ph = harmonics(y, f)
    S, sres, sph = harmonics(sy, fs, nmax=len(H))
    L, Ls = rms(H, ONSET_S, dur).mean(1), rms(S, ONSET_S, dur).mean(1)  # per harmonic
    to_synth = (Ls / np.maximum(L, 1e-12))[:, None, None]
    # the synth plays at any level: match the held tones before noise or levels are swapped
    g = np.sqrt(np.sum(L ** 2) / np.sum(Ls ** 2))
    S, sres, Ls, to_synth = S * g, sres * g, Ls * g, to_synth * g
    # the synth's onset on the recording's harmonics, fading back to the recording's own course
    k = int(ONSET_S * SR)
    w = np.ones(H.shape[2])
    w[k // 2:k] = np.linspace(1, 0, k - k // 2)
    w[k:] = 0

    def onset(A, B):
        ga = np.clip(onset_shape(B, dur) / np.maximum(onset_shape(A, dur), 1e-2), 0, 8)
        return A * (ga * w + 1 - w)[:, None, :]

    steady = lp(np.abs(H), 1.5).clip(0) * np.exp(1j * np.angle(H))
    steady = np.where((np.arange(H.shape[2]) < k)[None, None], H, steady)
    sp = 2 * np.pi * np.cumsum(np.median(f) * fs / np.median(fs)) / SR
    rp = 2 * np.pi * np.cumsum(np.median(fs) * f / np.median(f)) / SR
    relevel = S / to_synth  # the synth's harmonics at the recording's held levels
    out = {
        "original": y, "rebuild": tone(H, ph) + res, "synth": sy * g,
        "real_synth-levels": tone(H * to_synth, ph) + res,
        "real_synth-attack": tone(onset(H, S), ph) + res,
        "real_synth-pitch": tone(H, sp) + res,
        "real_synth-noise": tone(H, ph) + sres,
        "real_mono": np.repeat(y.mean(0, keepdims=True), 2, 0),
        "real_steady": tone(steady, ph) + res,
        "synth_real-levels": tone(relevel, sph) + sres,
        "synth_real-levels-attack": tone(onset(relevel, H), sph) + sres,
        "synth_real-levels-attack-noise-pitch": tone(onset(relevel, H), rp) + res,
    }

    def db(a, b):
        return round(float(20 * np.log10(max(a, 1e-9) / max(b, 1e-9))), 1)

    def rise(A):
        e = np.sqrt(np.sum(np.mean(np.abs(A) ** 2, axis=1), axis=0))
        return round((int(np.argmax(e > 0.7 * np.median(e[k:int(dur * SR)]))) / SR - PRE) * 1000)

    def cents(p):
        p = p[k:int(dur * SR)]
        return round(float(np.std(1200 * np.log2(p / np.median(p)))), 1)

    def wobble(A):
        e = np.sqrt(np.sum(np.mean(np.abs(A[:, :, k:int(dur * SR)]) ** 2, axis=1), axis=0))
        return round(float(np.std(20 * np.log10(np.maximum(e, 1e-9)))), 2)

    tot = np.sqrt(np.sum(L ** 2))
    stats = {"levels_db": [db(x, L.max()) for x in L[:16]], "synth_levels_db": [db(x, Ls.max()) for x in Ls[:16]],
             "noise_db": db(rms(res, ONSET_S, dur).mean() * 2 ** .5, tot),
             "synth_noise_db": db(rms(sres, ONSET_S, dur).mean() * 2 ** .5, tot),
             "attack_ms": rise(H), "synth_attack_ms": rise(S), "pitch_sd_cents": cents(f), "synth_pitch_sd_cents": cents(fs),
             "wobble_db": wobble(H), "synth_wobble_db": wobble(S)}
    return out, stats


def dry(patch):
    """A patch (or preset file) without its space (reverb, delay) and the routes to effects: the recordings are dry.
    An EQ belongs to the tone and stays."""
    p = json.loads(Path(patch).read_text()) if isinstance(patch, (str, Path)) else dict(patch)
    return {**p, "fx": [f for f in p.get("fx", []) if f["type"] not in ("reverb", "delay")], "modulation": [m for m in p.get("modulation", []) if not m["target"].startswith("fx")]}


def synth_notes(patch, notes, dur, n):
    from .schema import Note, Patch
    from .studio import _render_fast
    step = dur + 1.0
    y = np.asarray(_render_fast(Patch.model_validate(patch), [Note(note=m["key"], start=i * step, dur=dur + 0.2,
                                                                   vel=m["vel"]) for i, m in enumerate(notes)],
                                120.0, None), float)
    return [cut(y[:, int(i * step * SR):int((i + 1) * step * SR)], n) for i in range(len(notes))]


SWAPS = {
    "rebuild": "the recording summed back from its harmonics and noise: the control",
    "synth": "the patch as it is: the anchor",
    "real_synth-levels": "the recording with each harmonic at the synth's held level",
    "real_synth-attack": "the recording with the synth's onset (each harmonic's course over the first 0.6 s)",
    "real_synth-pitch": "the recording following the synth's pitch course (its vibrato or steadiness)",
    "real_synth-noise": "the recording's harmonics over the synth's noise",
    "real_mono": "the recording in mono",
    "real_steady": "the recording with each harmonic's level held steady after the onset (no swings)",
    "synth_real-levels": "the synth with each harmonic at the recording's held level",
    "synth_real-levels-attack": "the synth at the recording's levels and with its onset",
    "synth_real-levels-attack-noise-pitch": "the synth's harmonics only, in the recording's levels, onset, noise and pitch",
}
"""Every variant `variants` makes, and what it is. A swap that moves a variant's rank is a cause; one that ties is
ruled out (GUIDE: 'When a model isn't right and every knob ties')."""


def pick_notes(instrument: str, keys: list[int] | None = None, most: int = 4) -> list[dict]:
    """Held notes of a sampler instrument in the store: `keys` (sampled roots) or `most` spread over its range, in
    the loudest velocity layer, plus the middle one in the softest. [{"audio", "key", "vel"}]."""
    from . import keytrack
    layers = keytrack.velocity_layers(instrument)
    if not layers:
        raise ValueError(f"no attack samples in instrument {instrument}")
    loud = keytrack.instrument_notes(instrument, max(layers))
    if not loud:
        raise ValueError(f"no attack samples at velocity {max(layers)} in instrument {instrument}")
    roots = sorted(loud)
    if keys:
        missing = [k for k in keys if k not in loud]
        if missing:
            raise ValueError(f"keys {missing} aren't sampled at their own root: use some of {roots}")
        chosen = sorted(keys)
    else:
        chosen = sorted({roots[round(i * (len(roots) - 1) / max(1, most - 1))] for i in range(min(most, len(roots)))})
    out = [{"audio": loud[k], "key": k, "vel": max(layers)} for k in chosen]
    if len(layers) > 1 and not keys:
        soft = keytrack.instrument_notes(instrument, min(layers))
        mid = chosen[len(chosen) // 2]
        k = min(soft, key=lambda r: abs(r - mid)) if soft else None
        if k is not None:
            out.insert(len(chosen) // 2, {"audio": soft[k], "key": k, "vel": min(layers)})
    return out


def file_notes(paths: list[str], keys: list[int], vels: list[float] | None = None) -> list[dict]:
    if len(paths) != len(keys):
        raise ValueError("give one key per path")
    vels = vels or [0.8] * len(paths)
    return [{"audio": read(p), "key": int(k), "vel": float(v)} for p, k, v in zip(paths, keys, vels)]


def build(patch: dict, notes: list[dict], out_dir, dur_s: float = 2.0, only: list[str] | None = None,
          dry_patch: bool = True) -> dict:
    """Every variant (or `only` those, plus the rebuild and the synth) as a note sequence WAV in out_dir.
    Returns {"paths": {name: wav}, "original": wav, "stats": per note, "score": each variant's match score
    against the recording (0 = the same: the prediction to hold against the blind ranking)}."""
    from scipy.io import wavfile
    bad = [s for s in only or [] if s not in SWAPS]
    if bad:
        raise ValueError(f"unknown swaps {bad}: use {list(SWAPS)}")
    keep = None if not only else {"original", "rebuild", "synth", *only}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    patch = dry(patch) if dry_patch else dict(patch)
    dur = float(dur_s)
    n = int((dur + TAIL) * SR)
    fade = np.ones(n)
    fade[int(dur * SR):] = np.linspace(1, 0, n - int(dur * SR))
    seqs, stats = {}, []
    reals = [cut(stereo(m["audio"].T), n) for m in notes]
    short = [m["key"] for m, y in zip(notes, reals)
             if rms(y, dur - 0.2, dur).mean() < 0.1 * rms(y, ONSET_S / 2, min(dur, ONSET_S * 2)).mean()]
    if short:  # a note that has died away before dur_s would be judged on its silence
        raise ValueError(f"notes {short} don't hold for dur_s ({dur} s): lower dur_s, or leave those keys out")
    loud = [rms(y, 0, dur).mean() for y in reals]
    for m, y, sy, lev in zip(notes, reals, synth_notes(patch, notes, dur, n), loud):
        v, st = variants(y, sy, 440 * 2 ** ((m["key"] - 69) / 12), dur)
        stats.append({"key": m["key"], "vel": m["vel"], **st})
        target = max(lev / max(loud), 10 ** (SOFTEST_DB / 20))
        for name, x in v.items():
            if keep is None or name in keep:
                seqs.setdefault(name, []).append(x * fade * target / max(rms(x, 0, dur).mean(), 1e-9))
    gap = np.zeros((2, int(0.35 * SR)))
    wavs = {name: np.concatenate(sum([[p, gap] for p in parts], []), axis=1) for name, parts in seqs.items()}
    peak = max(np.abs(x).max() for x in wavs.values())
    paths = {}
    for name, x in wavs.items():
        paths[name] = str(out / f"{name}.wav")
        wavfile.write(paths[name], SR, (x / peak * 0.8).T.astype(np.float32))
    return {"original": paths.pop("original"), "paths": paths, "stats": stats, "score": score(seqs)}


def score(seqs):
    """Each variant's match score against the recording (0 = the same), note by note, averaged."""
    targets = [audiomatch.prepare_target(y) for y in seqs["original"]]
    out = {name: round(float(np.mean([audiomatch.distance(t, x) for t, x in zip(targets, parts)])), 3)
           for name, parts in seqs.items() if name != "original"}
    return dict(sorted(out.items(), key=lambda kv: kv[1]))
