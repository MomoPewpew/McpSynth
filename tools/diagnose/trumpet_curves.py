"""Trumpet round 2: tone curves the engine could run (a short filter per key and loudness on the lip model's sound),
against the exact hybrids of ingredients.py. Reads renders/diagnose/trumpet/config.json, writes r2-*.wav there."""
import json
import sys

import numpy as np
from scipy.io import wavfile

import ingredients as I
from mcpsynth import excitation as X
from mcpsynth.engine import excitation_fir
from mcpsynth.schema import ExcitationKey

OUT = I.ROOT / "renders" / "diagnose" / "trumpet"
DUR, SR = 2.0, I.SR
N = int((DUR + I.TAIL) * SR)


def curve(R, P, deg, boost=40.0):
    """dB per harmonic: the trend of (recording - synth) over the harmonics (deg), or each one's own (None)."""
    ks = sorted(set(R) & set(P))
    r = np.array([R[k] for k in ks])
    d, lh = r - np.array([P[k] for k in ks]), np.log2(np.array(ks, float))
    if deg is not None:
        d = np.polyval(np.polyfit(lh, d, min(deg, len(ks) - 2), w=10 ** ((r - r.max()) / 40) + 0.05), lh)
    d = d - np.average(d, weights=10 ** (r / 10))
    return [[float(k), float(v)] for k, v in zip(ks, np.clip(d, -40, boost))]


def shaped(x, pts, key, taps=256):
    h = excitation_fir([ExcitationKey(key=key, points=pts[:128])], key, taps)
    return np.array([np.convolve(c, h)[:x.shape[1]] for c in x])


def swell(x, y, f0):
    """The recording's onset, harmonic by harmonic, on x."""
    H, _, _ = I.harmonics(y, I.track(y, f0))
    S, res, ph = I.harmonics(x, I.track(x, f0), nmax=len(H))
    k = int(I.ONSET_S * SR)
    w = np.ones(N)
    w[k // 2:k] = np.linspace(1, 0, k - k // 2)
    w[k:] = 0
    g = np.clip(I.onset_shape(H, DUR) / np.maximum(I.onset_shape(S, DUR), 1e-2), 0, 8)
    return I.tone(S * (g * w + 1 - w)[:, None, :], ph) + res


def main():
    cfg = json.loads((OUT / "config.json").read_text())
    notes = cfg["notes"]
    old = {**json.loads((I.ROOT / cfg["patch"]).read_text()), "fx": []}
    calm = json.loads(json.dumps(old))
    calm["modulation"] = [m for m in calm["modulation"] if m["target"] == "pitch"]
    calm["oscillators"][0].update(brightness=1.0, hardness=0.3, position=0.0)
    reals = [I.cut(I.read(m["wav"]), N) for m in notes]
    loud = [I.rms(y, 0, DUR).mean() for y in reals]
    A, B = (I.synth_notes(p, notes, DUR, N, OUT) for p in (old, calm))
    for f in OUT.glob("trumpet-custom-*"):
        f.unlink()
    fade = np.ones(N)
    fade[int(DUR * SR):] = np.linspace(1, 0, N - int(DUR * SR))
    seqs = {}
    loudest = {m["key"]: y for m, y in zip(notes, reals) if m["vel"] > 0.5}
    for m, y, a, b, lev in zip(notes, reals, A, B, loud):
        key, f0 = m["key"], 440 * 2 ** ((m["key"] - 69) / 12)
        R, Pa, Pb = (X.bow_levels(x.mean(0), f0) for x in (y, a, b))
        R1 = X.bow_levels(loudest[key].mean(0), f0)
        v = {"original": y,
             "old_smooth": shaped(a, curve(R, Pa, 2), key),
             "calm_plain": b,
             "calm_smooth": shaped(b, curve(R, Pb, 2), key),
             "calm_smooth4": shaped(b, curve(R, Pb, 4), key),
             "calm_exact": shaped(b, curve(R, Pb, None), key, 2048),
             "calm_exact_one-loudness": shaped(b, curve(R1, Pb, None), key, 2048)}
        v["calm_smooth_real-attack"] = swell(v["calm_smooth"], y, f0)
        v["calm_exact_real-attack"] = swell(v["calm_exact"], y, f0)
        target = max(lev / max(loud), 10 ** (I.SOFTEST_DB / 20))
        for name, x in v.items():
            seqs.setdefault(name, []).append(x * fade * target / I.rms(x, 0, DUR).mean())
    gap = np.zeros((2, int(0.35 * SR)))
    for name, parts in seqs.items():
        x = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
        wavfile.write(OUT / f"r2-{name}.wav", SR, (x / np.abs(x).max() * 0.8).T.astype(np.float32))
    sc = I.score(seqs)
    (OUT / "r2.json").write_text(json.dumps(sc, indent=1))
    print(json.dumps(sc, indent=1))


if __name__ == "__main__":
    sys.exit(main())
