"""Trumpet round 3: what in the recorded attack is worth two tiers? The exact tone curves of trumpet_curves.py with the
recording's onset reduced step by step, towards something the engine could run. Writes r3-*.wav."""
import json
import sys

import numpy as np
from scipy.io import wavfile

import ingredients as I
import trumpet_curves as T
from mcpsynth import excitation as X

SR, N, DUR, OUT = T.SR, T.N, T.DUR, T.OUT
K = int(I.ONSET_S * SR)
KNOTS = (0.0, 0.04, 0.1, 0.2, 0.35, 0.6)
BANDS = ((0, 1), (1, 3), (3, 6), (6, 12), (12, 400))


def db(e):
    return 20 * np.log10(np.maximum(e, 1e-3))


def at_knots(D):
    """dB shapes read at KNOTS (each the mean over +-10 ms) and joined by straight lines."""
    t = np.arange(N) / SR - I.PRE
    r = int(0.01 * SR)
    v = [D[:, max(0, c - r):c + r].mean(1) for c in (int((k + I.PRE) * SR) for k in KNOTS)]
    v[-1] = np.zeros(len(D))  # held
    return np.array([np.interp(t, KNOTS, row) for row in np.array(v).T])


def banded(D, held):
    """Every harmonic of a band moves with the band's energy."""
    out = np.array(D)
    for a, b in BANDS:
        if a < len(D):
            p = (held[a:b, None] * 10 ** (D[a:b] / 20)) ** 2
            out[a:b] = 10 * np.log10(np.maximum(p.sum(0) / (held[a:b] ** 2).sum(), 1e-6))
    return out


def two_state(D):
    """The first 60 ms' colour, then an exponential slide to the held one; one time constant for the note."""
    t = np.arange(N) / SR - I.PRE
    s = D[:, int((I.PRE + 0.01) * SR):int((I.PRE + 0.06) * SR)].mean(1)
    best = min(np.geomspace(0.01, 0.4, 16),
               key=lambda q: np.abs(s[:, None] * np.exp(-np.maximum(t[:K:200], 0) / q) - D[:, :K:200]).mean())
    return s[:, None] * np.exp(-np.maximum(t, 0) / best), float(best)


def apply(x, target, f0):
    """x with its harmonics' onsets brought to target (dB over held, harmonic by time), over ONSET_S."""
    S, res, ph = I.harmonics(x, I.track(x, f0), nmax=len(target))
    w = np.ones(N)
    w[K // 2:K] = np.linspace(1, 0, K - K // 2)
    w[K:] = 0
    g = np.clip(10 ** (target / 20) / np.maximum(I.onset_shape(S, DUR), 1e-2), 0, 8)
    return I.tone(S * (g * w + 1 - w)[:, None, :], ph) + res


def main():
    cfg = json.loads((OUT / "config.json").read_text())
    notes = cfg["notes"]
    calm = {**json.loads((I.ROOT / cfg["patch"]).read_text()), "fx": []}
    calm["modulation"] = [m for m in calm["modulation"] if m["target"] == "pitch"]
    calm["oscillators"][0].update(brightness=1.0, hardness=0.3, position=0.0)
    reals = [I.cut(I.read(m["wav"]), N) for m in notes]
    loud = [I.rms(y, 0, DUR).mean() for y in reals]
    syn = I.synth_notes(calm, notes, DUR, N, OUT)
    for f in OUT.glob("trumpet-custom-*"):
        f.unlink()
    fade = np.ones(N)
    fade[int(DUR * SR):] = np.linspace(1, 0, N - int(DUR * SR))
    f0s = [440 * 2 ** ((m["key"] - 69) / 12) for m in notes]
    Hs = [I.harmonics(y, I.track(y, f0))[0] for y, f0 in zip(reals, f0s)]
    Ds = [db(I.onset_shape(H, DUR)) for H in Hs]
    helds = [I.rms(H, I.ONSET_S, DUR).mean(1) for H in Hs]
    n0 = min(len(D) for D in Ds)
    shared = np.mean([at_knots(D)[:n0] for D in Ds], axis=0)
    seqs = {}
    for i, (m, y, b, f0, D, held, lev) in enumerate(zip(notes, reals, syn, f0s, Ds, helds, loud)):
        x = T.shaped(b, T.curve(*(X.bow_levels(q.mean(0), f0) for q in (y, b)), None), m["key"], 2048)
        tot = 10 * np.log10(np.maximum(((held[:, None] * 10 ** (D / 20)) ** 2).sum(0) / (held ** 2).sum(), 1e-6))
        S0 = db(I.onset_shape(I.harmonics(x, I.track(x, f0), nmax=len(D))[0], DUR))
        sh = np.concatenate([shared, np.repeat(shared[-1:], max(0, len(D) - n0), 0)])[:len(D)]
        near = Ds[i - 1 if i else 1]  # another note's: the one before (the first takes the second's)
        near = np.concatenate([near, np.repeat(near[-1:], max(0, len(D) - len(near)), 0)])[:len(D)]
        two, tau = two_state(D)
        print(m["key"], m["vel"], "slide", round(tau * 1000), "ms")
        v = {"original": None, "none": None, "full": D, "loudness-only": np.repeat(tot[None], len(D), 0),
             "colour-only": D - tot + db(np.sqrt(np.mean(10 ** (S0[:3] / 10), axis=0)))[None],
             "knots": at_knots(D), "bands": at_knots(banded(D, held)), "two-state": two, "shared": sh, "other-note": near}
        target = max(lev / max(loud), 10 ** (I.SOFTEST_DB / 20))
        for name, t in v.items():
            z = y if name == "original" else x if name == "none" else apply(x, t, f0)
            seqs.setdefault(name, []).append(z * fade * target / I.rms(z, I.ONSET_S, DUR).mean())
    gap = np.zeros((2, int(0.35 * SR)))
    for name, parts in seqs.items():
        z = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
        wavfile.write(OUT / f"r3-{name}.wav", SR, (z / np.abs(z).max() * 0.8).T.astype(np.float32))
    sc = I.score(seqs)
    (OUT / "r3.json").write_text(json.dumps(sc, indent=1))
    print(json.dumps(sc, indent=1))


if __name__ == "__main__":
    sys.exit(main())
