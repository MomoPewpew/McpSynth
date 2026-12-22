"""Violin: are the harmonics' loudness swings what separates the synth from the recording, and is the part that
vibrato drives (each harmonic sweeping over the body's resonances) enough? From the synth towards the recording, one
ingredient more at a time, and the recording with only the vibrato-driven swings. Writes renders/diagnose/violin/b1-*.wav."""
import json
import sys

import numpy as np
from scipy.io import wavfile

import ingredients as I

SR, DUR = I.SR, 2.4
N = int((DUR + I.TAIL) * SR)
OUT = I.ROOT / "renders" / "diagnose" / "violin"
DIR = "/mnt/files/Documents/Sample packs/SFZ/Orchestral/VSCO-2-CE/Strings/Solo Violin/Arco Vib/LLVln_ArcoVib_"
NOTES = (("G3", 55), ("E4", 64), ("A4", 69), ("E5", 76), ("C6", 84))
K = int(I.ONSET_S * SR)
FLOOR = 10 ** (-60 / 20)


def cents(f):
    return 1200 * np.log2(np.maximum(f, 1.0) / np.median(f[K:int(DUR * SR)]))


def slopes(H, c):
    """Each harmonic's loudness against the pitch (dB = a c + b c^2, c in cents) over the held part, slow drifts
    taken out: (harmonic, channel) -> (a, b)."""
    s = slice(K, int((DUR - 0.05) * SR), 48)
    t, cc = np.linspace(-1, 1, len(c[s])), c[s]
    X = np.c_[np.ones_like(t), t, t * t, cc, cc * cc]
    out = np.zeros((*H.shape[:2], 2))
    for h in range(len(H)):
        for ch in range(2):
            a = np.abs(H[h, ch])
            d = 20 * np.log10(np.maximum(I.lp(a, 20), a.max() * 1e-3))[s]
            out[h, ch] = np.linalg.lstsq(X, d, rcond=None)[0][3:]
    return out


def swing(co, c, span):
    """The gain those slopes give along a pitch track, kept within the pitches they were read at; mean power 1."""
    c = np.clip(c, *span)
    g = 10 ** (np.clip(co[..., :1] * c + co[..., 1:] * c * c, -24, 24) / 20)
    return g / np.sqrt(np.mean(g[..., K:int(DUR * SR)] ** 2, axis=-1, keepdims=True))


def main():
    synth = I.dry(sys.argv[1] if len(sys.argv) > 1 else I.ROOT / "../McpSynth-presets/presets/leads/violin-vibrato.json")
    notes = [{"key": k, "vel": 0.8} for _, k in NOTES]
    reals = [I.cut(I.read(f"{DIR}{n}_f.wav"), N) for n, _ in NOTES]
    syn = I.synth_notes(synth, notes, DUR, N, OUT / "tmp")
    fade = np.ones(N)
    fade[int(DUR * SR):] = np.linspace(1, 0, N - int(DUR * SR))
    loud = [I.rms(y, 0.3, DUR).mean() for y in reals]
    seqs = {}
    for m, y, sy, lev in zip(notes, reals, syn, loud):
        f0 = 440 * 2 ** ((m["key"] - 69) / 12)
        f, fs = I.track(y, f0), I.track(sy, f0)
        H, res, ph = I.harmonics(y, f)
        S, sres, sph = I.harmonics(sy, fs, nmax=len(H))
        c, cs = cents(f), cents(fs)
        co = slopes(H, c)
        span = np.percentile(c[K:int(DUR * SR)], [1, 99])
        L, Ls = I.rms(H, I.ONSET_S, DUR), I.rms(S, I.ONSET_S, DUR)  # (harmonic, channel)
        g = np.sqrt((L ** 2).sum() / (Ls ** 2).sum())
        S0 = S * (L / np.maximum(Ls, 1e-12))[..., None]  # the synth's harmonics at the recording's levels
        body_s, body_r = swing(co, cs, span), swing(co, c, span)
        unit = np.exp(1j * np.angle(S))
        flat = np.where(np.arange(N) < K, H, L[..., None] * np.exp(1j * np.angle(H)))
        sd = [float(np.average(np.std(20 * np.log10(np.maximum(I.lp(np.abs(A), 20), 1e-9))[..., K:int(DUR * SR)], axis=-1),
                               weights=np.sqrt(L))) for A in (H, S, S0 * body_s, flat * body_r)]
        print(m["key"], "swing dB: recording %.1f, synth %.1f, synth+body %.1f, recording with only body swings %.1f" % tuple(sd),
              "vibrato sd cents", round(float(np.std(c[K:])), 1), round(float(np.std(cs[K:])), 1))
        v = {"original": y, "real": I.tone(H, ph) + res, "synth": sy * g,
             "synth_levels": I.tone(S0, sph) + sres * g,
             "synth_levels-body": I.tone(S0 * body_s, sph) + sres * g,
             "synth_levels-swings": I.tone(np.abs(H) * unit, sph) + sres * g,
             "synth_levels-swings-pitch": I.tone(np.abs(H) * unit, ph) + sres * g,
             "real_no-swings": I.tone(flat, ph) + res,
             "real_body-swings": I.tone(flat * body_r, ph) + res}
        for name, x in v.items():
            seqs.setdefault(name, []).append(x * fade * lev / max(I.rms(x, 0.3, DUR).mean(), 1e-9))
    gap = np.zeros((2, int(0.35 * SR)))
    for name, parts in seqs.items():
        x = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
        wavfile.write(OUT / f"b1-{name}.wav", SR, (x / np.abs(x).max() * 0.8).T.astype(np.float32))
    sc = I.score(seqs)
    (OUT / "b1.json").write_text(json.dumps(sc, indent=1))
    print(json.dumps(sc, indent=1))


if __name__ == "__main__":
    main()
