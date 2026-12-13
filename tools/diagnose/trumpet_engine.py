"""Trumpet round 4: the engine's own excitation tables (excitation.fit_blown) against the recording, with and without
the parts that cost something: onsets, soft curves, and a recording at every key. Writes r4-*.wav."""
import json
import sys

import numpy as np
from scipy.io import wavfile

import ingredients as I
from mcpsynth import excitation as X

SR, DUR = I.SR, 2.0
N = int((DUR + I.TAIL) * SR)
OUT = I.ROOT / "renders" / "diagnose" / "trumpet"
DIR = "/mnt/files/Documents/Sample packs/SFZ/Orchestral/VSCO-2-CE/Brass/Trumpet/sus/Sum_SHTrumpet_sus_"
KEYS = {53: "F2", 57: "A2", 60: "C3", 63: "D#3", 67: "G3", 70: "A#3", 74: "D4", 77: "F4", 81: "A4", 84: "C5"}
SOFT, LOUD = 0.315, 0.82  # the middle of each recorded layer's velocity range
PLAY = [(60, SOFT), (60, LOUD), (67, SOFT), (67, LOUD), (74, SOFT), (74, LOUD), (81, LOUD)]


def real(k, v):
    return I.read(f"{DIR}{KEYS[k]}_v{3 if v > 0.5 else 1}_rr1.wav")[:, :4 * SR]


def main():
    old = {**json.loads((I.ROOT / "../McpSynth-presets/presets/leads/trumpet.json").read_text()), "fx": []}
    calm = json.loads(json.dumps(old))
    calm["modulation"] = [m for m in calm["modulation"] if m["target"] == "pitch"]
    calm["macros"] = calm["macros"][:1]
    calm["oscillators"][0].update(brightness=1.0, hardness=0.3, position=0.0, tongue=1.0)

    def fit(keys, vels=(SOFT, LOUD)):
        return X.fit_blown(calm, {v: {k: real(k, v) for k in keys} for v in vels})["patch"]
    full = fit(KEYS)
    (OUT / "fitted.json").write_text(json.dumps(full))
    no_onset = json.loads(json.dumps(full))
    for e in no_onset["oscillators"][0]["excitation"]:
        e.pop("onset")
    patches = {"old": old, "engine": full, "engine_no-onset": no_onset, "engine_one-loudness": fit(KEYS, (LOUD,)),
               "engine_other-keys": fit([k for k in KEYS if k not in {p[0] for p in PLAY}])}
    notes = [{"key": k, "vel": v} for k, v in PLAY]
    reals = [I.cut(real(k, v), N) for k, v in PLAY]
    lev = np.array([I.rms(y, I.ONSET_S, DUR).mean() for y in reals])
    lev = np.maximum(lev / lev.max(), 10 ** (I.SOFTEST_DB / 20))
    fade = np.ones(N)
    fade[int(DUR * SR):] = np.linspace(1, 0, N - int(DUR * SR))
    seqs = {"original": reals, **{n: I.synth_notes(p, notes, DUR, N, OUT) for n, p in patches.items()}}
    for f in OUT.glob("trumpet-custom-*"):
        f.unlink()
    gap = np.zeros((2, int(0.35 * SR)))
    for name, parts in seqs.items():
        parts = [p * fade * g / I.rms(p, I.ONSET_S, DUR).mean() for p, g in zip(parts, lev)]
        seqs[name] = parts
        z = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
        wavfile.write(OUT / f"r4-{name}.wav", SR, (z / np.abs(z).max() * 0.8).T.astype(np.float32))
    sc = I.score(seqs)
    (OUT / "r4.json").write_text(json.dumps(sc, indent=1))
    print(json.dumps(sc, indent=1))


if __name__ == "__main__":
    sys.exit(main())
