"""A blind melody round for a matched instrument: patches against the recorded samples playing the same notes.

    .venv/bin/python tools/diagnose/melody.py <config.json>
Config: {"name": "clarinet", "sfz": "<file>", "notes": [[key or null, beats, velocity], ...], "beat_s": 0.5,
         "patches": {"matched": "<preset.json or a patch>", ...}}
Patches play without their reverb and delay, except those named in "wet": [...] (a room that is part of the tone).
Single notes trimmed to their onsets hide a late start and say nothing about note ends: do this round early (the
trumpet's fourth round was an A with notes that took 100 ms to speak). A null key is a rest and ends a phrase; each
phrase is brought to the same loudness in every version, so the samples' own recording levels don't decide.
Writes melody-<version>.wav, melody-samples.wav (the reference) and melody-samples_mono.wav (the hidden copy) to
renders/diagnose/<name>/. The SFZ is imported into the sample store MCPSYNTH_DATA points at."""
import json
import pathlib
import shutil
import sys

import numpy as np
from scipy.io import wavfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ingredients import dry  # noqa: E402
from mcpsynth import sfz, studio  # noqa: E402
from mcpsynth.engine import SR  # noqa: E402


def main(cfg):
    out = ROOT / "renders" / "diagnose" / cfg["name"]
    inst = sfz.import_sfz(cfg["sfz"])["instrument"]
    beat, t, notes, cuts = cfg.get("beat_s", 0.5), 0.0, [], [0.0]
    for key, beats, vel in cfg["notes"]:
        if key is None:
            cuts.append(t + beats * beat * 0.7)
        else:
            notes.append({"note": key, "start": t, "dur": beats * beat * 0.92, "vel": vel})
        t += beats * beat
    end = t + 0.6
    patches = {"samples": {"name": "samples", "oscillators": [{"type": "sampler", "instrument": inst}],
                           "envelopes": {"amp": {"attack_s": 0.002, "sustain": 1, "release_s": 0.12}}}}
    for n, p in cfg["patches"].items():
        patches[n] = json.loads(pathlib.Path(p).read_text()) if n in cfg.get("wet", []) else dry(p)
    loud = [max((x["vel"] for x in notes if a <= x["start"] < b), default=1) for a, b in zip(cuts, cuts[1:] + [end])]
    wavs = {}
    for n, p in patches.items():
        r = studio.render_patch(p, notes=notes, out_dir=out / "tmp", image=False, check_knobs=False)
        y = wavfile.read(r["wav"])[1].astype(float)
        y = np.pad(y, ((0, max(0, int(end * SR) - len(y))), (0, 0)))[:int(end * SR)]
        for v, a, b in zip(loud, cuts, cuts[1:] + [end]):
            s = slice(int(a * SR), int(b * SR))
            y[s] *= v / max(1e-9, np.sqrt(np.mean(y[s] ** 2)))
        wavs[n] = y
    shutil.rmtree(out / "tmp")
    wavs["samples_mono"] = np.repeat(wavs["samples"].mean(1, keepdims=True), 2, 1)
    for n, y in wavs.items():
        wavfile.write(out / f"melody-{n}.wav", SR, (y / np.abs(y).max() * 0.8).astype(np.float32))
        print(out / f"melody-{n}.wav")


if __name__ == "__main__":
    main(json.loads(pathlib.Path(sys.argv[1]).read_text()))
