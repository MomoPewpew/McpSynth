"""Which ingredient of a matched patch spoils a melody? The recorded samples and patches play it note by note; every note
is split into harmonics and noise, the halves are swapped, and the melody is put back together.

    .venv/bin/python tools/diagnose/melody_swaps.py <config.json>
Config as melody.py's, plus "swaps": {"<version>": {"harmonics": "<patch or real>", "noise": "<patch, real, none or shaped>",
"pitch": "real", "levels": "real", "balance": false, "noise_db": 0}, ...}.
Every note is brought to the recording's loudness (its balance) unless "balance" is false. "levels": the harmonics' held
levels, note by note, from the recording. "shaped": steady noise with the colour and level the recording's has between
its harmonics, averaged over the notes ("shaped_key": each note's own), following the harmonics' loudness. "real_rebuilt" (real + real) is the control.
Writes swap-<version>.wav to renders/diagnose/<name>/."""
import json
import pathlib
import shutil
import sys

import numpy as np
from scipy.io import wavfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ingredients import dry, harmonics, lp, tone, track  # noqa: E402
from mcpsynth import sfz, studio  # noqa: E402
from mcpsynth.engine import SR  # noqa: E402

GAP, TAIL = 2.6, 0.6  # s between the notes when rendered alone; s kept after the key-up


BANDS = 100 * 2 ** (np.arange(0, 23) / 3)  # Hz, a third of an octave apart: 100 Hz to 16 kHz


def between(x, f, d):
    """The noise between the harmonics: dB per Hz in BANDS against the note's level. Read at a constant pitch (the note
    is stretched along its own pitch track), so a vibrato doesn't smear the harmonics into the gaps."""
    a, b = int(min(0.1, d / 3) * SR), int(d * SR)
    x, f = x[:, a:b], f[a:b]
    f0, at = float(np.median(f)), np.cumsum(f) / np.median(f)
    n = int(at[-1])
    y = np.array([np.interp(np.arange(n), at, c) for c in x])
    w = np.hanning(n)
    P = np.mean(np.abs(np.fft.rfft(y * w, 1 << 17)) ** 2, axis=0) / np.sum(w ** 2) / (SR / 2)
    fr = np.fft.rfftfreq(1 << 17, 1 / SR)
    gap = (np.abs(fr / f0 - np.round(fr / f0)) > 0.35) & (fr > f0)
    tot = np.mean(x ** 2)
    out = []
    for c in BANDS:
        m = gap & (fr > c / 2 ** (1 / 4)) & (fr < c * 2 ** (1 / 4))
        out.append(10 * np.log10(np.median(P[m]) / np.log(2) / tot + 1e-15) if m.sum() > 8 else np.nan)
    return np.array(out)


def shaped(db, n, rng):
    """Stereo noise with this many dB per Hz (against a note at level 1) in BANDS."""
    fr = np.fft.rfftfreq(n, 1 / SR)
    g = 10 ** (np.interp(np.log(np.maximum(fr, 1)), np.log(BANDS), db) / 20) * np.sqrt(SR / 2)
    return np.fft.irfft(np.fft.rfft(rng.standard_normal((2, n))) * g, n)


def main(cfg):
    out = ROOT / "renders" / "diagnose" / cfg["name"]
    inst = sfz.import_sfz(cfg["sfz"])["instrument"]
    beat, t, notes, phrase = cfg.get("beat_s", 0.5), 0.0, [], 0
    for key, beats, vel in cfg["notes"]:
        if key is None:
            phrase += 1
        else:
            notes.append((key, t, beats * beat * 0.92, vel, phrase))
        t += beats * beat
    patches = {"real": {"name": "samples", "oscillators": [{"type": "sampler", "instrument": inst}],
                        "envelopes": {"amp": {"attack_s": 0.002, "sustain": 1, "release_s": 0.12}}}}
    patches |= {n: dry(p) for n, p in cfg["patches"].items()}
    split = {}
    for n, p in patches.items():
        r = studio.render_patch(p, notes=[{"note": k, "start": i * GAP, "dur": d, "vel": v}
                                          for i, (k, _, d, v, _) in enumerate(notes)],
                                out_dir=out / "tmp", image=False, check_knobs=False)
        y = wavfile.read(r["wav"])[1].astype(float).T
        y = np.pad(y, ((0, 0), (0, int(len(notes) * GAP * SR))))
        split[n] = []
        for i, (k, _, d, _, _) in enumerate(notes):
            x = y[:, int(i * GAP * SR):][:, :int((d + TAIL) * SR)]
            f0 = 440 * 2 ** ((k - 69) / 12)
            f = np.clip(track(x, f0), f0 * 0.96, f0 * 1.04)
            split[n].append((x, f, *harmonics(x, f)))
    shutil.rmtree(out / "tmp")

    def level(z, d):
        return np.sqrt(np.mean(np.abs(z[..., int(min(0.1, d / 2) * SR):int(d * SR)]) ** 2, axis=-1))

    lv = np.array([between(*split["real"][i][:2], n[2]) for i, n in enumerate(notes)])
    ok = np.sum(~np.isnan(lv), axis=0) > 0  # (under the lowest notes' fundamentals there are no gaps to read)
    avg = np.interp(np.arange(len(BANDS)), np.nonzero(ok)[0], np.nanmean(lv[:, ok], axis=0))
    print("noise between the recording's harmonics, dB per Hz:", dict(zip(BANDS.astype(int).tolist(), avg.round(0).tolist())))
    rng = np.random.default_rng(1)

    for name, s in {"real_rebuilt": {"harmonics": "real", "noise": "real"}, **cfg["swaps"]}.items():
        song = np.zeros((2, int((t + 1) * SR)))
        for i, (_, at, d, _, _) in enumerate(notes):
            x, f, H, res, ph = split["real"][i]
            sx, sf, S, sres, sph = split[s["harmonics"]][i]
            g = level(x, d).mean() / max(1e-9, level(sx, d).mean()) if s.get("balance", True) else 1.0
            if s.get("levels") == "real":
                m = min(len(S), len(H))
                S = S[:m] * (level(H[:m], d).mean(1) / np.maximum(1e-9, level(S[:m], d).mean(1)))[:, None, None] / g
            if s.get("pitch") == "real":
                sph = ph
            y = tone(S, sph) * g
            if s["noise"].startswith("shaped"):
                db = np.where(np.isnan(lv[i]), avg, lv[i]) if s["noise"] == "shaped_key" else avg
                e = np.sqrt(np.maximum(lp(np.mean(y ** 2, axis=0), 12), 0))  # the note's own loudness
                y = y + shaped(db, y.shape[1], rng) * e * 10 ** (s.get("noise_db", 0) / 20)
            elif s["noise"] != "none":
                nx, _, _, nres, _ = split[s["noise"]][i]
                gn = level(x, d).mean() / max(1e-9, level(nx, d).mean()) if s.get("balance", True) else 1.0
                y = y + nres * gn * 10 ** (s.get("noise_db", 0) / 20)
            y[:, -int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))
            a = int(at * SR)
            song[:, a:a + y.shape[1]] += y[:, :song.shape[1] - a]
        wavfile.write(out / f"swap-{name}.wav", SR, (song.T / np.abs(song).max() * 0.8).astype(np.float32))
        print(out / f"swap-{name}.wav")


if __name__ == "__main__":
    main(json.loads(pathlib.Path(sys.argv[1]).read_text()))
