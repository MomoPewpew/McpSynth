"""Violin: rebuild the recorded notes from pitch-tracked harmonics, then swap one ingredient at a time with the
synth's (the piano method of milestone 43, for a sustained, vibrato note). Writes renders/diagnose/violin/*.wav."""
import json, sys, numpy as np, pathlib
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, resample_poly
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from mcpsynth.studio import render_patch
OUT = ROOT / "renders" / "diagnose" / "violin"; OUT.mkdir(parents=True, exist_ok=True)
SR = 48000
DIR = pathlib.Path("/mnt/files/Documents/Sample packs/SFZ/Orchestral/VSCO-2-CE/Strings/Solo Violin/Arco Vib")
NOTES = [("G3", 55), ("E4", 64), ("A4", 69), ("E5", 76), ("C6", 84)]
DUR, GAP, FADE = 2.2, 0.6, 0.15
SYNTH = {"name": "v", "oscillators": [{"type": "physical", "model": "string", "exciter": "friction", "decay_s": 10, "bow_noise": 0.4,
         "brightness": 0.8, "position": 0.07, "hardness": 0.7, "level_db": 6, "body": "violin", "body_mix": 0.65}],
         "envelopes": {"amp": {"attack_s": 0.05, "decay_s": 1, "sustain": 0.9, "release_s": 0.4}},
         "lfos": [{"shape": "sine", "rate_hz": 4.8, "fade_in_s": 0.5, "retrigger": True}],
         "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.15}], "master": {"level_db": -13.5}}

def lp(x, hz): return sosfiltfilt(butter(2, hz / (SR / 2), output="sos"), x, axis=-1)

def load_real(name):
    sr, y = wavfile.read(DIR / f"LLVln_ArcoVib_{name}_f.wav"); y = y.T.astype(float) / 32768
    y = resample_poly(y, 160, 147, axis=1)
    m = np.abs(y.mean(0)); on = int(np.argmax(m > 0.03 * m.max())); on = max(0, on - int(0.01 * SR))
    y = y[:, on:on + int((DUR + 0.4) * SR)]
    return y

def load_synth():
    notes = [{"note": k, "start": i * (DUR + GAP), "dur": DUR, "vel": 0.8} for i, (_, k) in enumerate(NOTES)]
    r = render_patch(SYNTH, notes=notes, out_dir=OUT, image=False, check_knobs=False)
    sr, y = wavfile.read(r["wav"]); y = y.T.astype(float)
    if y.ndim == 1: y = np.vstack([y, y])
    outs = []
    for i in range(len(NOTES)):
        a = int(i * (DUR + GAP) * SR); outs.append(y[:, a:a + int((DUR + 0.4) * SR)])
    return outs

def track(y, f0):
    """f0(t) from the strongest of harmonics 1-3, heterodyned at nominal and differentiated."""
    m = y.mean(0); n = len(m); t = np.arange(n) / SR
    best = None
    for h in (1, 2, 3):
        c = m * np.exp(-2j * np.pi * h * f0 * t); b = lp(c.real, f0 * 0.3) + 1j * lp(c.imag, f0 * 0.3)
        e = np.mean(np.abs(b[int(0.2*SR):]))
        if best is None or e > best[0]: best = (e, h, b)
    _, h, b = best
    ph = np.unwrap(np.angle(b)); f = h * f0 + np.gradient(ph) * SR / (2 * np.pi)
    f = lp(f, 25) / h
    f[:int(0.08 * SR)] = np.median(f[int(0.08*SR):int(0.3*SR)])  # the onset's track is noise
    return f

def harmonics(y, f, nmax=None):
    """{h: complex envelope (2, n)} of harmonic h along the tracked pitch, and the residual."""
    P = int(0.25 * SR)  # silence on both sides: the zero-phase lowpasses ring at hard edges
    y0 = y; y = np.pad(y, ((0, 0), (P, P))); f = np.pad(f, (P, P), mode="edge")
    n = y.shape[1]; phase = 2 * np.pi * np.cumsum(f) / SR; f0 = np.median(f)
    nmax = nmax or int(min(16000, SR / 2 - 500) / f0)
    bw = min(40.0, 0.35 * f0); H = {}; tot = np.zeros_like(y)
    for h in range(1, nmax + 1):
        c = np.exp(-1j * h * phase)
        z = np.array([lp((y[ch] * c).real, bw) + 1j * lp((y[ch] * c).imag, bw) for ch in range(2)]) * 2
        H[h] = z; tot += (z * np.conj(c)).real
    H = {h: z[:, P:-P] for h, z in H.items()}
    return H, (y - tot)[:, P:-P], phase[P:-P]

def synth_from(H, phase, n):
    out = np.zeros((2, n))
    for h, z in H.items(): out += (z * np.exp(1j * h * phase)).real
    return out

def mean_level(H, ch=None):
    s = slice(int(0.3 * SR), int(DUR * SR))
    return {h: np.sqrt(np.mean(np.abs(z[:, s]) ** 2, axis=1)) for h, z in H.items()}

def finish(x):
    n = int((DUR + 0.4) * SR); x = x[:, :n]
    if x.shape[1] < n: x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
    g = np.ones(n); a = int(DUR * SR); g[a:a + int(FADE * SR)] = np.linspace(1, 0, int(FADE * SR)); g[a + int(FADE*SR):] = 0
    return x * g

def main():
    synth = load_synth(); seqs = {}; stats = []
    for (name, key), sy in zip(NOTES, synth):
        f0 = 440 * 2 ** ((key - 69) / 12)
        y = load_real(name); n = y.shape[1]
        f = track(y, f0); H, res, ph = harmonics(y, f)
        fs = track(sy, f0); Hs, ress, phs = harmonics(sy, fs, nmax=len(H))
        cents = 1200 * np.log2(f[int(0.4*SR):int(2*SR)] / np.median(f))
        cs = 1200 * np.log2(fs[int(0.4*SR):int(2*SR)] / np.median(fs))
        L, Ls = mean_level(H), mean_level(Hs)
        corr = []
        for h in list(H)[:12]:
            a, b = np.abs(H[h][0]), np.abs(H[h][1]); s = slice(int(0.3*SR), int(DUR*SR))
            corr.append(round(float(np.corrcoef(a[s], b[s])[0, 1]), 2))
        stats.append({"note": name, "vib_cents_sd": round(float(np.std(cents)), 1), "synth_vib_cents_sd": round(float(np.std(cs)), 1),
                      "vib_rate_hz": round(float(np.argmax(np.abs(np.fft.rfft(cents - cents.mean(), 1 << 17))[1:]) + 1) * SR / (1 << 17), 2),
                      "resid_db": round(float(10 * np.log10(np.sum(res ** 2) / np.sum(y ** 2))), 1),
                      "synth_resid_db": round(float(10 * np.log10(np.sum(ress ** 2) / np.sum(sy ** 2))), 1),
                      "real_db": [round(float(20*np.log10(L[h].mean()/max(L[1].mean(),1e-9)+1e-9)),1) for h in range(1, 13)],
                      "synth_db": [round(float(20*np.log10(Ls[h].mean()/max(Ls[1].mean(),1e-9)+1e-9)),1) for h in range(1, 13)],
                      "LR_amp_corr_h1_12": corr})
        v = {}
        full = synth_from(H, ph, n)
        v["rebuild"] = full + res
        v["harmonics_only"] = full
        v["mono"] = np.repeat((full + res).mean(0, keepdims=True), 2, 0)
        # the synth's partial levels (per channel), the real envelopes and pitch
        H2 = {h: z * (Ls[h] / np.maximum(L[h], 1e-12))[:, None] for h, z in H.items()}
        v["synth_levels"] = synth_from(H2, ph, n) + res
        # steady amplitudes: |z| lowpassed at 1.5 Hz (no vibrato-driven swings through the body), real phase
        H3 = {h: lp(np.abs(z), 1.5) * np.exp(1j * np.angle(z)) for h, z in H.items()}
        v["steady_amps"] = synth_from(H3, ph, n) + res
        # the synth's vibrato (pitch track) on the real harmonics
        fsyn = np.median(f) * fs / np.median(fs); phs2 = 2 * np.pi * np.cumsum(fsyn) / SR
        H4 = {h: np.abs(z) * np.exp(1j * (np.angle(z) - lp(np.angle(z), 0.0001) * 0)) for h, z in H.items()}
        v["synth_vibrato"] = synth_from(H4, phs2, n) + res
        # the synth's attack: the real note under the synth note's loudness rise (first 0.8 s)
        es = lp(np.abs(sy).mean(0), 20); er = lp(np.abs(y).mean(0), 20)
        k = int(0.8 * SR); g = np.ones(n)
        rs = es[:k] / max(np.median(es[int(0.8*SR):int(1.6*SR)]), 1e-9); rr = er[:k] / max(np.median(er[int(0.8*SR):int(1.6*SR)]), 1e-9)
        g[:k] = np.clip(rs / np.maximum(rr, 1e-3), 0, 4); g[:k] = np.minimum(g[:k], 4)
        v["synth_attack"] = (full + res) * g
        v["synth"] = sy
        v["original"] = y
        for k2, x in v.items(): seqs.setdefault(k2, []).append(finish(x))
    paths = {}
    for k2, parts in seqs.items():
        gap = np.zeros((2, int(0.3 * SR))); seq = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
        seq = seq / max(1e-9, np.abs(seq).max()) * 0.5
        p = OUT / f"{k2}.wav"; wavfile.write(p, SR, seq.T.astype(np.float32)); paths[k2] = str(p)
    json.dump({"paths": paths, "stats": stats}, open(OUT / "violin.json", "w"), indent=1)
    print(json.dumps(stats, indent=0)); print(paths)

if __name__ == "__main__":
    main()
