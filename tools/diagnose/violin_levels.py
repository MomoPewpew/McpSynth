"""Clean level tests on the synth's harmonics (non-harmonic part stripped, the synth's own envelopes):
the real static per-channel pattern; its smooth trend only; a plain tilt that matches the real energy above 2 kHz."""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import violin as V
from scipy.io import wavfile
SR = V.SR; s = slice(int(0.35*SR), int(2.1*SR))
def rms(z): return np.sqrt(np.mean(np.abs(z[:, s])**2, axis=1))
sy_all = V.load_synth(); seqs = {}; stats = []
CEN = np.geomspace(150, 16000, 21)  # third-octave-ish centres; the shared curve is smooth in log frequency
def shared_curve():
    pts = []
    for i, (name, key) in enumerate(V.NOTES):
        f0 = 440*2**((key-69)/12); y = V.load_real(name); Hr, _, _ = V.harmonics(y, V.track(y, f0))
        sy = sy_all[i]; Hs, _, _ = V.harmonics(sy, V.track(sy, f0), nmax=len(Hr))
        for h in Hs:
            if h in Hr:
                a, b = rms(Hr[h]).mean(), rms(Hs[h]).mean()
                pts.append((h*f0, 20*np.log10(a/b), a))
    pts = np.array(pts); out = []
    norm = []
    for c in CEN:
        w = np.exp(-0.5*(np.log2(pts[:, 0]/c)/0.33)**2) * np.sqrt(pts[:, 2]/pts[:, 2].max())
        out.append(np.sum(w*pts[:, 1])/max(np.sum(w), 1e-9))
    return np.array(out)
CURVE = shared_curve(); print("shared curve dB at", [int(c) for c in CEN], [round(float(x), 1) for x in CURVE])
for i, (name, key) in enumerate(V.NOTES):
    f0 = 440*2**((key-69)/12); y = V.load_real(name); Hr, rr, ph = V.harmonics(y, V.track(y, f0))
    sy = sy_all[i]; Hs, rs, phs = V.harmonics(sy, V.track(sy, f0), nmax=len(Hr)); n = sy.shape[1]
    hs = [h for h in Hs if h in Hr]; Lr = {h: rms(Hr[h]) for h in hs}; Ls = {h: rms(Hs[h]) for h in hs}
    tot = lambda L, lo, hi: sum(float(np.sum(L[h]**2)) for h in hs if lo <= h*f0 < hi)
    def band(L):
        a = tot(L, 0, 1e9); return [round(10*np.log10(tot(L, lo, hi)/a + 1e-12), 1) for lo, hi in ((0, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))]
    br, bs = band(Lr), band(Ls)
    # norm: keep the synth's total level
    def apply(G):
        Z = {h: Hs[h] * G[h][:, None] for h in hs}; x = V.synth_from(Z, phs, n)
        return x
    k_norm = lambda G: np.sqrt(sum(np.sum((Ls[h]*G[h])**2) for h in hs) / sum(np.sum(Ls[h]**2) for h in hs))
    G_pat = {h: Lr[h]/np.maximum(Ls[h], 1e-12) for h in hs}
    lh = np.log2(np.array(hs, float)); G_tr = {}
    for ch in range(2):
        d = 20*np.log10(np.array([G_pat[h][ch] for h in hs]) + 1e-12); w = np.array([Lr[h][ch] for h in hs]); w = w / w.max()
        c = np.polyfit(lh, d, 2, w=np.sqrt(w) + 0.05)
        for j, h in enumerate(hs): G_tr.setdefault(h, np.zeros(2))[ch] = 10**(np.polyval(c, lh[j])/20)
    # plain tilt (same both channels): dB per octave of harmonic number, solved to match the real share above 2 kHz
    best = None
    for t in np.arange(-12, 12.1, 0.5):
        G = {h: np.full(2, 10**(t*np.log2(h)/20)) for h in hs}
        e = abs(band({h: Ls[h]*G[h] for h in hs})[2] - br[2]) + abs(band({h: Ls[h]*G[h] for h in hs})[3] - br[3])
        if best is None or e < best[0]: best = (e, t, G)
    stats.append({"note": name, "real_band_db": br, "synth_band_db": bs, "tilt_db_per_oct": best[1]})
    G_eq = {h: np.full(2, 10**(np.interp(np.log(h*f0), np.log(CEN), CURVE)/20)) for h in hs}
    stats[-1]["eq_band_db"] = band({h: Ls[h]*G_eq[h] for h in hs})
    v = {"eq": apply(G_eq), "synth": V.synth_from({h: Hs[h] for h in hs}, phs, n), "pattern": apply(G_pat), "trend": apply(G_tr), "tilt": apply(best[2]),
         "real_harmonics": V.synth_from(Hr, ph, y.shape[1]), "original": y}
    for k, x in v.items(): seqs.setdefault(k, []).append(V.finish(x))
paths = {}
for k, parts in seqs.items():
    gap = np.zeros((2, int(0.3*SR))); seq = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
    seq = seq / max(1e-9, np.abs(seq).max()) * 0.5; p = V.OUT / f"h5_{k}.wav"
    wavfile.write(p, SR, seq.T.astype(np.float32)); paths[k] = str(p)
print("bands <1k, 1-2k, 2-4k, 4-8k, 8-16k (dB re total)")
for st in stats: print(st)
print(json.dumps(paths, indent=1))
