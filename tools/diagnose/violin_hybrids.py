"""The synth's notes with the real partial pattern (static, per channel), plus the real amplitude swings and
residual; a neighbouring sampled note's pattern; the pattern's smooth trend only."""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import violin as V
from scipy.io import wavfile
SR = V.SR; s = slice(int(0.35*SR), int(2.1*SR))
NEIGH = {"G3": "A3", "E4": "G4", "A4": "C5", "E5": "G5", "C6": "E6"}
def rms(z): return np.sqrt(np.mean(np.abs(z[:, s])**2, axis=1))  # per channel
def analyse(y, f0):
    f = V.track(y, f0); H, res, ph = V.harmonics(y, f); return H, res, ph
synth = V.load_synth(); seqs = {}
for (name, key), sy in zip(V.NOTES, synth):
    f0 = 440*2**((key-69)/12); n = sy.shape[1]
    y = V.load_real(name); Hr, rr, _ = analyse(y, f0)
    nb = NEIGH[name]; kn = key + {"A3":2,"G4":3,"C5":3,"G5":3,"E6":4}[nb]
    yn = V.load_real(nb); Hn, _, _ = analyse(yn, 440*2**((kn-69)/12))
    Hs, rs, phs = analyse(sy, f0)
    hs = [h for h in Hs if h in Hr]
    Ls = {h: rms(Hs[h]) for h in hs}; Lr = {h: rms(Hr[h]) for h in hs}
    def scaled(target, swings=False):
        out = {}
        for h in hs:
            g = target[h] / np.maximum(Ls[h], 1e-12)
            z = Hs[h] * g[:, None]
            if swings:
                sw = np.abs(Hr[h]) / np.maximum(Lr[h][:, None], 1e-12)
                m = min(n, sw.shape[1]); z = z.copy()
                env = V.lp(np.abs(Hs[h]) * g[:, None], 1.5)  # the synth's slow envelope ...
                z[:, :m] = env[:, :m] * np.exp(1j*np.angle(Hs[h][:, :m])) * np.clip(sw[:, :m] / np.maximum(V.lp(sw, 1.5)[:, :m], 0.1), 0, 3)  # ... times the real fast swings
            out[h] = z
        return V.synth_from(out, phs, n)
    def pad(x):
        return x[:, :n] if x.shape[1] >= n else np.pad(x, ((0, 0), (0, n - x.shape[1])))
    v = {}
    v["synth"] = sy
    v["pattern"] = scaled(Lr) + rs
    v["pattern_swings"] = scaled(Lr, True) + rs
    v["pattern_swings_resid"] = scaled(Lr, True) + pad(rr) * (np.sqrt(np.mean(sy**2)) / np.sqrt(np.mean(y**2)))
    Ln = {h: rms(Hn[h]) if h in Hn else Lr[h] for h in hs}
    v["neighbour_pattern_swings"] = scaled(Ln, True) + rs
    # smooth trend: per channel, a line in dB over log2(h) through the real levels
    lh = np.log2(np.array(hs, float)); Lt = {}
    for ch in range(2):
        d = 20*np.log10(np.array([Lr[h][ch] for h in hs]) + 1e-12); c = np.polyfit(lh, d, 2, w=np.clip(d - d.max() + 60, 1, None))
        for i, h in enumerate(hs): Lt.setdefault(h, np.zeros(2))[ch] = 10**(np.polyval(c, lh[i])/20)
    v["trend_swings"] = scaled(Lt, True) + rs
    v["original"] = y
    for k, x in v.items(): seqs.setdefault(k, []).append(V.finish(x))
paths = {}
for k, parts in seqs.items():
    gap = np.zeros((2, int(0.3*SR))); seq = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
    seq = seq / max(1e-9, np.abs(seq).max()) * 0.5; p = V.OUT / f"h2_{k}.wav"
    wavfile.write(p, SR, seq.T.astype(np.float32)); paths[k] = str(p)
print(json.dumps(paths, indent=1))
