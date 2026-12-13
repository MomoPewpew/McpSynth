"""The synth's hiss: the friction bow's rosin jitter (bow_noise) at 0.4 / 0.1 / 0, the synth with its
residual stripped, and both with the real partial pattern and swings."""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import violin as V
from scipy.io import wavfile
SR = V.SR; s = slice(int(0.35*SR), int(2.1*SR))
def rms(z): return np.sqrt(np.mean(np.abs(z[:, s])**2, axis=1))
synths = {}
for nz in (0.4, 0.1, 0.0):
    V.SYNTH["oscillators"][0]["bow_noise"] = nz; V.SYNTH["name"] = f"v-noise{nz}"; synths[nz] = V.load_synth()
def real_pattern(Hs, phs, Hr, n, keep_resid=None):
    out = {}
    for h in Hs:
        if h not in Hr: continue
        Ls, Lr = rms(Hs[h]), rms(Hr[h]); g = Lr / np.maximum(Ls, 1e-12)
        sw = np.abs(Hr[h]); m = min(n, sw.shape[1])
        env = V.lp(np.abs(Hs[h]) * g[:, None], 1.5); z = Hs[h] * g[:, None]
        z[:, :m] = env[:, :m] * np.exp(1j*np.angle(Hs[h][:, :m])) * np.clip(sw[:, :m] / np.maximum(V.lp(sw, 1.5)[:, :m], 0.1), 0, 3)
        out[h] = z
    return V.synth_from(out, phs, n)
seqs = {}; stats = []
for i, (name, key) in enumerate(V.NOTES):
    f0 = 440*2**((key-69)/12); y = V.load_real(name); Hr, rr, ph = V.harmonics(y, V.track(y, f0))
    v = {}
    for nz, ss in synths.items():
        sy = ss[i]; Hs, rs, phs = V.harmonics(sy, V.track(sy, f0), nmax=len(Hr))
        stats.append((name, nz, round(float(10*np.log10(np.sum(rs**2)/np.sum(sy**2))), 1)))
        v[f"noise{nz}"] = sy
        if nz == 0.4:
            v["noise0.4_stripped"] = V.synth_from(Hs, phs, sy.shape[1])
            v["noise0.4_stripped_pattern"] = real_pattern(Hs, phs, Hr, sy.shape[1])
        if nz == 0.0:
            v["noise0_pattern"] = real_pattern(Hs, phs, Hr, sy.shape[1]) + rs
    v["real_harmonics"] = V.synth_from(Hr, ph, y.shape[1]); v["original"] = y
    for k, x in v.items(): seqs.setdefault(k, []).append(V.finish(x))
paths = {}
for k, parts in seqs.items():
    gap = np.zeros((2, int(0.3*SR))); seq = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
    seq = seq / max(1e-9, np.abs(seq).max()) * 0.5; p = V.OUT / f"h3_{k}.wav"
    wavfile.write(p, SR, seq.T.astype(np.float32)); paths[k] = str(p)
print(stats); print(json.dumps(paths, indent=1))
