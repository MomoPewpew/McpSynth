"""The synth's 'fuzziness' lives inside its harmonics: measure each harmonic's fast phase and level wobble
(above 3 Hz, real vs synth), and swap it both ways."""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import violin as V
from scipy.io import wavfile
SR = V.SR; s = slice(int(0.35*SR), int(2.1*SR)); CUT = 3.0
def split(z):
    """slow (<CUT Hz) and fast parts of a harmonic's log-level and phase."""
    a = np.log(np.abs(z) + 1e-12); p = np.unwrap(np.angle(z), axis=-1)
    return V.lp(a, CUT), a - V.lp(a, CUT), V.lp(p, CUT), p - V.lp(p, CUT)
def make(z, la, fa, lp_, fp): return np.exp(la + fa + 1j*(lp_ + fp))
sy_all = V.load_synth(); seqs = {}; stats = {}
for i, (name, key) in enumerate(V.NOTES):
    f0 = 440*2**((key-69)/12); y = V.load_real(name); Hr, rr, ph = V.harmonics(y, V.track(y, f0))
    sy = sy_all[i]; Hs, rs, phs = V.harmonics(sy, V.track(sy, f0), nmax=len(Hr)); n = sy.shape[1]; m = min(n, y.shape[1])
    st = []
    for h in sorted(Hr)[:20]:
        if h not in Hs: continue
        _, far, _, fpr = split(Hr[h]); _, fas, _, fps = split(Hs[h])
        st.append((h, round(float(np.std(fpr[:, s])), 3), round(float(np.std(fps[:, s])), 3),
                   round(float(np.std(far[:, s])*8.686), 2), round(float(np.std(fas[:, s])*8.686), 2)))
    stats[name] = st
    v = {}
    Hs_no_fp, Hs_no_fa, Hs_none, Hr_fuzz = {}, {}, {}, {}
    for h in Hs:
        la, fa, lp_, fp = split(Hs[h])
        Hs_no_fp[h] = make(None, la, fa, lp_, 0); Hs_no_fa[h] = make(None, la, 0, lp_, fp); Hs_none[h] = make(None, la, 0, lp_, 0)
    for h in Hr:
        la, fa, lp_, fp = split(Hr[h]); z = make(None, la, fa, lp_, fp)
        if h in Hs:
            _, fas, _, fps = split(Hs[h]); fa2 = fa.copy(); fp2 = fp.copy()
            fa2[:, :m] = fas[:, :m]; fp2[:, :m] = fps[:, :m]; z = make(None, la, fa2, lp_, fp2)
        Hr_fuzz[h] = z
    Hs_real_both, Hs_real_level, Hs_real_phase = {}, {}, {}
    for h in Hs:
        la, fa, lp_, fp = split(Hs[h])
        if h in Hr:
            _, far, _, fpr = split(Hr[h]); fa2 = np.zeros_like(fa); fp2 = np.zeros_like(fp)
            fa2[:, :m] = far[:, :m]; fp2[:, :m] = fpr[:, :m]
        else:
            fa2, fp2 = fa, fp
        Hs_real_both[h] = make(None, la, fa2, lp_, fp2); Hs_real_level[h] = make(None, la, fa2, lp_, fp); Hs_real_phase[h] = make(None, la, fa, lp_, fp2)
    v["synth_real_wobble"] = V.synth_from(Hs_real_both, phs, n)
    v["synth_real_level_wobble"] = V.synth_from(Hs_real_level, phs, n)
    v["synth_real_phase_wobble"] = V.synth_from(Hs_real_phase, phs, n)
    v["synth_stripped"] = V.synth_from(Hs, phs, n)
    v["synth_no_wobble"] = V.synth_from(Hs_none, phs, n)
    v["real_with_synth_wobble"] = V.synth_from(Hr_fuzz, ph, y.shape[1])
    v["real_harmonics"] = V.synth_from(Hr, ph, y.shape[1]); v["original"] = y
    for k, x in v.items(): seqs.setdefault(k, []).append(V.finish(x))
paths = {}
for k, parts in seqs.items():
    gap = np.zeros((2, int(0.3*SR))); seq = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
    seq = seq / max(1e-9, np.abs(seq).max()) * 0.5; p = V.OUT / f"h4_{k}.wav"
    wavfile.write(p, SR, seq.T.astype(np.float32)); paths[k] = str(p)
json.dump(stats, open(V.OUT / "fuzz.json", "w"))
print("h, phase wobble rad real/synth, level wobble dB real/synth")
for k, st in stats.items(): print(k, st[:12])
print(json.dumps(paths, indent=1))
