"""The fitted bow tables against the round 6 trend curves (ranked A) on the same notes: the shapes, and which
difference in the recipe makes them differ (fit weights, the patch's reference take, the measurement)."""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import violin as V
from mcpsynth import excitation as X
SR = V.SR; s = slice(int(0.35*SR), int(2.1*SR))
def rms(z): return np.sqrt(np.mean(np.abs(z[:, s])**2, axis=1))
def trend(lh, d, w): return np.polyval(np.polyfit(lh, d, 2, w=w), lh)
def show(c, hs): c = c - c[0]; return [round(float(c[hs.index(h)]), 1) for h in (1, 2, 3, 4, 6, 8, 12, 16) if h in hs]
sy_all = V.load_synth()
osc = V.SYNTH["oscillators"][0]
takes = X._render_takes(V.SYNTH, [k for _, k in V.NOTES], 0.9, X.BOW_TAKES)
print("curves re harmonic 1, at 1 2 3 4 6 8 12 16")
for i, (name, key) in enumerate(V.NOTES):
    f0 = 440*2**((key-69)/12); y = V.load_real(name); Hr, _, _ = V.harmonics(y, V.track(y, f0))
    sy = sy_all[i]; Hs, _, _ = V.harmonics(sy, V.track(sy, f0), nmax=len(Hr)); hs = [h for h in Hs if h in Hr]
    lh = np.log2(np.array(hs, float))
    for ch in (0, 1):
        R = np.array([rms(Hr[h])[ch] for h in hs]); S = np.array([rms(Hs[h])[ch] for h in hs]); d = 20*np.log10(R/S)
        a = R/R.max()
        R2, P2 = X.bow_levels(y[ch], f0), X._bow_avg(takes[key], f0, ch)
        ks = [h for h in hs if h in R2 and h in P2]; d2 = np.array([R2[h]-P2[h] for h in ks]); l2 = np.log2(np.array(ks, float))
        a2 = 10**((np.array([R2[h] for h in ks])-max(R2.values()))/20)
        P1 = X.bow_levels(sy[ch], f0); k3 = [h for h in ks if h in P1]; d3 = np.array([R2[h]-P1[h] for h in k3]); a3 = 10**((np.array([R2[h] for h in k3])-max(R2.values()))/20)
        print(f"{name} ch{ch}")
        print("   round-6 trend (sqrt amp)        ", show(trend(lh, d, np.sqrt(a)+.05), hs), "n", len(hs))
        print("   same data, amp weights          ", show(trend(lh, d, a+.05), hs))
        print("   matcher data, sqrt amp          ", show(trend(l2, d2, np.sqrt(a2)+.05), ks), "n", len(ks))
        print("   matcher data, amp (= fit1)      ", show(trend(l2, d2, a2+.05), ks))
        print("   matcher data, 1 take, sqrt amp  ", show(trend(np.log2(np.array(k3, float)), d3, np.sqrt(a3)+.05), k3))
