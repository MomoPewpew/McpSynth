"""Is the violin's partial pattern one fixed body curve? Fits level(note, h, ch) = offset(note, ch) - k*20log10(h)
+ B_ch(freq) over all notes and checks (1) leave-one-note-out prediction of each note's pattern, (2) whether
the within-note amplitude swings follow B at the partial's instantaneous frequency (vibrato sweeping the body)."""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import violin as V
from scipy.io import wavfile
from scipy.signal import resample_poly
SR = V.SR; names = {'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
NOTES = [(f"{n}{o}", 12*(o+1)+names[n]) for o in range(3, 8) for n in "CEGA" if 55 <= 12*(o+1)+names[n] <= 96]
EDGES = np.geomspace(180, 14000, int(np.log2(14000/180)*24)+1)
def load(name, dyn):
    sr, y = wavfile.read(V.DIR / f"LLVln_ArcoVib_{name}_{dyn}.wav"); y = resample_poly(y.T.astype(float)/32768, 160, 147, axis=1)
    m = np.abs(y.mean(0)); on = max(0, int(np.argmax(m > 0.03*m.max())) - 480); return y[:, on:on+int(2.6*SR)]
rows = []; frames = []
for name, key in NOTES:
    for dyn in "fp":
        try: y = load(name, dyn)
        except FileNotFoundError: continue
        f0 = 440*2**((key-69)/12); f = V.track(y, f0); H, res, ph = V.harmonics(y, f)
        s = slice(int(0.35*SR), int(2.1*SR))
        for h, z in H.items():
            if h*f0 > 13000: continue
            for ch in range(2):
                a = np.abs(z[ch, s]); lvl = 20*np.log10(np.sqrt(np.mean(a**2))+1e-12)
                rows.append((name, dyn, ch, h, h*f0, lvl))
                fr = h*f[s][::480]; ad = 20*np.log10(a[::480]+1e-12)
                frames.append((name, dyn, ch, h, fr, ad, lvl))
rows = np.array(rows, dtype=object)
groups = sorted({(r[0], r[1], r[2]) for r in rows}); gi = {g: i for i, g in enumerate(groups)}
nb = len(EDGES)-1
def design(sel, ch):
    X = []; yv = []
    for r in rows[sel]:
        if r[2] != ch: continue
        x = np.zeros(len(groups)+1+nb); x[gi[(r[0], r[1], r[2])]] = 1; x[len(groups)] = -20*np.log10(r[3])
        b = np.clip(np.searchsorted(EDGES, r[4])-1, 0, nb-1); x[len(groups)+1+b] = 1
        X.append(x); yv.append(r[5])
    return np.array(X), np.array(yv)
def fit(X, yv, lam=3.0):
    D = np.zeros((nb-1, X.shape[1])); o = len(groups)+1
    for i in range(nb-1): D[i, o+i] = -1; D[i, o+i+1] = 1
    R = np.eye(X.shape[1])[o:]*0.1
    A = np.vstack([X, lam*D, R]); b = np.concatenate([yv, np.zeros(nb-1), np.zeros(nb)])
    return np.linalg.lstsq(A, b, rcond=None)[0]
out = {}
for ch in (0, 1):
    X, yv = design(np.ones(len(rows), bool), ch); w = fit(X, yv)
    out[f"k_ch{ch}"] = round(float(w[len(groups)]), 2)
    out[f"body_db_ch{ch}"] = [round(float(v), 1) for v in w[len(groups)+1:]]
    # leave one note out: predict its pattern from the others (offset refit only)
    errs_b, errs_s = [], []
    for name in sorted({r[0] for r in rows}):
        tr = np.array([r[0] != name for r in rows]); te = ~tr
        Xt, yt = design(tr, ch); wt = fit(Xt, yt)
        Xe, ye = design(te, ch)
        if len(ye) < 4: continue
        pred_b = Xe[:, len(groups):] @ wt[len(groups):]; pred_s = Xe[:, len(groups)] * wt[len(groups)]
        for p, e in ((pred_b, errs_b), (pred_s, errs_s)):
            r = ye - p; e.append(np.std(r - 0))  # offset removed below
        errs_b[-1] = np.std((ye - pred_b) - np.mean(ye - pred_b)); errs_s[-1] = np.std((ye - pred_s) - np.mean(ye - pred_s))
    out[f"LOO_pattern_err_db_ch{ch}"] = {"fixed_body": round(float(np.mean(errs_b)), 2), "smooth_slope_only": round(float(np.mean(errs_s)), 2)}
    # vibrato swings: within-note dB change vs body-curve change at the instantaneous frequency
    body = w[len(groups)+1:]; cen = np.sqrt(EDGES[:-1]*EDGES[1:])
    cs = []
    for (name, dyn, c, h, fr, ad, lvl) in frames:
        if c != ch or np.ptp(fr) < 1 or lvl < -70: continue
        bc = np.interp(np.log(fr), np.log(cen), body)
        if np.std(bc) < 0.3: continue
        cs.append(np.corrcoef(ad - ad.mean(), bc - bc.mean())[0, 1])
    out[f"swing_vs_body_corr_ch{ch}"] = {"median": round(float(np.median(cs)), 2), "n": len(cs), "frac_pos": round(float(np.mean(np.array(cs) > 0)), 2)}
out["notes"] = sorted({r[0] for r in rows}); out["edges_hz"] = [round(float(e)) for e in EDGES]
json.dump(out, open(V.OUT / "body.json", "w"))
print(json.dumps({k: v for k, v in out.items() if not k.startswith("body_db") and k != "edges_hz"}, indent=1))
