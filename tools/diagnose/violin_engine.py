"""Why the engine's fitted violin (twin strings + per-channel bow tables) lost to the offline trend hybrid: its
render with the non-harmonic part stripped; the fitted tables applied offline to the library synth's harmonics
(L table on the left channel, R on the right); the twin strings stripped."""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import violin as V
from scipy.io import wavfile
SR = V.SR
lib_wav, fit_wav, twin_wav, fit_json = sys.argv[1:5]
fit = json.load(open(fit_json))
def notes_of(path):
    sr, y = wavfile.read(path); y = y.T.astype(float)
    return [y[:, int(i * (V.DUR + V.GAP) * SR):int(i * (V.DUR + V.GAP) * SR) + int((V.DUR + 0.4) * SR)] for i in range(len(V.NOTES))]
def table_db(table, key, ratios):
    ks = [e["key"] for e in table]
    def c(e):
        p = np.array(e["points"]); return np.interp(ratios, p[:, 0], p[:, 1])
    if key <= ks[0]: return c(table[0])
    if key >= ks[-1]: return c(table[-1])
    i = max(j for j in range(len(ks)) if ks[j] <= key); t = (key - ks[i]) / (ks[i + 1] - ks[i])
    return (1 - t) * c(table[i]) + t * c(table[i + 1])
lib, fitn, twin = notes_of(lib_wav), notes_of(fit_wav), notes_of(twin_wav)
seqs = {}
for i, (name, key) in enumerate(V.NOTES):
    f0 = 440 * 2 ** ((key - 69) / 12); n = lib[i].shape[1]
    Hl, _, phl = V.harmonics(lib[i], V.track(lib[i], f0))
    G = {h: np.array([10 ** (table_db(fit["oscillators"][c]["excitation"], key, np.array([h]))[0] / 20) for c in (0, 1)]) for h in Hl}
    v = {"tables_offline": V.synth_from({h: Hl[h] * G[h][:, None] for h in Hl}, phl, n)}
    Hf, _, phf = V.harmonics(fitn[i], V.track(fitn[i], f0)); v["fit_stripped"] = V.synth_from(Hf, phf, n); v["fit"] = fitn[i]
    Ht, _, pht = V.harmonics(twin[i], V.track(twin[i], f0)); v["twin_stripped"] = V.synth_from(Ht, pht, n)
    for k, x in v.items(): seqs.setdefault(k, []).append(V.finish(x))
paths = {}
for k, parts in seqs.items():
    gap = np.zeros((2, int(0.3 * SR))); seq = np.concatenate(sum([[p, gap] for p in parts], []), axis=1)
    seq = seq / max(1e-9, np.abs(seq).max()) * 0.5; p = V.OUT / f"h6_{k}.wav"
    wavfile.write(p, SR, seq.T.astype(np.float32)); paths[k] = str(p)
print(json.dumps(paths, indent=1))
