"""What separates the engine's fitted violin (B) from the offline trend hybrid (A): the rosin noise (each of the twin
strings draws its own), the energy between partials; and whether the curves help beyond the notes' balance.
Args: the fitted patch (recorded balance), its render, an output folder."""
import sys, json, numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import violin as V
from mcpsynth import studio
from scipy.io import wavfile
SR = V.SR; s = slice(int(0.35*SR), int(2.1*SR)); L = int((V.DUR + 0.4)*SR) + int(0.3*SR)
patch, fit_wav, out = json.load(open(sys.argv[1])), sys.argv[2], pathlib.Path(sys.argv[3])
NOTES = [{"note": k, "start": i*(V.DUR+V.GAP), "dur": V.DUR, "vel": 0.9} for i, (_, k) in enumerate(V.NOTES)]
def cut(path):
    sr, y = wavfile.read(path); y = y.T.astype(float); return [y[:, int(i*(V.DUR+V.GAP)*SR):][:, :int((V.DUR+0.4)*SR)] for i in range(5)]
def strip(y, key):
    f0 = 440*2**((key-69)/12); H, r, ph = V.harmonics(y, V.track(y, f0)); return H, r, V.synth_from(H, ph, y.shape[1])
fit = cut(fit_wav)
still = dict(patch, name="gap-noise0", oscillators=[{**o, "bow_noise": 0.0} for o in patch["oscillators"]])
quiet = cut(studio.render_patch(still, notes=NOTES, out_dir=out, image=False, check_knobs=False)["wav"])
def seq_of(name):
    _, y = wavfile.read(V.OUT / name); y = y.T.astype(float); return [y[:, i*L:(i+1)*L] for i in range(5)]
plain, trend = seq_of("h5_synth.wav"), seq_of("h5_trend.wav")
lev = lambda y: np.sqrt(np.mean(y[:, s]**2, axis=1, keepdims=True))
seqs = {}
for i, (name, key) in enumerate(V.NOTES):
    _, r1, st = strip(fit[i], key); _, r0, _ = strip(quiet[i], key)
    c = lambda y: round(float(np.corrcoef(y[0, s], y[1, s])[0, 1]), 2)
    rd = lambda r, y: round(float(10*np.log10(np.mean(r[:, s]**2)/np.mean(y[:, s]**2))), 1)
    print(name, "L/R correlation: hybrid", c(trend[i]), "engine", c(fit[i]), "engine no rosin", c(quiet[i]),
          "| between partials dB: engine", rd(r1, fit[i]), "no rosin", rd(r0, quiet[i]))
    v = {"fit": fit[i], "fit_stripped": st, "fit_norosin": quiet[i]}
    for k, x in v.items(): seqs.setdefault(k, []).append(np.pad(V.finish(x), ((0, 0), (0, int(0.3*SR)))))
    seqs.setdefault("balance_only", []).append(plain[i] * lev(trend[i]) / lev(plain[i]))
for k, parts in seqs.items():
    y = np.concatenate(parts, 1); wavfile.write(V.OUT / f"h7_{k}.wav", SR, (y/np.abs(y).max()*0.5).T.astype(np.float32))
