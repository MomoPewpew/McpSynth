"""Fingerprint of a struck-string note, from a recording or a render: what a fit compares.

- f0 and B: the partial frequencies f_k = k f0 sqrt(1 + B k^2) (stiffness)
- early: partial levels in the first 100 ms after the onset, dB below the strongest (hammer, strike position)
- decay: each partial's decay rate over 0.3-3 s, dB/s (string loss, brightness)
- env: the overall level every 50 ms for 4 s, dB below the peak (two-stage decay, beating)
- attack: the first 40 ms in third-octave bands (63 Hz-12.5 kHz), dB below the loudest band: everything the
  attack holds, partials and the broadband thump and soundboard between them
"""
from __future__ import annotations

import numpy as np
from scipy.io import wavfile

K = 16  # partials
ENV_S, ENV_STEP = 4.0, 0.05


def load(path: str) -> tuple[np.ndarray, float]:
    sr, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x.astype(np.float64) / np.iinfo(x.dtype).max
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x, float(sr)


def _onset(x: np.ndarray) -> int:
    a = np.abs(x)
    return int(np.argmax(a > 0.05 * a.max()))


def _peak_freq(spec, freqs, lo, hi):
    m = (freqs >= lo) & (freqs <= hi)
    if not m.any():
        return None, -np.inf
    i = np.nonzero(m)[0][np.argmax(spec[m])]
    if 0 < i < len(spec) - 1:  # parabolic interpolation on dB
        a, b, c = (20 * np.log10(spec[j] + 1e-20) for j in (i - 1, i, i + 1))
        d = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c != 0 else 0.0
        return freqs[i] + d * (freqs[1] - freqs[0]), b - 0.25 * (a - c) * d
    return freqs[i], 20 * np.log10(spec[i] + 1e-20)


def partials(x, sr, f0_guess, t0=0.1, dur=1.0):
    """f0, B and the measured partial frequencies, from a window after the attack."""
    s = int(t0 * sr)
    seg = x[s:s + int(dur * sr)]
    n = 1 << int(np.ceil(np.log2(len(seg) * 4)))
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    f0, B = f0_guess, 0.0
    fk = {}
    for _ in range(3):
        fk = {}
        for k in range(1, K + 1):
            pred = k * f0 * np.sqrt(1 + B * k * k)
            if pred > 0.45 * sr:
                break
            f, lvl = _peak_freq(spec, freqs, pred * 0.985, pred * 1.015)
            if f is not None:
                fk[k] = (f, lvl)
        ks = np.array([k for k in fk if fk[k][1] > max(v[1] for v in fk.values()) - 50])
        if len(ks) >= 3:
            # f_k^2 / k^2 = f0^2 + f0^2 B k^2: a line in k^2
            y = np.array([fk[k][0] ** 2 / k ** 2 for k in ks])
            A = np.vstack([np.ones(len(ks)), ks.astype(float) ** 2]).T
            c0, c1 = np.linalg.lstsq(A, y, rcond=None)[0]
            f0 = float(np.sqrt(max(c0, 1e-6)))
            B = float(max(c1 / c0, 0.0))
    return f0, B


def _partial_track(x, sr, f0, B, t_hop=0.02):
    """Amplitude (dB) of each partial over time: a Goertzel-like projection on windows of ~6 periods."""
    win = int(max(6 * sr / f0, 0.03 * sr))
    hop = int(t_hop * sr)
    w = np.hanning(win)
    starts = np.arange(0, len(x) - win, hop)
    out = np.full((K, len(starts)), -200.0)
    t = np.arange(win) / sr
    for k in range(1, K + 1):
        fk = k * f0 * np.sqrt(1 + B * k * k)
        if fk > 0.45 * sr:
            break
        ph = np.exp(-2j * np.pi * fk * t) * w
        for j, s in enumerate(starts):
            out[k - 1, j] = 20 * np.log10(abs(np.dot(x[s:s + win], ph)) * 2 / w.sum() + 1e-12)
    return out, (starts + win / 2) / sr


def fingerprint(x: np.ndarray, sr: float, f0_guess: float) -> dict:
    x = x[_onset(x):]
    f0, B = partials(x, sr, f0_guess)
    tr, tt = _partial_track(x[:int(3.5 * sr)], sr, f0, B)
    early = tr[:, tt <= 0.1].max(axis=1)
    early = np.maximum(early - early.max(), -60.0)
    decay = np.zeros(K)
    m = (tt >= 0.3) & (tt <= 3.0)
    for k in range(K):
        y = tr[k, m]
        ok = y > y.max() - 50 if len(y) else []
        if len(y) and np.count_nonzero(ok) > 5:
            decay[k] = -np.polyfit(tt[m][ok], y[ok], 1)[0]  # dB/s, positive = decaying
    step = int(ENV_STEP * sr)
    frames = [x[j * step:(j + 1) * step] for j in range(int(round(ENV_S / ENV_STEP)))]
    env = np.array([10 * np.log10(np.mean(f ** 2) + 1e-20) if len(f) else -200.0 for f in frames])
    env = np.maximum(env - env.max(), -80.0)
    a = x[:int(0.04 * sr)]
    sp = np.abs(np.fft.rfft(a * np.hanning(len(a)), 1 << 14)) ** 2
    fr = np.fft.rfftfreq(1 << 14, 1 / sr)
    centers = 63 * 2 ** (np.arange(24) / 3)
    bands = np.array([10 * np.log10(sp[(fr >= c * 2 ** -(1 / 6)) & (fr < c * 2 ** (1 / 6))].sum() + 1e-20) for c in centers])
    attack = np.maximum(bands - bands.max(), -60.0)
    # the body of the sound, 0.3-1.5 s: third-octave levels below the total (the low boom, energy between partials)
    a = x[int(0.3 * sr):int(1.5 * sr)]
    sp = np.abs(np.fft.rfft(a * np.hanning(len(a)), 1 << 17)) ** 2
    fr = np.fft.rfftfreq(1 << 17, 1 / sr)
    bands = np.array([sp[(fr >= c * 2 ** -(1 / 6)) & (fr < c * 2 ** (1 / 6))].sum() for c in centers])
    body = np.maximum(10 * np.log10(bands / bands.sum() + 1e-20), -70.0)
    return {"f0": f0, "B": B, "early": early, "decay": decay, "env": env, "attack": attack, "body": body}


def distance(a: dict, b: dict, parts: bool = False):
    """How far fingerprint b is from a (the recording); parts=True also returns the terms."""
    kk = np.arange(K)
    w_early = np.where(a["early"] > -50, 1.0, 0.3)  # partials that matter, less so the noise floor
    t = {
        "early": np.sqrt(np.mean(w_early * (a["early"] - b["early"]) ** 2)) / 6.0,       # 6 dB off = 1
        "decay": np.sqrt(np.mean(np.where(kk < 10, 1.0, 0.4) * (a["decay"] - b["decay"]) ** 2)) / 3.0,  # 3 dB/s = 1
        "env": np.sqrt(np.mean((a["env"] - b["env"]) ** 2)) / 4.0,                       # 4 dB = 1
        "B": abs(np.log((b["B"] + 1e-6) / (a["B"] + 1e-6))) / np.log(1.5),               # 1.5x = 1
        "attack": np.sqrt(np.mean((a["attack"] - b["attack"]) ** 2)) / 6.0,              # 6 dB off = 1
        "body": np.sqrt(np.mean((a["body"] - b["body"]) ** 2)) / 6.0,                    # 6 dB off = 1
    }
    total = t["early"] + t["decay"] + t["env"] + 0.5 * t["B"] + t["attack"] + t["body"]
    return (total, t) if parts else total
