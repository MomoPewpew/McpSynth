"""Effects. Feedback effects are computed in blocks no longer than their
shortest delay, which keeps them vectorized and exact."""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from .schema import EQ, Chorus, Delay, Distortion, Reverb


def tail_seconds(effects) -> float:
    t = 0.0
    for e in effects:
        if isinstance(e, Reverb):
            t += e.decay_s * 1.1 + e.predelay_ms / 1000
        elif isinstance(e, Delay) and e.feedback > 0:
            t += e.time_s * (1 + math.log(1e-4) / math.log(e.feedback))
        elif isinstance(e, Delay):
            t += e.time_s
        elif isinstance(e, Chorus):
            t += 0.05
    return min(t, 30.0)


def apply(e, x: np.ndarray, sr: int, seed: int) -> np.ndarray:
    if isinstance(e, EQ):
        return eq(e, x, sr)
    if isinstance(e, Distortion):
        return distortion(e, x)
    if isinstance(e, Chorus):
        return chorus(e, x, sr)
    if isinstance(e, Delay):
        return delay(e, x, sr)
    if isinstance(e, Reverb):
        return reverb(e, x, sr)
    raise ValueError(f"unknown effect {e}")


# --------------------------------------------------------------------------- EQ

def _shelf(kind: str, f0: float, gain_db: float, sr: int):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / 2 * np.sqrt(2)  # S = 1
    sa = 2 * np.sqrt(A) * alpha
    if kind == "low":
        b = [A * ((A + 1) - (A - 1) * cw + sa), 2 * A * ((A - 1) - (A + 1) * cw), A * ((A + 1) - (A - 1) * cw - sa)]
        a = [(A + 1) + (A - 1) * cw + sa, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sa]
    else:
        b = [A * ((A + 1) + (A - 1) * cw + sa), -2 * A * ((A - 1) + (A + 1) * cw), A * ((A + 1) + (A - 1) * cw - sa)]
        a = [(A + 1) - (A - 1) * cw + sa, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sa]
    return np.array(b) / a[0], np.array(a) / a[0]


def eq(e: EQ, x, sr):
    if e.low_cut_hz > 20:
        b, a = signal.butter(2, e.low_cut_hz, "highpass", fs=sr)
        x = signal.lfilter(b, a, x, axis=-1)
    if e.high_cut_hz < 20000:
        b, a = signal.butter(2, min(e.high_cut_hz, 0.45 * sr), "lowpass", fs=sr)
        x = signal.lfilter(b, a, x, axis=-1)
    if e.low_shelf_db:
        b, a = _shelf("low", 200, e.low_shelf_db, sr)
        x = signal.lfilter(b, a, x, axis=-1)
    if e.high_shelf_db:
        b, a = _shelf("high", 5000, e.high_shelf_db, sr)
        x = signal.lfilter(b, a, x, axis=-1)
    return x


# --------------------------------------------------------------------------- distortion

def distortion(e: Distortion, x):
    g = 10 ** (e.drive_db / 20)
    if e.mode == "bitcrush":
        q = 2 ** (e.bits - 1)
        wet = np.round(np.clip(x * g, -1, 1) * q) / q
    else:
        up = signal.resample_poly(x, 4, 1, axis=-1)  # 4x oversampling against aliasing
        if e.mode == "soft":
            w = np.tanh(up * g)
        elif e.mode == "hard":
            w = np.clip(up * g, -1, 1)
        else:  # fold
            w = np.sin(up * g * np.pi / 2)
        wet = signal.resample_poly(w, 1, 4, axis=-1)[..., :x.shape[-1]]
    out = (1 - e.mix) * x + e.mix * wet
    return out * 10 ** (e.output_db / 20)


# --------------------------------------------------------------------------- chorus

def chorus(e: Chorus, x, sr):
    n = x.shape[-1]
    idx = np.arange(n, dtype=np.float64)
    t = idx / sr
    wet = np.zeros_like(x)
    for v in range(e.voices):
        for ch in range(2):
            phase = v / e.voices + 0.25 * ch
            d = (e.delay_ms + e.depth_ms * 0.5 * (1 + np.sin(2 * np.pi * (e.rate_hz * t + phase)))) * sr / 1000
            wet[ch] += np.interp(idx - d, idx, x[ch], left=0.0)
    wet /= e.voices
    return (1 - e.mix * 0.5) * x + e.mix * wet


# --------------------------------------------------------------------------- delay

def _onepole(fc, sr):
    p = np.exp(-2 * np.pi * fc / sr)
    return np.array([1 - p]), np.array([1, -p])


def delay(e: Delay, x, sr):
    n = x.shape[-1]
    D = max(1, int(e.time_s * sr))
    b, a = _onepole(e.tone_hz, sr)
    w = np.zeros((2, n + D))  # w[:, i] = delay-line output at sample i
    zi = np.zeros((2, 1))
    inp = x if not e.ping_pong else np.stack([x.mean(0), np.zeros(n)])
    for s in range(0, n, D):
        e_ = min(s + D, n)
        prev = w[:, s:e_]  # delay output for this block (already computed)
        fb, zi = signal.lfilter(b, a, prev, axis=-1, zi=zi)
        fb *= e.feedback
        if e.ping_pong:
            fb = fb[::-1]
        w[:, s + D:e_ + D] = inp[:, s:e_] + fb
    wet = w[:, :n]
    return (1 - e.mix) * x + e.mix * wet


# --------------------------------------------------------------------------- reverb (FDN)

_FDN_MS = np.array([29.7, 37.1, 41.1, 43.7, 53.0, 59.9, 67.7, 73.1])
_DIFF_MS = (4.8, 3.6, 12.7, 9.3)


def _allpass(x, D, g=0.7):
    """Schroeder allpass y[n] = -g x[n] + x[n-D] + g y[n-D], blockwise."""
    n = x.shape[-1]
    xp = np.concatenate([np.zeros(x.shape[:-1] + (D,)), x], -1)
    y = np.zeros(x.shape[:-1] + (n + D,))
    for s in range(0, n, D):
        e = min(s + D, n)
        y[..., s + D:e + D] = -g * xp[..., s + D:e + D] + xp[..., s:e] + g * y[..., s:e]
    return y[..., D:]


def _hadamard(k: int) -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < k:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(k)


def reverb(e: Reverb, x, sr):
    n = x.shape[-1]
    pre = int(e.predelay_ms * sr / 1000)
    src = np.pad(x, ((0, 0), (pre, 0)))[:, :n]
    for ms in _DIFF_MS:
        src = _allpass(src, max(1, int(ms * sr / 1000)))

    lengths = np.round(_FDN_MS * (0.35 + 1.1 * e.size) * sr / 1000).astype(int)
    B = int(lengths.min())
    k = len(lengths)
    g = 10 ** (-3 * lengths / (sr * e.decay_s))
    H = _hadamard(k)
    inj = np.zeros((k, n))
    inj[: k // 2] = src[0] / np.sqrt(k / 2)
    inj[k // 2:] = src[1] / np.sqrt(k / 2)

    L = int(lengths.max())
    s = np.zeros((k, n + L))  # line inputs (offset by L so negative indices are zero)
    y = np.zeros((k, n))       # line outputs
    b, a = _onepole(e.damping_hz, sr)
    zi = np.zeros((k, 1))
    for n0 in range(0, n, B):
        n1 = min(n0 + B, n)
        for i in range(k):
            y[i, n0:n1] = s[i, L + n0 - lengths[i]:L + n1 - lengths[i]]
        damped, zi = signal.lfilter(b, a, y[:, n0:n1], axis=-1, zi=zi)
        s[:, L + n0:L + n1] = inj[:, n0:n1] + H @ (g[:, None] * damped)

    signs_l = np.array([1, -1, 1, -1, 1, -1, 1, -1])
    signs_r = np.array([1, 1, -1, -1, 1, 1, -1, -1])
    wl = signs_l @ y / np.sqrt(k)
    wr = signs_r @ y / np.sqrt(k)
    mid, side = (wl + wr) / 2, (wl - wr) / 2 * e.width
    wet = np.stack([mid + side, mid - side]) * 0.9
    return (1 - e.mix) * x + e.mix * wet
