"""Effects. Feedback effects are computed in blocks no longer than their
shortest delay, which keeps them vectorized and exact."""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from .schema import EQ, Chorus, Compressor, Delay, Distortion, Flanger, Phaser, Reverb, Widener, sync_seconds


def delay_time(e: Delay, bpm: float) -> float:
    return min(sync_seconds(e.sync, bpm), 2.0) if e.sync else e.time_s


def tail_seconds(effects, bpm: float = 120.0) -> float:
    t = 0.0
    for e in effects:
        if isinstance(e, Reverb):
            t += e.decay_s * 1.1 + e.predelay_ms / 1000
        elif isinstance(e, Delay) and e.feedback > 0:
            t += delay_time(e, bpm) * (1 + math.log(1e-4) / math.log(e.feedback))
        elif isinstance(e, Delay):
            t += delay_time(e, bpm)
        elif isinstance(e, (Chorus, Phaser)):
            t += 0.05
        elif isinstance(e, Flanger):
            t += 0.02 + 0.03 * abs(e.feedback) / (1 - abs(e.feedback))
    return min(t, 30.0)


def apply(e, x: np.ndarray, sr: int, seed: int, bpm: float = 120.0, tracks: dict | None = None,
          key: np.ndarray | None = None) -> np.ndarray:
    """tracks: {field: per-sample array} for parameters an LFO moves (stepped on the 64-sample grid).
    key: the sidechain input's peak per sample (None = silent), for compressors with sidechain."""
    t = tracks or {}
    if isinstance(e, EQ):
        return eq(e, x, sr)
    if isinstance(e, Distortion):
        return distortion(e, x, t)
    if isinstance(e, Chorus):
        return chorus(e, x, sr, t)
    if isinstance(e, Delay):
        return delay(e, x, sr, bpm, t)
    if isinstance(e, Reverb):
        return reverb(e, x, sr, t)
    if isinstance(e, Phaser):
        return phaser(e, x, sr, bpm, t)
    if isinstance(e, Flanger):
        return flanger(e, x, sr, bpm, t)
    if isinstance(e, Compressor):
        return compressor(e, x, sr, t, key)
    if isinstance(e, Widener):
        return widener(e, x, sr, t)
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

# 4x oversampling against aliasing, causal so a real-time engine can do the same: zero-stuff, lowpass with a
# Kaiser-windowed sinc (OS_TAPS at the 4x rate), shape, lowpass again, keep every 4th sample. Each filter delays by
# (OS_TAPS-1)/2 samples at 4x, so the wet signal lags by OS_LATENCY samples; the dry signal is delayed to match.
OS_FACTOR = 4
OS_TAPS = 129
OS_LATENCY = (OS_TAPS - 1) // OS_FACTOR  # 32 samples at the base rate
OS_CUTOFF = 0.11  # cycles per 4x sample (= 0.44 x base rate)
OS_BETA = 6.0


def oversampling_taps() -> np.ndarray:
    """Same formula as rust/core/src/fx.rs `oversampling_taps` (Kaiser window via the I0 series)."""
    m = (OS_TAPS - 1) / 2
    k = np.arange(OS_TAPS) - m
    h = 2 * OS_CUTOFF * np.sinc(2 * OS_CUTOFF * k) * np.kaiser(OS_TAPS, OS_BETA)
    return h / h.sum()


def _p(e, field: str, t: dict | None):
    """A parameter: its LFO track (per-sample array) if it has one, else the patch value."""
    return t[field] if t and field in t else getattr(e, field)


def _list(v, n: int) -> list:
    return np.broadcast_to(np.asarray(v, dtype=np.float64), (n,)).tolist()


def distortion(e: Distortion, x, tr=None):
    g = 10 ** (np.asarray(_p(e, "drive_db", tr)) / 20)
    if e.mode == "bitcrush":
        q = 2 ** (e.bits - 1)
        wet = np.round(np.clip(x * g, -1, 1) * q) / q  # np.round: halves to even
        dry = x
    else:
        n = x.shape[-1]
        h = oversampling_taps()
        up = signal.upfirdn(h, x * OS_FACTOR, up=OS_FACTOR, axis=-1)[..., :n * OS_FACTOR]
        if g.ndim:
            g = np.repeat(g, OS_FACTOR)  # an input sample's drive holds for its 4 oversampled outputs
        if e.mode == "soft":
            w = np.tanh(up * g)
        elif e.mode == "hard":
            w = np.clip(up * g, -1, 1)
        else:  # fold
            w = np.sin(up * g * np.pi / 2)
        wet = signal.upfirdn(h, w, down=OS_FACTOR, axis=-1)[..., :n]
        dry = np.pad(x, ((0, 0), (OS_LATENCY, 0)))[..., :n]
    mix = _p(e, "mix", tr)
    out = (1 - mix) * dry + mix * wet
    return out * 10 ** (np.asarray(_p(e, "output_db", tr)) / 20)


# --------------------------------------------------------------------------- chorus

def chorus(e: Chorus, x, sr, tr=None):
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
    mix = _p(e, "mix", tr)
    return (1 - mix * 0.5) * x + mix * wet


# --------------------------------------------------------------------------- delay

def _onepole(fc, sr):
    p = np.exp(-2 * np.pi * fc / sr)
    return np.array([1 - p]), np.array([1, -p])


def delay(e: Delay, x, sr, bpm: float = 120.0, tr=None):
    n = x.shape[-1]
    D = max(1, int(delay_time(e, bpm) * sr + 0.5))
    b, a = _onepole(e.tone_hz, sr)
    w = np.zeros((2, n + D))  # w[:, i] = delay-line output at sample i
    zi = np.zeros((2, 1))
    inp = x if not e.ping_pong else np.stack([x.mean(0), np.zeros(n)])
    for s in range(0, n, D):
        e_ = min(s + D, n)
        prev = w[:, s:e_]  # delay output for this block (already computed)
        fb, zi = signal.lfilter(b, a, prev, axis=-1, zi=zi)
        feedback = _p(e, "feedback", tr)
        fb *= feedback[s:e_] if np.ndim(feedback) else feedback  # the feedback at write time
        if e.ping_pong:
            fb = fb[::-1]
        w[:, s + D:e_ + D] = inp[:, s:e_] + fb
    wet = w[:, :n]
    mix = _p(e, "mix", tr)
    return (1 - mix) * x + mix * wet


# --------------------------------------------------------------------------- reverb (FDN)

_FDN_MS = np.array([23.1, 26.9, 29.7, 31.9, 37.1, 41.1, 43.7, 47.3,
                    53.0, 56.3, 59.9, 63.1, 67.7, 71.3, 73.1, 79.7])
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


SHIM_WINDOW_S = 0.08
"""Shimmer pitch shifter: two read heads crossfading across this window."""
SHIM_LP_HZ = 5000.0
"""The shimmer feedback is lowpassed here first, so octave-climbing content can't alias back down."""
SHIM_K = 7.0
"""Shimmer feedback at shimmer 1 = SHIM_K x mean line length (s) / decay (s): the reverb's loss per pass. Measured,
the tail runs away above ~9x at every decay and size; 7 is a long, slowly fading wash."""


def _shim_taps(t: np.ndarray, ratio: float, W: float, D0: int):
    """The two read heads of the shifter at absolute samples t: delays (2, n) and crossfade gains (2, n)."""
    rate = abs(ratio - 1) / W
    ph = (t * rate) % 1.0
    ds, gs = [], []
    for j in (0.0, 0.5):
        f = (ph + j) % 1.0
        ds.append(D0 + W * ((1 - f) if ratio > 1 else f))  # up: the head runs toward the present
        gs.append(np.sin(np.pi * f) ** 2)
    return np.stack(ds), np.stack(gs)


def reverb(e: Reverb, x, sr, tr=None):
    n = x.shape[-1]
    pre = int(e.predelay_ms * sr / 1000 + 0.5)
    src = np.pad(x, ((0, 0), (pre, 0)))[:, :n]
    for ms in _DIFF_MS:
        src = _allpass(src, max(1, int(ms * sr / 1000)))

    lengths = np.round(_FDN_MS * (0.35 + 1.1 * e.size) * sr / 1000).astype(int)
    B = int(lengths.min())
    k = len(lengths)
    decay = np.asarray(_p(e, "decay_s", tr), dtype=np.float64)
    g = 10 ** (-3 * lengths[:, None] / (sr * np.broadcast_to(decay, (n,))[None, :]))  # (lines, samples)
    H = _hadamard(k)
    inj = np.zeros((k, n))
    inj[: k // 2] = src[0] / np.sqrt(k / 2)
    inj[k // 2:] = src[1] / np.sqrt(k / 2)

    # Each line's delay is slowly modulated (different rate per line) so resonant modes keep moving instead of ringing.
    depth = int(0.0012 * sr)  # 1.2 ms
    rates = np.linspace(0.31, 1.13, k)
    phases = np.arange(k) * 0.618
    L = int(lengths.max()) + depth + 2
    s = np.zeros((k, n + L))  # line inputs (offset by L so negative indices are zero)
    y = np.zeros((k, n))       # line outputs
    b, a = _onepole(e.damping_hz, sr)
    zi = np.zeros((k, 1))
    signs_l = np.tile([1, -1], k // 2)
    signs_r = np.tile([1, 1, -1, -1], k // 4)
    shimmer = np.broadcast_to(np.asarray(_p(e, "shimmer", tr), dtype=np.float64), (n,))
    shim = bool(np.any(shimmer > 0))
    if shim:  # the shifter reads the wet output at least one block (B samples) back: only computed samples
        W = SHIM_WINDOW_S * sr
        ratio = 2 ** (e.shimmer_semitones / 12)
        sb = np.zeros((2, n))
        sbl, sal = _onepole(SHIM_LP_HZ, sr)
        szi = np.zeros((2, 1))
        lm = float(np.mean(lengths)) / sr
        fbs = shimmer * SHIM_K * lm / np.broadcast_to(decay, (n,))  # per sample: shimmer and decay may move
    for n0 in range(0, n, B):
        n1 = min(n0 + B, n)
        if shim:
            tt = np.arange(n0, n1)
            ds, gs = _shim_taps(tt.astype(np.float64), ratio, W, B)
            for c in range(2):
                acc = np.zeros(n1 - n0)
                for j in range(2):
                    pos = tt - ds[j]
                    i0 = np.floor(pos).astype(np.int64)
                    fr = pos - i0
                    ok0, ok1 = i0 >= 0, i0 + 1 >= 0
                    va = np.where(ok0, sb[c, np.maximum(i0, 0)], 0.0)
                    vb = np.where(ok1, sb[c, np.maximum(i0 + 1, 0)], 0.0)
                    acc += gs[j] * (va * (1 - fr) + vb * fr)
                lo, hi = (0, k // 2) if c == 0 else (k // 2, k)
                inj[lo:hi, n0:n1] += fbs[n0:n1] * acc
        t = np.arange(n0, n1) / sr
        for i in range(k):
            m = depth * 0.5 * (1 + np.sin(2 * np.pi * (rates[i] * t + phases[i])))
            pos = L + np.arange(n0, n1) - lengths[i] - m  # always < L + n0: only already-computed samples
            i0 = pos.astype(np.int64)
            fr = pos - i0
            y[i, n0:n1] = s[i, i0] * (1 - fr) + s[i, i0 + 1] * fr
        damped, zi = signal.lfilter(b, a, y[:, n0:n1], axis=-1, zi=zi)
        s[:, L + n0:L + n1] = inj[:, n0:n1] + H @ (g[:, n0:n1] * damped)
        if shim:  # this block's wet output, lowpassed, for the shifter
            bl = signs_l @ y[:, n0:n1] / np.sqrt(k)
            br = signs_r @ y[:, n0:n1] / np.sqrt(k)
            bm, bs = (bl + br) / 2, (bl - br) / 2 * e.width
            sb[:, n0:n1], szi = signal.lfilter(sbl, sal, np.stack([bm + bs, bm - bs]) * 0.9, axis=-1, zi=szi)

    wl = signs_l @ y / np.sqrt(k)
    wr = signs_r @ y / np.sqrt(k)
    mid, side = (wl + wr) / 2, (wl - wr) / 2 * e.width
    wet = np.stack([mid + side, mid - side]) * 0.9
    mix = _p(e, "mix", tr)
    return (1 - mix) * x + mix * wet


# --------------------------------------------------------------------------- phaser, flanger

def _sweep_rate(e, bpm: float) -> float:
    return 1.0 / sync_seconds(e.sync, bpm) if e.sync else e.rate_hz


def phaser(e: Phaser, x, sr, bpm: float = 120.0, tr=None):
    """First-order all-pass stages swept by a sine (right channel a quarter cycle later), with feedback."""
    n = x.shape[-1]
    t = np.arange(n) / sr
    rate = _sweep_rate(e, bpm)
    wet = np.empty_like(x)
    for ch in range(2):
        fc = np.minimum(e.center_hz * 2 ** (2 * e.depth * np.sin(2 * np.pi * (rate * t + 0.25 * ch))), 0.45 * sr)
        k = np.tan(np.pi * fc / sr)
        a = ((k - 1) / (k + 1)).tolist()
        xs = x[ch].tolist()
        zx = [0.0] * e.stages
        zy = [0.0] * e.stages
        last = 0.0
        out = [0.0] * n
        fb = _list(_p(e, "feedback", tr), n)
        for i in range(n):
            u = xs[i] + fb[i] * last
            ai = a[i]
            for s in range(e.stages):
                y = ai * u + zx[s] - ai * zy[s]
                zx[s] = u
                zy[s] = y
                u = y
            last = u
            out[i] = u
        wet[ch] = out
    mix = _p(e, "mix", tr)
    return x * (1 - mix / 2) + wet * (mix / 2)


def flanger(e: Flanger, x, sr, bpm: float = 120.0, tr=None):
    """Swept short delay (right channel a quarter cycle later) with feedback, read with linear interpolation."""
    n = x.shape[-1]
    t = np.arange(n) / sr
    rate = _sweep_rate(e, bpm)
    wet = np.empty_like(x)
    for ch in range(2):
        d = ((e.delay_ms + e.depth_ms * 0.5 * (1 + np.sin(2 * np.pi * (rate * t + 0.25 * ch)))) * sr / 1000).tolist()
        xs = x[ch].tolist()
        w = [0.0] * n
        out = [0.0] * n
        fb = _list(_p(e, "feedback", tr), n)
        for i in range(n):
            p = i - d[i]
            j = math.floor(p)
            fr = p - j
            a = w[j] if j >= 0 else 0.0
            b = w[j + 1] if j + 1 >= 0 else 0.0
            y = a + (b - a) * fr
            w[i] = xs[i] + fb[i] * y
            out[i] = y
        wet[ch] = out
    mix = _p(e, "mix", tr)
    return x * (1 - mix / 2) + wet * (mix / 2)


# --------------------------------------------------------------------------- dynamics, width

def compressor(e: Compressor, x, sr, tr=None, key=None):
    """Feed-forward, stereo-linked peak compressor: gain computed in dB with a soft knee, smoothed with separate
    attack and release."""
    n = x.shape[-1]
    att = math.exp(-1 / (e.attack_ms / 1000 * sr))
    rel = math.exp(-1 / (e.release_ms / 1000 * sr))
    slope = -1.0 if e.mode == "limiter" else 1 / e.ratio - 1
    thr_, knee, mk = _list(_p(e, "threshold_db", tr), n), e.knee_db, e.makeup_db
    if e.sidechain:
        peak = (np.zeros(n) if key is None else np.asarray(key[:n], dtype=np.float64)).tolist()
    else:
        peak = np.maximum(np.abs(x[0]), np.abs(x[1])).tolist()
    gain = [0.0] * n
    g = 0.0
    for i in range(n):
        over = 20 * math.log10(max(peak[i], 1e-9)) - thr_[i]
        if 2 * over < -knee:
            gr = 0.0
        elif knee > 0 and 2 * abs(over) <= knee:
            gr = slope * (over + knee / 2) ** 2 / (2 * knee)
        else:
            gr = slope * over
        g = att * g + (1 - att) * gr if gr < g else rel * g + (1 - rel) * gr
        gain[i] = 10 ** ((g + mk) / 20)
    mix = _p(e, "mix", tr)
    return x * (1 - mix) + x * np.asarray(gain) * mix


def widener(e: Widener, x, sr, tr=None):
    mid, side = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
    if e.mono_below_hz > 0:
        b, a = _onepole(e.mono_below_hz, sr)
        side = side - signal.lfilter(b, a, side)
    side = side * _p(e, "width", tr)
    return np.stack([mid + side, mid - side])
