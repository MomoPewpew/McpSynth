"""Band-limited wavetables, built per note frequency from harmonic spectra.

Every oscillator shape (VA included) is a table of FRAMES frames. Each frame is
defined by its harmonic amplitudes; frames are rendered only up to the harmonics
that fit below Nyquist for the note being played, so there is no aliasing at
the base pitch.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

TABLE_LEN = 2048
FRAMES = 16


def _harmonics(n: int) -> np.ndarray:
    return np.arange(1, n + 1, dtype=np.float64)


def _saw(k):
    return 1.0 / k


def _square(k):
    return np.where(k % 2 == 1, 1.0 / k, 0.0)


def _triangle(k):
    # sign alternation encoded as amplitude sign with sine phase
    s = np.where(k % 2 == 1, 1.0 / (k * k), 0.0)
    return s * np.where(((k - 1) // 2) % 2 == 0, 1.0, -1.0)


def _sine(k):
    return np.where(k == 1, 1.0, 0.0)


def _pulse(k, pw):
    return np.sin(np.pi * k * pw) / k


def _xorshift(seed: int):
    """xorshift64, identical to the Rust engine's generator (numpy's RNG can't be reproduced there)."""
    state = seed
    mask = (1 << 64) - 1
    while True:
        state ^= (state << 13) & mask
        state ^= state >> 7
        state ^= (state << 17) & mask
        yield (state >> 11) / float(1 << 53)


@lru_cache(maxsize=64)
def _digital_spectra(n: int) -> np.ndarray:
    g = _xorshift(1234)
    a = np.zeros((FRAMES, n))
    for fi in range(FRAMES):
        for j in range(n):
            a[fi, j] = 1.0 if j == 0 else next(g) ** 3 / np.sqrt(j + 1)
    return a


def _frame_spectrum(table: str, pos: float, k: np.ndarray, f0: float) -> np.ndarray:
    """Harmonic amplitudes (sine phase) of one frame."""
    if table == "basic":  # sine -> triangle -> saw -> square
        shapes = [_sine(k), _triangle(k), _saw(k), _square(k)]
        x = pos * 3
        i = min(int(x), 2)
        f = x - i
        return (1 - f) * shapes[i] + f * shapes[i + 1]
    if table == "pwm":
        return _pulse(k, 0.5 - 0.45 * pos)
    if table == "harmonic_sweep":  # dark -> bright, like opening a filter
        n_bright = 1 + pos * 60
        return (1.0 / k) * np.exp(-((k - 1) / n_bright) ** 2)
    if table == "odd_even":  # hollow (odd only) -> full (all harmonics)
        return np.where(k % 2 == 1, 1.0 / k, pos / k)
    if table == "sparse":  # organ/bell-ish sparse partials that shift with position
        out = np.zeros_like(k)
        partials = [1, 2, 3, 5, 8, 12, 16, 24]
        weights = [0.9, 0.75, 0.85, 0.7, 0.8, 0.65, 0.9, 0.7]  # fixed (shared with the Rust engine)
        for j, p in enumerate(partials):
            weight = np.clip(1 - abs(pos * (len(partials) - 1) - j) / 2.5, 0, 1)
            out = np.where(k == p, weights[j] * (max(weight, 1.0) if p == 1 else weight), out)
        return out
    if table == "digital":  # seeded random spectra, harsh and animated
        a = _digital_spectra(len(k))
        x = pos * (FRAMES - 1)
        i = min(int(x), FRAMES - 2)
        f = x - i
        return (1 - f) * a[i] + f * a[i + 1]
    if table == "formant":  # vowel morph A -> E -> I -> O -> U (formants fixed in Hz)
        vowels = [  # (F1, F2, F3) Hz
            (800, 1150, 2900), (400, 1600, 2700), (270, 2300, 3000), (450, 800, 2830), (325, 700, 2530)]
        x = pos * (len(vowels) - 1)
        i = min(int(x), len(vowels) - 2)
        f = x - i
        fm = [(1 - f) * a + f * b for a, b in zip(vowels[i], vowels[i + 1])]
        freqs = k * f0
        env = sum(g * np.exp(-0.5 * ((freqs - F) / (0.12 * F + 40)) ** 2) for F, g in zip(fm, (1.0, 0.6, 0.3)))
        return env * (1.0 / np.sqrt(k)) + 0.02 / k
    raise ValueError(f"unknown table {table}")


@lru_cache(maxsize=256)
def harmonic_count(f0: float, sr: int, headroom_semitones: float = 0.0) -> int:
    """Harmonics a table for base frequency f0 holds (all below 0.45 sr even with the pitch modulated up)."""
    f_top = f0 * 2 ** (max(headroom_semitones, 0) / 12)
    return int(max(1, min(TABLE_LEN // 2 - 1, (0.45 * sr) // max(f_top, 1e-3))))


def build_frames(table: str, f0: float, sr: int, headroom_semitones: float = 0.0, pw_frames: bool = False,
                 spectra: np.ndarray | None = None) -> np.ndarray:
    """Return array (FRAMES, TABLE_LEN) normalized to peak 1. spectra: a custom table's complex harmonics
    (frames, H) from schema.WaveTable.spectra, instead of the built-in `table` (one row per frame).

    headroom_semitones: expected upward pitch modulation; fewer harmonics are
    used so that modulated pitch still stays below Nyquist.
    """
    n = harmonic_count(f0, sr, headroom_semitones)
    if spectra is not None:
        m = min(n, spectra.shape[1])
        spec = np.zeros((len(spectra), TABLE_LEN // 2 + 1), dtype=np.complex128)
        spec[:, 1:m + 1] = spectra[:, :m] * (TABLE_LEN / 2)
        frames = np.fft.irfft(spec, TABLE_LEN, axis=-1)
        peak = np.max(np.abs(frames), axis=1, keepdims=True)
        return frames / np.maximum(peak, 1e-9)
    k = _harmonics(n)
    frames = np.zeros((FRAMES, TABLE_LEN))
    for fi in range(FRAMES):
        pos = fi / (FRAMES - 1)
        amps = _frame_spectrum(table, pos, k, f0)
        spec = np.zeros(TABLE_LEN // 2 + 1, dtype=np.complex128)
        spec[1:n + 1] = -1j * amps * (TABLE_LEN / 2)  # sine phase
        frames[fi] = np.fft.irfft(spec, TABLE_LEN)
    peak = np.max(np.abs(frames), axis=1, keepdims=True)
    return frames / np.maximum(peak, 1e-9)


VA_TABLE = {  # VA shape -> (table, fixed position)
    "sine": ("basic", 0.0),
    "triangle": ("basic", 1 / 3),
    "saw": ("basic", 2 / 3),
    "square": ("basic", 1.0),
}


def pw_to_position(pw: np.ndarray) -> np.ndarray:
    """Map pulse width 0.05..0.5..0.95 onto 'pwm' table position (symmetric)."""
    pw = np.clip(pw, 0.05, 0.95)
    d = np.abs(pw - 0.5)  # pulse width w and 1-w sound the same
    return np.clip(d / 0.45, 0, 1)


def lookup(frames: np.ndarray, phase: np.ndarray, position: np.ndarray | float) -> np.ndarray:
    """phase in cycles (any real), position 0..1 (scalar or per-sample)."""
    ph = (phase % 1.0) * TABLE_LEN
    i0 = ph.astype(np.int64)
    fr = ph - i0
    i1 = (i0 + 1) % TABLE_LEN
    i0 %= TABLE_LEN
    nf = frames.shape[0]
    pos = np.clip(np.broadcast_to(position, phase.shape), 0, 1) * (nf - 1)
    f0 = np.minimum(pos.astype(np.int64), nf - 2)
    ff = pos - f0
    a = frames[f0, i0] * (1 - fr) + frames[f0, i1] * fr
    b = frames[f0 + 1, i0] * (1 - fr) + frames[f0 + 1, i1] * fr
    return a * (1 - ff) + b * ff


# --------------------------------------------------------------------------- custom tables
def encode_cycles(cycles: list[np.ndarray]) -> str:
    """Single cycles (any lengths) -> WaveTable.data: their first 256 harmonics as int16 (re, im), base64.
    Each frame is scaled to its own largest coefficient (frames are peak-normalized when played anyway)."""
    import base64
    from .schema import CUSTOM_HARMONICS as H
    out = np.zeros((len(cycles), H, 2))
    for fi, c in enumerate(cycles):
        c = np.asarray(c, dtype=np.float64)
        X = np.fft.rfft(c - c.mean())[1:H + 1] / (len(c) / 2)
        m = min(H, len(X))
        out[fi, :m, 0], out[fi, :m, 1] = X[:m].real, X[:m].imag
        out[fi] *= 32767 / max(np.abs(out[fi]).max(), 1e-12)
    return base64.b64encode(np.round(out).astype("<i2").tobytes()).decode()


def import_wav(path: str, frame_size: int = 2048, max_frames: int = 16) -> dict:
    """A WAV as wavetable cycles. A file holding several whole frames of frame_size samples (Serum and Vital
    export 2048) becomes up to max_frames frames, evenly picked; anything else is one cycle (the whole file)."""
    from scipy.io import wavfile
    sr, x = wavfile.read(path)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if len(x) < 8:
        raise ValueError("the file is too short for a wave cycle")
    count = len(x) // frame_size if len(x) % frame_size == 0 else 0
    if count >= 2:
        idx = np.unique(np.round(np.linspace(0, count - 1, min(max_frames, count))).astype(int))
        cycles = [x[i * frame_size:(i + 1) * frame_size] for i in idx]
        kind = f"{len(cycles)} of {count} frames of {frame_size} samples"
    else:
        cycles = [x]
        kind = f"one cycle of {len(x)} samples"
    if not any(np.abs(c - c.mean()).max() > 1e-6 for c in cycles):
        raise ValueError("the file is silent (or pure DC)")
    return {"data": encode_cycles(cycles), "frames": len(cycles), "read_as": kind}
