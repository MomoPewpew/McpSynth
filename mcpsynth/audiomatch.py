"""Audio to patch: build a patch that sounds like a recorded note.

1. Slice: find the notes in the recording (onsets) and take the clearest one, or the one at a given time.
2. Analyse it: pitch, harmonic spectrum over time, inharmonicity, noise share, loudness and brightness curves,
   vibrato, stereo width. The analysis picks which layouts can make the sound and where each one starts.
3. Refine: a small CMA-ES per layout variant moves the handful of parameters that matter, scored by a perceptual
   distance (multi-resolution log-mel spectrograms, the loudness curve and the long-term spectrum, with level
   normalised away). Variants race under successive halving within a time budget, rendering in parallel.
4. Return the best few as ordinary patches, each with two macros (Brightness, Length) centred on the fit.

Layouts: subtractive (VA through a filter with an envelope), wavetable (a table built from the recording's own
harmonics, swept by an envelope), fm (2 operators with an index envelope), physical (plucked / struck strings and
modal bars, bells, plates) and noise (filtered noise, for unpitched sounds). Each can add a noise layer.
"""
from __future__ import annotations

import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from . import engine
from .schema import Note, Patch

SR = engine.SR
MAX_NOTE_S = 4.0
"""Longest stretch of a note that is matched (a long tail adds render time and little information)."""
PREROLL_S = 0.005
LAYOUTS = ("subtractive", "wavetable", "fm", "physical", "noise")
HOP = 480  # 10 ms analysis frames at 48 kHz


# ---------------------------------------------------------------- loading and slicing

def load_audio(path) -> np.ndarray:
    """Any file the sample importer reads, as stereo float64 at the engine's rate."""
    from .samples import _decode_any
    w = _decode_any(Path(path))
    x = np.asarray(w.data, dtype=np.float64)
    if x.shape[0] == 1:
        x = np.vstack([x, x])
    if int(round(w.sr)) != SR:
        fr = Fraction(SR, int(round(w.sr))).limit_denominator(1000)
        x = signal.resample_poly(x, fr.numerator, fr.denominator, axis=1)
    return x


def _db(p, floor=-200.0):
    return np.maximum(10 * np.log10(np.maximum(p, 1e-30)), floor)


def _frames_db(mono: np.ndarray, hop: int = HOP) -> np.ndarray:
    n = len(mono) // hop
    if n == 0:
        return np.array([-200.0])
    return _db(np.mean(mono[:n * hop].reshape(n, hop) ** 2, axis=1))


def onsets(mono: np.ndarray) -> list[int]:
    """Note starts (samples): spectral flux peaks above an adaptive threshold, at least 80 ms apart, plus the
    first sound."""
    nfft, hop = 1024, 256
    if len(mono) < nfft:
        return [0]
    _, _, Z = signal.stft(mono, SR, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
    L = np.log1p(1000 * np.abs(Z))
    flux = np.maximum(np.diff(L, axis=1), 0).sum(axis=0)
    flux = np.concatenate([[0.0], flux])
    lvl = _db(np.mean(np.abs(Z) ** 2, axis=0))
    med = signal.medfilt(flux, 2 * int(0.25 * SR / hop) + 1)
    mad = np.median(np.abs(flux - np.median(flux))) + 1e-9
    thr = med + 3 * mad + 0.05 * flux.max()
    loud = lvl > lvl.max() - 45
    peaks, _ = signal.find_peaks(np.where(loud, flux, 0), height=thr, distance=max(1, int(0.08 * SR / hop)))
    out = [int(p * hop) for p in peaks]
    first = int(np.argmax(np.abs(mono) > 0.02 * np.abs(mono).max())) if np.abs(mono).max() > 0 else 0
    if not out or out[0] - first > int(0.05 * SR):
        out.insert(0, first)
    return sorted(set(out))


RESTRIKE_DB = 3.0
"""Louder by this than the loudest of the 0.25 s before (a vibrato's period and more): a new stroke."""
GAP_DB = 12.0
"""Or a dip this deep between them (a vibrato's own swing on a violin: up to 9 dB)."""


def note_starts(mono: np.ndarray) -> list[int]:
    """onsets, less those inside a held note: the same pitch on both sides and no jump in level (a violin's vibrato
    and swells read as 3-15 onsets a note), or the same note's own attack, right after its first sound."""
    from .samples import pitch_hz
    on = onsets(mono)
    lv = _frames_db(mono)
    out = on[:1]
    for i, s in enumerate(on[1:], 1):
        end = on[i + 1] if i + 1 < len(on) else len(mono)
        f = s // HOP
        before, after = lv[max(out[-1] // HOP, f - 25):max(1, f)], lv[f:f + 10]
        attack = s - out[-1] < int(0.12 * SR)
        held = len(before) and len(after) and after.max() - before.max() < RESTRIKE_DB \
            and min(after.max(), before.max()) - lv[max(0, f - 8):f + 1].min() < GAP_DB
        if attack or held:
            w = int(0.25 * SR)
            a = pitch_hz(mono[s:s + w] if attack else mono[max(out[-1], s - w):s], SR)
            b = pitch_hz(mono[s:max(min(end, s + w), s + int(0.1 * SR))], SR)
            if a and b and abs(1200 * math.log2(a / b)) < 70:
                continue
        out.append(s)
    return out


def _periodicity(x: np.ndarray) -> float:
    """0..1: how strongly the segment repeats at one period (normalised autocorrelation peak, 40-2000 Hz)."""
    if len(x) < 2048:
        return 0.0
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(np.abs(f) ** 2)[:n]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    lo, hi = int(SR / 2000), min(int(SR / 40), n - 1)
    return float(max(0.0, ac[lo:hi].max())) if hi > lo else 0.0


def find_notes(x: np.ndarray) -> list[dict]:
    """The notes in a recording: [{"start", "end" (samples), "peak_db", "clarity", "score"}], in time order."""
    mono = x.mean(axis=0)
    starts = note_starts(mono)
    lv = _frames_db(mono)
    top = lv.max()
    out = []
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else len(mono)
        f0, f1 = s // HOP, max(s // HOP + 1, nxt // HOP)
        seg = lv[f0:f1]
        if not len(seg):
            continue
        pk = seg.max()
        if pk < top - 35:
            continue
        above = np.nonzero(seg > pk - 50)[0]
        end = min(nxt, s + int((above[-1] + 1) * HOP))
        if end - s < int(0.06 * SR):
            continue
        a = s + int(0.03 * SR)
        clarity = _periodicity(mono[a:a + int(0.12 * SR)])
        dur = (end - s) / SR
        out.append({"start": s, "end": end, "peak_db": round(float(pk - top), 1), "clarity": round(clarity, 3),
                    "score": clarity * min(dur, 2.0) * 10 ** ((pk - top) / 40)})
    return out


def pick_note(x: np.ndarray, at_s: float | None = None) -> tuple[np.ndarray, dict, list[dict]]:
    """The note to match: the one sounding at at_s, else the clearest. Returns (audio from just before its onset,
    at most MAX_NOTE_S, the note, all notes)."""
    ns = find_notes(x)
    if not ns:
        raise ValueError("no note found in the recording (too quiet or too short)")
    if at_s is not None:
        t = int(at_s * SR)
        inside = [n for n in ns if n["start"] <= t < n["end"]]
        nt = inside[0] if inside else min(ns, key=lambda n: abs(n["start"] - t))
    else:
        nt = max(ns, key=lambda n: n["score"])
    s = max(0, nt["start"] - int(PREROLL_S * SR))
    e = min(nt["end"], s + int(MAX_NOTE_S * SR))
    return x[:, s:e], nt, ns


# ---------------------------------------------------------------- analysis

def _f0(mono: np.ndarray) -> float | None:
    from .samples import pitch_hz
    return pitch_hz(mono, SR)


def _harmonics(mono: np.ndarray, f0: float, at: int, K: int, B: float = 0.0) -> np.ndarray:
    """Amplitudes of partials 1..K in a window of ~6 periods (at least 30 ms) starting at sample `at`. A stiff
    string's partials sit above k f0 (f_k = k f0 sqrt(1 + B k^2)); each is read at its stretched place, the
    strongest of a few points around it (a piano's 16th partial is ~4% sharp: measured at 16 f0 it reads as nothing)."""
    win = int(max(6 * SR / f0, 0.03 * SR))
    seg = mono[at:at + win]
    if len(seg) < win:
        seg = np.pad(seg, (0, win - len(seg)))
    w = np.hanning(win)
    sw = seg * w
    t = np.arange(win) / SR
    out = np.zeros(K)
    for k in range(1, K + 1):
        fk = k * f0 * math.sqrt(1 + B * k * k)
        if fk > 0.45 * SR:
            break
        step = 0.25 * SR / win
        out[k - 1] = max(abs(np.dot(sw, np.exp(-2j * np.pi * (fk + d * step) * t))) for d in (-2, -1, 0, 1, 2)) \
            * 2 / w.sum()
    return out


STRETCH_B = np.concatenate([[0.0], np.geomspace(2e-5, 6e-3, 115)])
"""Stiffnesses tried (the last: the 12th partial ~470 cents sharp, a piano's top octave)."""
STRETCH_TELL = 0.004
"""Partials a stiffness moves by more than this share of their frequency show whether it's there."""
STRETCH_GAIN = 6.0
"""How much more sound (dB, mean) those must find where it puts them than on the plain series. Set on recorded notes
(tools/pitchbench.py): 1 false reading in 108 held ones, a grand's curve kept from C1 to A6."""


def _stretch(mono: np.ndarray, f0: float, at: int) -> float:
    """B of f_k = k f0 sqrt(1 + B k^2), from ~0.5 s after the strike: the B whose whole series lies on the most
    sound. 0 unless it beats the plain series clearly without losing a partial that lies on it.
    (Following the peaks one by one read hundreds of cents into a violin's vibrato.)"""
    seg = mono[at:at + int(0.5 * SR)]
    if len(seg) < int(0.2 * SR):
        return 0.0
    n = 1 << int(math.ceil(math.log2(len(seg) * 4)))
    S = 20 * np.log10(np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n)) + 1e-12)
    floor = S.max() - 70
    S = np.maximum(S, floor)
    k = np.arange(1, 25)
    k = k[k * f0 < 0.4 * SR]
    if len(k) < 4:
        return 0.0
    near_f0 = f0 * 2 ** (np.arange(-20, 21, 4) / 1200)  # the pitch is a few cents out
    f = near_f0[:, None, None] * k * np.sqrt(1 + STRETCH_B[:, None] * k * k)
    L = np.full(f.shape, floor)
    for q in (0.996, 0.998, 1.0, 1.002, 1.004):
        L = np.maximum(L, S[np.minimum((f * q * n / SR + 0.5).astype(int), len(S) - 1)])
    L[f > 0.45 * SR] = floor
    fit = L.mean(axis=2)
    i, j = np.unravel_index(int(np.argmax(fit)), fit.shape)
    if j == 0:
        return 0.0
    on, plain = L[i, j], L[int(np.argmax(fit[:, 0])), 0]
    heard = (on > floor + 3) | (plain > floor + 3)
    gain = on - plain
    up = np.sqrt(1 + STRETCH_B[j] * k * k) - 1
    own = k * up < 0.5  # higher up, the plain series can meet a neighbour
    tell = own & heard & (up > STRETCH_TELL)  # the partials it moves
    ok = tell.sum() >= 3 and gain[tell].mean() > STRETCH_GAIN and gain[own].min() > -12
    return float(STRETCH_B[j]) if ok else 0.0


def follow_stretch(mono: np.ndarray, f0: float, at: int) -> float:
    """B as _stretch, for a struck or plucked string at a known pitch: its upper partials' peaks followed upward, each
    looked for where the B so far puts it. Reads a lightly stiff, dull string that _stretch calls plain, but takes a
    vibrato's wide peaks for stretch: only for strings left to ring (match_key_tracking)."""
    seg = mono[at:at + int(0.5 * SR)]
    if len(seg) < int(0.2 * SR):
        return 0.0
    n = 1 << int(math.ceil(math.log2(len(seg) * 4)))
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    f = np.fft.rfftfreq(n, 1 / SR)
    floor = S.max() * 10 ** (-60 / 20)
    Bs = []
    for k in range(5, 60):
        B0 = max(0.0, float(np.median(Bs))) if len(Bs) >= 2 else 0.0  # (peaks a little flat: no stretch)
        fp = k * f0 * math.sqrt(1 + B0 * k * k)
        lo, hi = (k * f0 * 0.995, k * f0 * 1.12) if len(Bs) < 2 else (fp * 0.985, fp * 1.015)
        if hi > 0.45 * SR:
            break
        m = (f > lo) & (f < hi)
        if not m.any():
            continue
        i = int(np.argmax(np.where(m, S, 0)))
        if S[i] < floor or not (S[i - 1] < S[i] > S[i + 1]):
            continue
        Bs.append(((f[i] / (k * f0)) ** 2 - 1) / k ** 2)
    if len(Bs) < 3:
        return 0.0
    Bs = np.array(Bs)
    B = float(np.median(Bs))
    return B if B > 2e-5 and np.mean(np.abs(Bs - B) < max(0.5 * B, 2e-5)) >= 0.5 else 0.0


def _modulation(mono: np.ndarray, f0: float, pitched: bool) -> tuple[float, float, float]:
    """A steady pulse in the level after the strike: (tremolo Hz, tremolo depth dB peak to peak, beat cents).
    Tremolo (a vibraphone's fans, a tremolo pedal) puts copies of the note symmetrically above and below it; two
    detuned strings or bars put one more component beside it: that becomes beat cents (the detune) instead."""
    hop = 240
    n = len(mono) // hop
    if n < 40:
        return 0.0, 0.0, 0.0
    env = 10 * np.log10(np.mean(mono[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-20)
    pk = int(np.argmax(env))
    a = pk + int(0.08 * SR / hop)
    below = np.nonzero(env[a:] < env[pk] - 40)[0]
    e = env[a:a + (int(below[0]) if len(below) else n - a)]
    dt = hop / SR
    if len(e) * dt < 0.7:
        return 0.0, 0.0, 0.0
    t = np.arange(len(e)) * dt
    e = e - np.polyval(np.polyfit(t, e, 2), t)  # the decay's own curve away
    if len(e) > 30:  # and what's slower than 1 Hz
        e = signal.filtfilt(*signal.butter(2, 1.0, "highpass", fs=1 / dt), e)
    nfft = 1 << 14
    sp = np.abs(np.fft.rfft(e * np.hanning(len(e)), nfft))
    fr = np.fft.rfftfreq(nfft, dt)
    band = (fr >= max(1.5, 2.5 / t[-1])) & (fr <= 12.0)
    if not band.any():
        return 0.0, 0.0, 0.0
    i = int(np.argmax(np.where(band, sp, 0)))
    fm = float(fr[i])
    if sp[i] < 5 * np.median(sp[band]):
        return 0.0, 0.0, 0.0
    amp = 2 * abs(np.dot(e, np.exp(-2j * np.pi * fm * t))) / len(e)  # sine fit
    depth = 2 * amp  # peak to peak
    if depth < 1.0 or amp ** 2 / 2 < 0.4 * np.var(e):  # too shallow, or not a steady pulse (a corner, noise)
        return 0.0, 0.0, 0.0
    if not pitched:
        return fm, float(depth), 0.0
    # which kind: look at the note's neighbourhood
    s = mono[pk * hop:pk * hop + int(min(len(e) * dt, 2.0) * SR)]
    big = 1 << int(np.ceil(np.log2(max(len(s), 2) * 8)))
    P = np.abs(np.fft.rfft(s * np.hanning(len(s)), big))
    F = np.fft.rfftfreq(big, 1 / SR)

    def level(f):
        m = (F > f - 0.3 * fm) & (F < f + 0.3 * fm)
        return float(P[m].max()) if m.any() else 0.0
    m = np.abs(F - f0) < 0.75 * fm  # between two strings the pitch reads as their middle: start from one of them
    f0 = float(F[m][np.argmax(P[m])]) if m.any() else f0
    c, lo, hi = level(f0), level(f0 - fm), level(f0 + fm)
    if lo > 0.03 * c and hi > 0.03 * c and min(lo, hi) > 0.3 * max(lo, hi):
        return fm, float(depth), 0.0
    return 0.0, 0.0, float(1200 * math.log2((f0 + fm) / f0))


@dataclass
class Analysis:
    pitched: bool
    f0: float
    midi: int
    cents: float
    dur_s: float
    held_s: float            # how long to hold the key in a render
    attack_s: float
    decaying: bool
    decay_s: float           # time to fall 40 dB from the peak (decaying sounds)
    sustain: float           # linear, relative to the peak (sustained sounds)
    release_s: float
    harmonic_slope: float    # dB per octave of harmonic number
    odd_even_db: float       # even harmonics below odd ones
    inharmonic: float        # 0..1: energy in strong peaks off the harmonic series
    noise: float             # 0..1: energy outside strong peaks
    centroid_hz: float       # body of the sound
    centroid_drop_oct: float # attack brighter than the body by this much
    vibrato_cents: float
    vibrato_hz: float
    width: float             # side / mid energy
    early_db: float          # a fast first decay stage drops this far before the long one (0 = one stage)
    early_s: float           # and lasts this long (to -40 dB of its own)
    stiffness_B: float
    frames: list = field(default_factory=list)  # wavetable frames: harmonic amplitudes over time
    peaks: list = field(default_factory=list)   # strongest spectral peaks as ratios to f0
    tremolo_hz: float = 0.0  # a steady pulse in level (0 = none)
    tremolo_db: float = 0.0  # its depth, peak to peak
    beat_cents: float = 0.0  # or: two detuned components this far apart beat against each other
    bow_tables: dict | None = None  # body -> the bow's tone curve fitted to this note (search fills it)
    tube_tables: dict | None = None  # exciter -> the tube's, likewise

    def summary(self) -> dict:
        d = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()
             if k not in ("frames", "peaks", "bow_tables", "tube_tables")}
        d["peaks"] = [round(p, 3) for p in self.peaks[:8]]
        return d


def analyze_note(x: np.ndarray) -> Analysis:
    mono = x.mean(axis=0)
    n = len(mono)
    lv = _frames_db(mono)
    pk_i = int(np.argmax(lv))
    pk = lv[pk_i]
    rel = lv - pk
    t = (np.arange(len(lv)) + 0.5) * HOP / SR
    start_i = int(np.argmax(rel > -30))
    # a held note that wavers (vibrato, bowing) is loudest anywhere: its attack ends where it first gets about there
    smooth_lv = np.convolve(np.pad(rel, 10, mode="edge"), np.ones(21) / 21, "valid")
    plateau = start_i + int(np.argmax(smooth_lv[start_i:] > smooth_lv.max() - 4))
    if (pk_i - start_i) * HOP > 0.3 * SR and pk_i - plateau > plateau - start_i:
        pk_i = plateau
    attack = max(0.0005, t[pk_i] - t[start_i])
    above = np.nonzero(rel > -50)[0]
    end_i = int(above[-1]) if len(above) else len(lv) - 1
    dur = n / SR
    # sustained or decaying: the level through the middle of the sound against its peak
    body = rel[pk_i:end_i + 1]
    drop40 = np.nonzero(body < -40)[0]
    slope = np.polyfit(t[pk_i:end_i + 1], body, 1)[0] if len(body) > 4 else 0.0
    # the middle half of the part above -30 dB (a release tail after a held note doesn't count as decay)
    loud = np.nonzero(body > -30)[0]
    span = body[:loud[-1] + 1] if len(loud) else body
    mid = span[len(span) // 4: max(len(span) // 4 + 2, 3 * len(span) // 4)]
    if len(mid) > 42:
        mid = signal.medfilt(np.pad(mid, 10, mode="edge"), 21)[10:-10]  # (the trend, not a vibrato's swing)
    mid_t = np.arange(len(mid)) * HOP / SR
    mid_slope = np.polyfit(mid_t, mid, 1)[0] if len(mid) > 3 else slope
    fall = -mid_slope * len(mid) * HOP / SR  # dB over that part; a held note may waver, but stays near its peak
    low = float(np.median(mid))
    decaying = bool(mid_slope < -8 or low < -20 or fall > 4 or (low < -8 and fall > 1.5))
    early_db, early_s = 0.0, 0.1
    if decaying:
        decay_s = (drop40[0] * HOP / SR) if len(drop40) else min(30.0, max(0.05, 40.0 / max(-slope, 1.0)))
        # two stages (a piano: a fast drop, then a long ring): the later decay as a line in dB, back to the peak
        tail_part = np.arange(len(body) // 2, len(body))
        tail_part = tail_part[body[tail_part] > -50]
        if len(tail_part) > 8 and len(body) * HOP / SR > 0.5:
            sl, ic = np.polyfit(tail_part * HOP / SR, body[tail_part], 1)
            if sl < -0.5 and ic < -4:
                early_db = float(max(ic, -40.0))
                decay_s = float(min(40.0 / -sl, 30.0))
                above_line = np.nonzero(body - (ic + sl * np.arange(len(body)) * HOP / SR) < 3)[0]
                early_s = float(max(0.02, (above_line[0] if len(above_line) else 10) * HOP / SR * 2))
        sustain = 0.0
        held = dur
        release = 0.3
    else:
        sus_db = float(np.median(mid))
        sustain = float(10 ** (sus_db / 20))
        after_pk = np.nonzero(body < sus_db + 1.5)[0]
        decay_s = max(0.01, (after_pk[0] * HOP / SR) if len(after_pk) else 0.1)
        last = np.nonzero(body >= sus_db - 2)[0]
        off_i = pk_i + (int(last[-1]) if len(last) else len(body) - 1)
        tail = np.nonzero(rel[off_i:] < sus_db - 40)[0]
        release = max(0.01, (tail[0] * HOP / SR) if len(tail) else (end_i - off_i) * HOP / SR)
        held = max(0.05, (off_i + 1 - start_i) * HOP / SR)
    # steady window for pitch and spectrum
    a = min(int((t[pk_i] + 0.03) * SR), max(0, n - int(0.1 * SR)))
    steady = mono[a:a + int(min(0.6, max(0.1, dur - a / SR)) * SR)]
    f0 = _f0(steady)
    pitched = f0 is not None and _periodicity(steady[:int(0.12 * SR)]) > 0.35
    if not pitched:
        f0 = 261.63
    midi_f = 69 + 12 * math.log2(f0 / 440)
    midi = int(round(midi_f))
    cents = (midi_f - midi) * 100
    # vibrato: pitch track by autocorrelation in 40 ms windows
    vib_c, vib_hz = 0.0, 0.0
    long = mono[a:a + int(max(0.1, min(2.0, held - (a / SR - t[start_i]))) * SR)]  # several swings of it
    if pitched and len(long) > int(0.4 * SR):
        w = int(0.04 * SR)
        hop = int(0.01 * SR)
        lag0 = SR / f0
        track = []
        for s in range(0, len(long) - w - int(lag0 * 1.2) - 2, hop):
            q = long[s:s + w + int(lag0 * 1.2) + 2]
            lags = np.arange(int(lag0 * 0.94), int(lag0 * 1.06) + 2)
            c = np.array([np.dot(q[:w], q[L:L + w]) for L in lags])
            j = int(np.argmax(c))
            if 0 < j < len(c) - 1:
                d = 0.5 * (c[j - 1] - c[j + 1]) / (c[j - 1] - 2 * c[j] + c[j + 1] + 1e-30)
            else:
                d = 0.0
            track.append(1200 * math.log2(lag0 / (lags[j] + d)))
        tr = np.array(track) - np.median(track)
        if len(tr) > 16:
            tr = signal.detrend(tr)
            spec = np.abs(np.fft.rfft(tr * np.hanning(len(tr)), 1024))
            ff = np.fft.rfftfreq(1024, hop / SR)
            band = (ff > 3) & (ff < 9)
            if band.any():
                vib_hz = float(ff[band][np.argmax(spec[band])])
                vib_c = float(np.std(tr) * math.sqrt(2))
                if vib_c < 8:
                    vib_c, vib_hz = 0.0, 0.0
    # long-term spectrum of the steady part: harmonicity, peaks, noise
    nfft = 1 << 16
    seg = steady * np.hanning(len(steady))
    P = np.abs(np.fft.rfft(seg, nfft)) ** 2
    fr = np.fft.rfftfreq(nfft, 1 / SR)
    m = fr > 0.5 * f0
    # the local floor over half the spacing of the partials: a vibrato smears each one across tens of Hz
    smooth = ndimage.median_filter(np.log(P + 1e-30), max(63, int(0.6 * f0 * nfft / SR) | 1))
    strong = (np.log(P + 1e-30) > smooth + math.log(10 ** 2)) & m  # 20 dB over the local floor
    pk_idx, _ = signal.find_peaks(np.where(strong, P, 0))
    tot = P[m].sum() + 1e-30
    inside = np.zeros(len(P), bool)
    for i in pk_idx:
        r = max(3, int(0.6 * vib_c / 1200 * i)) if vib_c else 3
        inside[max(i - r, 0):i + r + 1] = True
    in_peaks = P[inside].sum()
    ratio = fr[pk_idx] / f0
    # off the series: further from k f0 than a stiff string's stretch allows
    tol = np.maximum(np.maximum(0.03, 0.012 * np.round(ratio)), 3 * SR / nfft / f0) if len(pk_idx) else 0.0
    tol = tol + 2 * ratio * vib_c / 1200  # (a vibrato's swing: cents/1200 x ln 2 x ~3 for its edges)
    near = np.abs(ratio - np.round(ratio)) < tol if len(pk_idx) else np.array([], bool)
    off_harm = sum(P[max(i - 3, 0):i + 4].sum() for i, ok in zip(pk_idx, near) if not ok)
    inharm = float(off_harm / max(in_peaks, 1e-30)) if len(pk_idx) else 0.0
    if len(pk_idx):
        # also by count: a strong fundamental shouldn't hide that the next partials are off the series
        top = np.argsort(P[pk_idx])[::-1][:6]
        top = [i for i in top if P[pk_idx[i]] > P[pk_idx].max() * 1e-4]
        inharm = max(inharm, float(np.mean([not near[i] for i in top])))
    noise = float(max(0.0, 1 - in_peaks / tot))
    order = np.argsort(P[pk_idx])[::-1] if len(pk_idx) else []
    peaks = [float(ratio[i]) for i in order[:16]]
    # harmonic shape
    K = 64
    Bst = _stretch(mono, f0, a) if pitched else 0.0
    H = _harmonics(mono, f0, a, K, Bst) if pitched else np.zeros(K)
    hk = H[:16]
    ok = hk > hk.max() * 1e-3 if hk.max() > 0 else np.zeros(16, bool)
    ks = np.arange(1, 17)
    hslope = float(np.polyfit(np.log2(ks[ok]), 20 * np.log10(hk[ok]), 1)[0]) if ok.sum() >= 3 else -6.0
    odd = (H[0:16:2] ** 2).sum()
    even = (H[1:16:2] ** 2).sum()
    odd_even = float(10 * math.log10((odd + 1e-30) / (even + 1e-30)))
    # brightness over time (spectral centroid)
    def centroid(s):
        if len(s) < 256:
            return float(f0)
        sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
        f = np.fft.rfftfreq(len(s), 1 / SR)
        return float((sp * f).sum() / (sp.sum() + 1e-30))
    c_att = centroid(mono[start_i * HOP:start_i * HOP + int(0.05 * SR)])
    c_body = centroid(steady)
    drop = math.log2(max(c_att, 1.0) / max(c_body, 1.0))
    # wavetable frames: harmonics at moments from the attack to the end, each normalised
    frames = []
    if pitched:
        moments = [0.0, 0.03, 0.08, 0.15, 0.3, 0.6, 1.2, 2.4]
        s0 = start_i * HOP
        for mt in moments:
            at = s0 + int(mt * SR)
            if at > n - int(0.03 * SR) and frames:
                break
            h = _harmonics(mono, f0, min(at, max(0, n - int(0.03 * SR))), K, Bst)
            if h.max() > 0:
                frames.append((h / h.max()).round(4).tolist())
    side = ((x[0] - x[1]) ** 2).mean()
    midE = ((x[0] + x[1]) ** 2).mean() + 1e-30
    B = 0.0
    if pitched and inharm > 0.02 and len(peaks) >= 3:
        # stiffness: the upper partials' stretch over k f0 (f_k = k f0 sqrt(1 + B k^2))
        hs = [p for p in peaks if 1.5 < p < 20]
        if hs:
            k = np.round(hs)
            k = np.where(k < 1, 1, k)
            Bs = [((p / kk) ** 2 - 1) / kk ** 2 for p, kk in zip(hs, k) if p > kk]
            B = float(np.median(Bs)) if Bs else 0.0
    B = B or Bst
    trem_hz, trem_db, beat_c = _modulation(mono, f0, pitched)
    return Analysis(pitched=pitched, f0=float(f0), midi=midi, cents=float(cents), dur_s=dur, held_s=float(held),
                    attack_s=float(attack), decaying=decaying, decay_s=float(decay_s), sustain=float(sustain),
                    release_s=float(release), harmonic_slope=hslope, odd_even_db=odd_even, inharmonic=inharm,
                    noise=noise, centroid_hz=c_body, centroid_drop_oct=float(drop), vibrato_cents=vib_c,
                    vibrato_hz=vib_hz, width=float(side / midE), early_db=early_db, early_s=early_s,
                    stiffness_B=B, frames=frames, peaks=peaks, tremolo_hz=trem_hz, tremolo_db=trem_db,
                    beat_cents=beat_c)


# ---------------------------------------------------------------- the distance

def _mel_fb(nfft: int, n_mels: int) -> np.ndarray:
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = mel2hz(np.linspace(hz2mel(30.0), hz2mel(16000.0), n_mels + 2))
    f = np.fft.rfftfreq(nfft, 1 / SR)
    fb = np.zeros((n_mels, len(f)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)))
    return fb


RES = ((2048, 512, 64), (512, 128, 40))
_FB = {}


def _mel_db(mono: np.ndarray, nfft: int, hop: int, n_mels: int) -> np.ndarray:
    if (nfft, n_mels) not in _FB:
        _FB[(nfft, n_mels)] = _mel_fb(nfft, n_mels)
    _, _, Z = signal.stft(mono, SR, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=True)
    return _db(_FB[(nfft, n_mels)] @ (np.abs(Z) ** 2))


def _align(x: np.ndarray, L: int) -> np.ndarray:
    """Mono, from just before its onset, L samples, at unit RMS."""
    mono = x.mean(axis=0) if x.ndim == 2 else x
    a = np.abs(mono)
    on = int(np.argmax(a > 0.05 * a.max())) if a.max() > 0 else 0
    s = max(0, on - int(PREROLL_S * SR))
    y = mono[s:s + L]
    if len(y) < L:
        y = np.pad(y, (0, L - len(y)))
    r = math.sqrt(np.mean(y ** 2))
    return y / r if r > 0 else y


TRACK_K = 12
"""Partials followed for the stretch and decay terms."""
TRACK_S = (0.03, 2.5, 0.05)
"""When they're read (start, end, step in s); the decay is fitted from 0.1 s on, partials within 70 dB of the top."""
STRETCH_DEADBAND = 5.0
"""Cents of the 12th partial's stretch that don't count (the estimate's noise between renders of one string)."""
STRETCH_CENTS = 20.0
"""Cents of stretch mismatch per unit of distance. The mel bands are too wide up top to see a piano's stretched
partials (the 12th sits ~40 cents sharp); the ear hears them missing as buzzy, saw-like (by-ear session 2026-12-08:
the hand-fitted Grand, stretch matched, beat every unstretched candidate that scored better)."""
DECAY_DB_S = 10.0
"""dB/s of per-partial decay mismatch per unit (the mean over partials, each clipped at 30): in one A/B round a dull
hammer whose upper partials died 2x too fast was ranked last by ear but scored best without this."""


@dataclass
class Target:
    L: int
    mels: list
    env: np.ndarray
    lt: np.ndarray
    f0: float | None = None
    stretch_c: float = 0.0
    slopes: np.ndarray | None = None
    bloom: tuple | None = None


def _track_times(L: int) -> np.ndarray:
    t0, t1, dt = TRACK_S
    return np.arange(t0, min(t1, L / SR - 0.1), dt)


def _harmonic_track(y: np.ndarray, f0: float, on: int, ts: np.ndarray, B: float) -> np.ndarray:
    """_harmonics for partials 1..TRACK_K at each time in ts, at once: (len(ts), TRACK_K)."""
    win = int(max(6 * SR / f0, 0.03 * SR))
    starts = on + (ts * SR).astype(int)
    y = np.pad(y, (0, max(0, int(starts[-1]) + win - len(y))))
    w = np.hanning(win)
    segs = np.lib.stride_tricks.sliding_window_view(y, win)[starts] * w
    k = np.arange(1, TRACK_K + 1)
    fk = k * f0 * np.sqrt(1 + B * k * k)
    step = 0.25 * SR / win
    f = (fk[:, None] + step * np.arange(-2, 3)[None, :]).ravel()
    t = np.arange(win) / SR
    E = np.exp(-2j * np.pi * f[:, None] * t[None, :])
    A = np.abs(segs @ E.T).reshape(len(ts), TRACK_K, 5).max(axis=2) * 2 / w.sum()
    A[:, fk > 0.45 * SR] = 0.0
    return A


def _partials_stretch(y: np.ndarray, f0: float) -> float:
    return 1200 * math.log2(math.sqrt(1 + _stretch(y, f0, int(PREROLL_S * SR)) * TRACK_K ** 2))


def _partials(y: np.ndarray, f0: float) -> tuple[float, np.ndarray | None]:
    """The 12th partial's stretch in cents, and each tracked partial's decay in dB/s (None when the note is too
    short); NaN for a partial that's too quiet to read."""
    on = int(PREROLL_S * SR)
    B = _stretch(y, f0, on)
    cents = 1200 * math.log2(math.sqrt(1 + B * TRACK_K ** 2))  # as _partials_stretch
    ts = _track_times(len(y))
    if len(ts) < 10:
        return cents, None
    D = 20 * np.log10(_harmonic_track(y, f0, on, ts, B) + 1e-9)
    top = D.max()
    slopes = np.full(TRACK_K, np.nan)
    for k in range(TRACK_K):
        ok = (D[:, k] > top - 70) & (ts > 0.1)
        if ok.sum() > 5:
            slopes[k] = np.polyfit(ts[ok], D[ok, k], 1)[0]
    return cents, slopes


BLOOM_S, BLOOM_HOP, BLOOM_HELD = 0.35, 0.015, (0.4, 1.6)
"""A held note's start, read every BLOOM_HOP s up to BLOOM_S against each harmonic's level over BLOOM_HELD."""
BLOOM_K, BLOOM_HZ = 30, 10000.0
"""Harmonics followed at most, and up to where."""
BLOOM_DB = 6.0
"""dB of mean difference in how the harmonics enter, per unit of distance. Replayed on the blind rounds
(tools/eartest.py) the term took the trumpet's agreement with the user from 81% to 87%, the
violin's from 61% to 63%; a heavier weight did no better."""


def _bloom(y: np.ndarray, f0: float) -> tuple | None:
    """How each harmonic of a held note enters: (dB over its held level by harmonic and time, held levels dB). y
    starts PREROLL_S before its onset. None when it's too short."""
    if len(y) < (BLOOM_HELD[0] + 0.3) * SR:
        return None
    K = min(BLOOM_K, int(min(BLOOM_HZ, 0.45 * SR) / f0))
    win = int(max(0.04 * SR, 6 * SR / f0))
    ts = np.concatenate([np.arange(0, BLOOM_S, BLOOM_HOP), np.arange(BLOOM_HELD[0], min(BLOOM_HELD[1], len(y) / SR - 0.1), 0.05)])
    n = int(np.sum(ts < BLOOM_S))
    starts = ((ts + PREROLL_S) * SR).astype(int)  # centred: half a window of silence goes in front
    segs = np.lib.stride_tricks.sliding_window_view(np.pad(y, (win // 2, win)), win)[starts] * np.hanning(win)
    nfft = 1 << math.ceil(math.log2(win))
    cum = np.cumsum(np.abs(np.fft.rfft(segs, nfft)) ** 2, axis=1)
    k = np.arange(1, K + 1)
    lo, hi = (np.round((k + d) * f0 * nfft / SR).astype(int) for d in (-0.4, 0.4))
    P = cum[:, np.minimum(hi, cum.shape[1] - 1)] - cum[:, lo - 1]  # (a band: vibrato smears a peak)
    held = P[n:].mean(axis=0)
    return _db(P[:n].T / np.maximum(held, 1e-20)[:, None]), _db(held)


def _bloom_distance(A: tuple, B: tuple) -> float:
    (ra, la), (rb, _) = A, B
    w = 10 ** ((la - la.max()) / 40) * (la > la.max() - 50)
    return float(np.average(np.abs(np.clip(ra, -30, 12) - np.clip(rb, -30, 12)).mean(axis=1), weights=w)) / BLOOM_DB


LATE_MS, LATE_PER = 25.0, 50.0
"""A sound starting later than LATE_MS after the key-down (plus a tenth of the recording's own attack) costs one unit
per LATE_PER ms. Notes are compared from their onsets, which hides it: a trumpet speaking after 100 ms matched well
and was ranked last on a melody ("no sustain, fully staccato")."""


def speaks_ms(y: np.ndarray) -> float:
    """ms from the start of a render (its key-down) to where the sound begins: 5 % of its peak, as _align has it."""
    a = np.abs(y.mean(axis=0) if y.ndim == 2 else y)
    return float(np.argmax(a > 0.05 * a.max())) / SR * 1000 if a.size and a.max() > 0 else 0.0


def late(y: np.ndarray, attack_s: float) -> float:
    return max(0.0, speaks_ms(y) - LATE_MS - 100 * attack_s) / LATE_PER


def prepare_target(x: np.ndarray, decaying: bool = False) -> Target:
    """decaying (a struck or plucked note, analyze_note's call): count each partial's decay rate too (in a held
    note the fit would read the release)."""
    L = x.shape[1]
    y = _align(x, L)
    mels = [_mel_db(y, *r) for r in RES]
    env = _frames_db(y)
    lt = _db(np.mean(10 ** (mels[0] / 10), axis=1))
    f0 = _f0(y[:min(L, SR)])
    stretch_c, slopes = _partials(y, f0) if f0 else (0.0, None)
    if not decaying:
        slopes = None
    return Target(L, mels, env, lt, f0, stretch_c, slopes, _bloom(y, f0) if f0 and not decaying else None)


def distance(t: Target, audio: np.ndarray, parts: bool = False):
    """How far a render is from the target (0 = identical; 1 ~ 6 dB off throughout); level doesn't count."""
    y = _align(audio, t.L)
    if not np.any(y):
        return (99.0, {}) if parts else 99.0
    spec = 0.0
    mels = []
    for (nfft, hop, nm), tm in zip(RES, t.mels):
        m = _mel_db(y, nfft, hop, nm)
        mels.append(m)
        top = tm.max()
        a, b = np.maximum(tm, top - 80), np.maximum(m, top - 80)
        w = np.maximum(tm.max(axis=0) - (top - 80), 0)[None, :] + 1.0  # louder frames count more
        spec += float((np.abs(a - b) * w).sum() / (w.sum() * a.shape[0])) / 6.0
    spec /= len(RES)
    env = _frames_db(y)
    ok = (t.env > t.env.max() - 60) | (env > env.max() - 60)
    e = float(np.mean(np.abs(np.maximum(t.env, -60) - np.maximum(env, -60))[ok])) / 6.0 if ok.any() else 0.0
    lt = _db(np.mean(10 ** (mels[0] / 10), axis=1))
    top = t.lt.max()
    lterm = float(np.mean(np.abs(np.maximum(t.lt, top - 60) - np.maximum(lt, top - 60)))) / 6.0
    total = spec + 0.5 * e + 0.5 * lterm
    out = {"spectrum": round(spec, 3), "envelope": round(e, 3), "timbre": round(lterm, 3)}
    if t.f0:
        cents, slopes = _partials(y, t.f0) if t.slopes is not None else (_partials_stretch(y, t.f0), None)
        st = max(0.0, abs(cents - t.stretch_c) - STRETCH_DEADBAND) / STRETCH_CENTS
        st = st if st < 1 else 1 + math.log(st)  # a misread (a vibrato's wide peaks) mustn't outweigh all the rest
        total += st
        out["stretch"] = round(st, 3)
        if t.slopes is not None and slopes is not None:
            ok = ~np.isnan(t.slopes)
            diff = np.where(np.isnan(slopes[ok]), 30.0, np.minimum(np.abs(slopes[ok] - t.slopes[ok]), 30.0))
            dc = float(np.mean(diff)) / DECAY_DB_S if ok.any() else 0.0
            total += 0.5 * dc
            out["decay"] = round(dc, 3)
        if t.bloom is not None:
            bl = _bloom_distance(t.bloom, _bloom(y, t.f0))
            total += bl
            out["bloom"] = round(bl, 3)
    return (total, out) if parts else total


# ---------------------------------------------------------------- layouts

@dataclass
class P:
    name: str
    lo: float
    hi: float
    init: float
    log: bool = False

    def to_u(self, v: float) -> float:
        v = min(max(v, self.lo), self.hi)
        if self.log:
            return math.log(v / self.lo) / math.log(self.hi / self.lo)
        return (v - self.lo) / (self.hi - self.lo)

    def from_u(self, u: float) -> float:
        u = min(max(u, 0.0), 1.0)
        if self.log:
            return self.lo * (self.hi / self.lo) ** u
        return self.lo + u * (self.hi - self.lo)


NOISY = 0.06
"""Noise share from which a held note's noise layer may last as long as the note. Under it (every stored violin note,
a tone with noise 10 dB down) it stays faint and at the attack: the distance likes steady noise between a violin's partials
(1.3 against 2.2 without), but blind the same patch ranked a tier higher with it off."""
SOFT_DECAY_S = 0.4
"""The quickest decay searched after a held note's soft attack (halved, then doubled, by the Length macro)."""


def _amp_params(a: Analysis) -> list[P]:
    # a held note that swells in doesn't snap down again: fitted to a vibrato's first dip, a 10 ms decay did (heard
    # as "a weird dip in the attack" on the best-ranked violin)
    soft = not a.decaying and a.attack_s > 0.02
    clean = not a.decaying and a.pitched and a.noise <= NOISY
    ps = [P("attack", 0.0005, 2.0, a.attack_s, True),
          P("decay", SOFT_DECAY_S if soft else 0.01, 30.0, max(a.decay_s, SOFT_DECAY_S) if soft else a.decay_s, True),
          P("sustain", 0.0, 1.0, a.sustain),
          P("release", 0.01, 6.0, a.release_s, True),
          P("noise_db", -60.0, -30.0 if clean else -6.0, -50.0 + 40 * min(a.noise, 1.0)),
          P("noise_decay", 0.005, 0.25 if clean else 4.0, 0.05, True)]
    if a.decaying:  # a second, faster stage on the oscillator's own envelope
        ps += [P("early_db", -40.0, 0.0, a.early_db), P("early_decay", 0.01, 4.0, a.early_s, True)]
    return ps


def _early(v: dict, osc: dict) -> dict:
    """The main oscillator with the fast first decay stage (its own envelope, on top of the amp envelope)."""
    if v.get("early_db", 0.0) < -0.5:
        osc["amp_env"] = {"attack_s": 0.0005, "decay_s": v["early_decay"],
                          "sustain": round(10 ** (v["early_db"] / 20), 5), "release_s": v["release"]}
    return osc


def _amp(v: dict) -> dict:
    return {"attack_s": v["attack"], "decay_s": v["decay"], "sustain": v["sustain"], "release_s": v["release"]}


def _noise_osc(v: dict) -> dict:
    return {"type": "noise", "color": "white", "level_db": v["noise_db"],
            "amp_env": {"attack_s": 0.001, "decay_s": v["noise_decay"], "sustain": 0.0, "release_s": 0.05}}


def _tune(a: Analysis) -> dict:
    return {"cents": round(max(-100.0, min(100.0, a.cents)), 2)} if a.pitched else {}


def _tremolo(a: Analysis, patch: dict) -> dict:
    """The measured tremolo as a sine LFO on the level (not searched: the distance can't line up its phase)."""
    if a.tremolo_hz > 0:
        patch.setdefault("lfos", []).append({"shape": "sine", "rate_hz": round(a.tremolo_hz, 2), "retrigger": True})
        patch.setdefault("modulation", []).append({"source": f"lfo{len(patch['lfos'])}", "target": "amp.level",
                                                   "amount": round(min(a.tremolo_db / 2, 12.0), 2)})
    return patch


def _detune0(a: Analysis) -> float:
    """Starting unison detune: the measured beat, else a little for wide sustained sounds."""
    if a.beat_cents > 0:
        return min(30.0, a.beat_cents)
    return 6.0 if a.width > 0.05 and not a.decaying else 0.0


def _vibrato(a: Analysis, patch: dict) -> None:
    if a.vibrato_cents > 0:
        patch.setdefault("lfos", []).append({"shape": "sine", "rate_hz": round(a.vibrato_hz, 2), "retrigger": True,
                                             "fade_in_s": 0.2})
        patch.setdefault("modulation", []).append({"source": f"lfo{len(patch['lfos'])}", "target": "pitch",
                                                   "amount": round(a.vibrato_cents / 100, 3)})


def _subtractive(a: Analysis, wave: str):
    params = _amp_params(a) + [
        P("cutoff", 40.0, 18000.0, min(18000.0, max(60.0, a.centroid_hz * 1.6)), True),
        P("resonance", 0.0, 0.9, 0.15),
        P("fenv", 0.0, 6.0, min(6.0, max(0.0, a.centroid_drop_oct * 1.5))),
        P("fdecay", 0.01, 6.0, max(0.02, min(6.0, a.decay_s * 0.5)), True),
        P("fsustain", 0.0, 1.0, 0.3),
        P("detune", 0.0, 30.0, _detune0(a))]

    def build(v):
        osc = {"type": "va", "wave": wave, "level_db": -6.0, **_tune(a)}
        if v["detune"] > 1.0:
            osc["unison"] = {"voices": 2, "detune_cents": round(v["detune"], 2), "spread": min(1.0, 2 * a.width)}
        p = {"oscillators": [_early(v, osc), _noise_osc(v)],
             "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": v["cutoff"], "resonance": v["resonance"]}],
             "envelopes": {"amp": _amp(v), "env1": {"attack_s": max(0.0005, v["attack"]), "decay_s": v["fdecay"],
                                                     "sustain": v["fsustain"], "release_s": v["release"]}},
             "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": v["fenv"]}]}
        _vibrato(a, p)
        return _tremolo(a, p)
    return params, build


def _wavetable(a: Analysis, _variant: str):
    params = _amp_params(a) + [
        P("sweep", 0.01, 6.0, max(0.05, min(6.0, a.decay_s * 0.6)), True),
        P("cutoff", 200.0, 20000.0, 20000.0, True),
        P("detune", 0.0, 30.0, _detune0(a))]
    frames = a.frames or [[1.0]]

    def build(v):
        osc = {"type": "wavetable", "table": "fit", "position": 1.0, "level_db": -6.0, **_tune(a)}
        if v["detune"] > 1.0:
            osc["unison"] = {"voices": 2, "detune_cents": round(v["detune"], 2), "spread": min(1.0, 2 * a.width)}
        p = {"wavetables": [{"name": "fit", "harmonics": frames}],
             "oscillators": [_early(v, osc), _noise_osc(v)],
             "filters": [{"type": "lowpass", "slope_db": 12, "cutoff_hz": v["cutoff"], "resonance": 0.0}],
             "envelopes": {"amp": _amp(v), "env1": {"attack_s": 0.0005, "decay_s": v["sweep"], "sustain": 0.0,
                                                     "release_s": v["release"]}},
             "modulation": [{"source": "env1", "target": "osc1.position", "amount": -1.0}]}
        _vibrato(a, p)
        return _tremolo(a, p)
    return params, build


def _fm(a: Analysis, ratio: str):
    params = _amp_params(a) + [
        P("index", 0.0, 12.0, 1.0),
        P("ienv", 0.0, 12.0, 3.0 if a.centroid_drop_oct > 0.3 else 0.5),
        P("idecay", 0.005, 6.0, max(0.02, min(6.0, a.decay_s * 0.4)), True),
        P("feedback", 0.0, 0.7, 0.05)]

    def build(v):
        p = {"oscillators": [_early(v, {"type": "fm", "carrier_ratio": 1.0, "mod_ratio": float(ratio),
                                        "index": v["index"], "feedback": v["feedback"], "level_db": -6.0,
                                        **_tune(a)}), _noise_osc(v)],
             "envelopes": {"amp": _amp(v), "env1": {"attack_s": 0.0005, "decay_s": v["idecay"], "sustain": 0.0,
                                                     "release_s": v["release"]}},
             "modulation": [{"source": "env1", "target": "osc1.index", "amount": v["ienv"]}]}
        _vibrato(a, p)
        return _tremolo(a, p)
    return params, build


PIANO_START = {"ring": 19.8, "brightness": 0.8, "position": 0.145, "hardness": 0.6, "body_mix": 0.97,
               "detune": 2.35, "drop": 0.6, "drop_s": 0.8}
"""Where a hammered string's search starts: the hand-fitted Grand Piano (by ear the closest to the recorded grand,
2026-12-08, while the search from generic settings found only 1-string, bodiless, short-ringing strings). Its
drop (amp sustain 0.6 after 0.8 s) was the early fall that worked by ear."""


BOW_BODIES = ("violin", "cello", "none")


def _bowed(a: Analysis, body: str):
    """A held note as a real bow on a string. Searched in mono without a tone curve; _bow_finish adds both."""
    table = (a.bow_tables or {}).get(body)
    params = [P("attack", 0.005, 1.0, min(1.0, max(0.02, a.attack_s)), True),
              P("sustain", 0.2, 1.0, max(0.5, a.sustain)),
              P("release", 0.01, 6.0, max(0.05, a.release_s), True),
              P("brightness", 0.0, 1.0, 0.8),
              P("position", 0.03, 0.25, 0.07, True),
              P("hardness", 0.3, 1.0, 0.7),
              P("bow_noise", 0.0, 0.3, 0.1)]
    if body != "none":
        params.append(P("body_mix", 0.0, 1.0, 0.65))

    def build(v):
        osc = {"type": "physical", "model": "string", "exciter": "friction", "decay_s": 10.0,
               "brightness": v["brightness"], "position": v["position"], "hardness": v["hardness"],
               "bow_noise": round(v["bow_noise"], 4), "body": body, "level_db": -6.0, **_tune(a)}
        if body != "none":
            osc["body_mix"] = round(v["body_mix"], 4)
        if table:
            osc["excitation"] = table
        p = {"oscillators": [osc], "envelopes": {"amp": {"attack_s": v["attack"], "decay_s": 1.0,
                                                          "sustain": v["sustain"], "release_s": v["release"]}}}
        _vibrato(a, p)
        return _tremolo(a, p)
    return params, build


TUBES = {"lips": (0.0, 0.3), "reed": (0.4, 0.3), "jet": (0.4, 0.6)}
"""Where each blown model is matched from (position, hardness): few holes in its spectrum and little spiking at the
onset (measured over five keys), since a hole filled by the tone curve spikes too. These two aren't searched: the
curve is exact, and moving them moves the holes."""


def _blown(a: Analysis, exciter: str):
    """A held note as a blown tube, its harmonics and how they enter taken from the recording (excitation.fit_blown),
    tongued so that it speaks at once. Fitted again by _blown_finish."""
    table = (a.tube_tables or {}).get(exciter)
    pos, hard = TUBES[exciter]
    params = [P("attack", 0.001, 1.0, min(1.0, max(0.005, a.attack_s * 0.5)), True),
              P("sustain", 0.2, 1.0, max(0.8, a.sustain)),
              P("release", 0.01, 6.0, max(0.05, a.release_s), True),
              P("brightness", 0.4, 0.9, 0.75),
              P("breath_noise", 0.0, 0.6, 0.1)]

    def build(v):
        osc = {"type": "physical", "model": "tube", "exciter": exciter, "brightness": v["brightness"],
               "position": pos, "hardness": hard, "breath_noise": round(v["breath_noise"], 4), "tongue": 1.0,
               "level_db": -6.0, **_tune(a)}
        if table:
            osc["excitation"] = table
        p = {"oscillators": [osc], "envelopes": {"amp": {"attack_s": v["attack"], "decay_s": 1.0,
                                                          "sustain": v["sustain"], "release_s": v["release"]}}}
        _vibrato(a, p)
        return _tremolo(a, p)
    return params, build


def _tube_tables(x: np.ndarray, a: Analysis) -> dict:
    """{exciter: excitation table} for the starting tubes; empty for a note held too short to read."""
    from . import excitation
    out = {}
    for ex in TUBES:
        params, build = _blown(a, ex)
        try:
            fit = excitation.fit_blown(build({p.name: p.init for p in params}), {0.8: {a.midi: x}})
            out[ex] = fit["patch"]["oscillators"][0]["excitation"]
        except ValueError:
            pass
    return out


def _blown_finish(patch: dict, x: np.ndarray, t: Target, a: Analysis) -> dict:
    """The found tube with its curve fitted again around the final settings, when that's closer."""
    from . import excitation
    q = excitation.fit_blown(patch, {0.8: {a.midi: x}})["patch"]
    return q if distance(t, _render(q, a)) < distance(t, _render(patch, a)) else patch


def _bow_fit(patch: dict, x: np.ndarray, a: Analysis) -> dict:
    """The patch with its bows' harmonics brought to the recording's: each one's exact held level (fit_blown; blind on
    a violin a tier over the smooth curve, PLUGIN_PLAN 49), or for a note under ~1 s the smooth curve (excitation.fit)."""
    from . import excitation
    try:
        return excitation.fit_blown(patch, {0.8: {a.midi: x}})["patch"]
    except ValueError:
        return excitation.fit(patch, {a.midi: x}, vel=0.8)["patch"]


def _bow_tables(x: np.ndarray, a: Analysis) -> dict:
    """{body: excitation table}: the starting bow's harmonics brought to the recording's, what moved the Matched
    Violin up a tier by ear (PLUGIN_PLAN 44, 49). Fitted before the search, so the bow's settings are searched
    around it."""
    out = {}
    for body in BOW_BODIES:
        params, build = _bowed(a, body)
        try:
            out[body] = _bow_fit(build({p.name: p.init for p in params}), x, a)["oscillators"][0]["excitation"]
        except ValueError:  # too short, or too few harmonics to read
            pass
    return out


def _bow_finish(patch: dict, x: np.ndarray, t: Target, a: Analysis) -> dict:
    """The found bow with its curve fitted again around the final settings; a stereo recording gets a string per
    side, each with its own channel's curve. In mono the new curve stays only when it's closer."""
    p = patch
    wide = a.width > 0.05
    if wide:
        o = patch["oscillators"][0]
        p = {**patch, "oscillators": [{**o, "pan": -1.0}, {**o, "pan": 1.0}]}
    try:
        q = _bow_fit(p, x, a)
    except ValueError:
        return p
    dq, dp = distance(t, _render(q, a)), distance(t, _render(p, a))
    return q if dq < dp + (0.1 if wide else 0.0) else p  # (the score is mono: it can't hear the sides' own curves)


def _physical(a: Analysis, variant: str):
    model, exciter, material = variant.split(":")
    if exciter == "friction":
        return _bowed(a, material)
    if model == "tube":
        return _blown(a, exciter)
    ring = a.decay_s * 1.5 if a.decaying else 4.0
    piano = exciter == "hammer"
    st = PIANO_START if piano else {}
    params = [P("ring", 0.05, 25.0, st.get("ring", max(0.05, min(25.0, ring))), True),
              P("brightness", 0.0, 1.0, st.get("brightness", 0.6)),
              P("position", 0.02, 0.5, st.get("position", 0.15)),
              P("hardness", 0.0, 1.0, st.get("hardness", 0.6)),
              P("stiffness", 0.0, 1.0, min(1.0, math.sqrt(max(a.stiffness_B, 0.0) / 0.0016))),
              P("release", 0.01, 6.0, max(0.05, a.release_s), True),
              P("noise_db", -60.0, -6.0, -50.0 + 40 * min(a.noise, 1.0)),
              P("noise_decay", 0.005, 4.0, 0.05, True)]
    if piano:  # the piano's structure: 3 detuned strings on a soundboard, an early fall in level
        params += [P("body_mix", 0.0, 1.0, st["body_mix"]), P("detune", 0.0, 6.0, st["detune"]),
                   P("drop", 0.2, 1.0, st["drop"]), P("drop_s", 0.05, 4.0, st["drop_s"], True)]

    def build(v):
        osc = {"type": "physical", "model": model, "exciter": exciter, "decay_s": v["ring"],
               "brightness": v["brightness"], "position": v["position"], "hardness": v["hardness"],
               "body": "none", "level_db": -6.0, **_tune(a)}
        if model == "string":
            osc["stiffness"] = v["stiffness"]
        else:
            osc["material"] = material
        amp = {"attack_s": 0.0005, "decay_s": 1.0, "sustain": 1.0, "release_s": v["release"]}
        if piano:
            osc.update(strings=3, string_detune_cents=round(v["detune"], 3), body="soundboard",
                       body_mix=round(v["body_mix"], 4))
            amp.update(decay_s=v["drop_s"], sustain=round(v["drop"], 4))
        p = {"oscillators": [osc, _noise_osc(v)], "envelopes": {"amp": amp}}
        return _tremolo(a, p)
    return params, build


def _noise(a: Analysis, variant: str):
    ftype, color = variant.split(":")
    params = [P("attack", 0.0005, 2.0, a.attack_s, True),
              P("decay", 0.01, 15.0, a.decay_s, True),
              P("sustain", 0.0, 1.0, a.sustain),
              P("release", 0.01, 6.0, a.release_s, True),
              P("cutoff", 40.0, 18000.0, min(18000.0, max(60.0, a.centroid_hz)), True),
              P("resonance", 0.0, 0.95, 0.3),
              P("fenv", -4.0, 6.0, max(-4.0, min(6.0, a.centroid_drop_oct))),
              P("fdecay", 0.005, 6.0, max(0.01, min(6.0, a.decay_s * 0.5)), True)]

    def build(v):
        return _tremolo(a, {
            "oscillators": [{"type": "noise", "color": color, "level_db": -6.0}],
            "filters": [{"type": ftype, "slope_db": 12, "cutoff_hz": v["cutoff"], "resonance": v["resonance"]}],
            "envelopes": {"amp": _amp(v), "env1": {"attack_s": 0.0005, "decay_s": v["fdecay"], "sustain": 0.0,
                                                    "release_s": v["release"]}},
            "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": v["fenv"]}]})
    return params, build


BUILDERS = {"subtractive": _subtractive, "wavetable": _wavetable, "fm": _fm, "physical": _physical, "noise": _noise}

FM_RATIOS = (1.0, 2.0, 3.5, 1.41, 2.76)
"""Ratios raced for inharmonic sounds, besides those the recording's partials suggest."""


def variants(a: Analysis, allowed=LAYOUTS) -> list[tuple[str, str]]:
    """The layout variants worth racing for this sound."""
    out = []
    if not a.pitched:
        if "noise" in allowed:
            out += [("noise", f"{t}:{c}") for t in ("lowpass", "bandpass", "highpass") for c in ("white", "pink")]
        if "physical" in allowed:
            out += [("physical", f"modal:strike:{m}") for m in ("membrane", "plate", "bar")]
        return out
    inharm = a.inharmonic > 0.15
    mostly_harmonic = a.inharmonic < 0.4  # harmonic layouts still race (the halving drops them if they lose)
    if "subtractive" in allowed and mostly_harmonic:
        waves = ["saw", "square"] if a.odd_even_db > 6 else ["saw"]
        if a.harmonic_slope < -9:
            waves.append("triangle")
        if a.harmonic_slope < -18:
            waves.append("sine")
        out += [("subtractive", w) for w in waves]
    if "wavetable" in allowed and mostly_harmonic:
        out.append(("wavetable", "fit"))
    if "fm" in allowed:
        ratios = list(FM_RATIOS) if inharm else [1.0, 2.0, 3.0, 0.5]
        if inharm:
            # ratios the strongest off-harmonic peaks suggest (carrier +- n x modulator: spacing between peaks)
            for p in a.peaks[:3]:
                if p > 1.05 and abs(p - round(p)) > 0.03:
                    ratios.append(round(p - 1, 3) if p > 2 else round(p, 3))
        out += [("fm", str(r)) for r in dict.fromkeys(r for r in ratios if 0.125 <= r <= 32)]
    if "physical" in allowed and a.inharmonic < 0.4 and not a.decaying:  # held: a bow
        out += [("physical", f"string:friction:{b}") for b in BOW_BODIES]
        out += [("physical", f"tube:{ex}:-") for ex in (a.tube_tables or {})]  # (only with a curve: search fits them)
    if "physical" in allowed and (a.decaying or inharm):
        if not inharm:
            out += [("physical", "string:pluck:-"), ("physical", "string:strike:-"), ("physical", "string:hammer:-")]
        else:
            out += [("physical", f"modal:strike:{m}")
                    for m in ("bell", "glass", "marimba", "vibraphone", "bar", "plate")]
            out.append(("physical", "string:strike:-"))
    if not out and "noise" in allowed:
        out = [("noise", "bandpass:white")]
    return out


# ---------------------------------------------------------------- search

_W: dict = {}
SCAN = {"subtractive": ("cutoff", "fenv"), "wavetable": ("sweep", "cutoff"), "fm": ("index", "ienv"),
        "physical": ("brightness", "ring"), "noise": ("cutoff", "fenv")}
"""Per layout, the two parameters a coarse grid tries before the search (what most changes the tone)."""
HELD_NOISE = {"noise_db": -18.0, "noise_decay": 4.0}
BOW_SCAN = ("brightness", "position")
TUBE_SCAN = ("brightness", "breath_noise")
CLOSE = 1.6
"""Candidates within this factor of the best score are too close to call: replayed on the blind rounds, the closer of
two sounds that near each other was the user's better one only ~70% of the time, however small or large the gap (97%
beyond it)."""
MAX_CLOSE = 5
MIN_GENS = 10
POP_TOTAL = 32
"""After the halving, the survivors' populations add up to about this many renders per round."""


def _init_worker(target: Target, a: Analysis):
    _one_blas_thread()
    _W["t"], _W["a"] = target, a
    _W["b"] = {}


def _render(patch: dict, a: Analysis) -> np.ndarray:
    """The Rust engine when it's built (several times faster, and it scales across cores where numpy runs out of
    memory bandwidth), else the Python reference."""
    from .studio import _render_fast
    p = Patch.model_validate(patch)
    return _render_fast(p, [Note(note=a.midi, dur=round(a.held_s, 4), vel=0.8)], 120.0, None)


def _eval(job) -> float:
    layout, var, u = job
    a, t = _W["a"], _W["t"]
    key = (layout, var)
    if key not in _W["b"]:
        _W["b"][key] = BUILDERS[layout](a, var)
    params, build = _W["b"][key]
    v = {p.name: p.from_u(x) for p, x in zip(params, u)}
    try:
        y = _render(build(v), a)
    except Exception:  # a parameter set the schema refuses
        return 99.0
    pen = float(np.sum(np.maximum(0, np.abs(np.asarray(u) - 0.5) - 0.5) ** 2)) * 10  # outside the box
    return distance(t, y) + late(y, a.attack_s) + pen


class CMA:
    """Minimal CMA-ES (Hansen's tutorial) on [0, 1]^d."""

    def __init__(self, x0, sigma=0.2, seed=0, lam=None):
        self.d = d = len(x0)
        self.rng = np.random.default_rng(seed)
        self.m = np.array(x0, dtype=float)
        self.s = sigma
        self.set_lam(lam or 4 + int(3 * math.log(d)))
        self.pc = np.zeros(d)
        self.ps = np.zeros(d)
        self.C = np.eye(d)
        self.chi = math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
        self.best = (math.inf, self.m.copy())
        self.g = 0

    def set_lam(self, lam: int) -> None:
        """Population size (and the weights and rates that follow from it); the state carries over."""
        d = self.d
        self.lam = lam
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / d) / (d + 4 + 2 * self.mueff / d)
        self.cs = (self.mueff + 2) / (d + self.mueff + 5)
        self.c1 = 2 / ((d + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((d + 2) ** 2 + self.mueff))
        self.ds = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (d + 1)) - 1) + self.cs

    def ask(self) -> np.ndarray:
        self.ev, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(self.ev, 1e-20))
        z = self.rng.standard_normal((self.lam, self.d))
        self.y = z @ np.diag(self.D) @ self.B.T
        return self.m + self.s * self.y

    def tell(self, xs: np.ndarray, fs) -> None:
        fs = np.asarray(fs)
        idx = np.argsort(fs)
        if fs[idx[0]] < self.best[0]:
            self.best = (float(fs[idx[0]]), np.clip(xs[idx[0]], 0, 1).copy())
        ys = self.y[idx[:self.mu]]
        yw = self.w @ ys
        self.m = self.m + self.s * yw
        Cinvsqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (Cinvsqrt @ yw)
        self.g += 1
        hs = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.g)) / self.chi < 1.4 + 2 / (self.d + 1)
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) +
                  (1 - hs) * self.cc * (2 - self.cc) * self.C) + self.cmu * (ys.T * self.w) @ ys)
        self.s *= math.exp((self.cs / self.ds) * (np.linalg.norm(self.ps) / self.chi - 1))
        self.s = min(self.s, 0.5)


def _workers() -> int:
    return max(1, min(16, (os.cpu_count() or 2) - 2))


def _one_blas_thread() -> None:
    """Limit numpy's BLAS to one thread in this process: forked workers each inherit the parent's whole thread pool
    and, sixteen at once, run ten times slower. (OpenBLAS reads its environment only at start, so call it.)"""
    import ctypes
    try:
        maps = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        maps = []
    libs = {ln.split()[-1] for ln in maps if "openblas" in ln.lower() and ln.split()[-1].startswith("/")}
    for lib in libs:
        try:
            h = ctypes.CDLL(lib)
        except OSError:
            continue
        for fn in ("scipy_openblas_set_num_threads64_", "openblas_set_num_threads64_", "openblas_set_num_threads",
                   "scipy_openblas_set_num_threads"):
            f = getattr(h, fn, None)
            if f is not None:
                f(1)
                break


@contextmanager
def _main_hidden():
    """New worker processes re-import the caller's main module unless it looks like an interactive session; the
    workers only need this module, and a re-import fails from stdin or reruns a script without a main guard."""
    import sys
    m = sys.modules.get("__main__")
    saved = {k: m.__dict__[k] for k in ("__file__", "__spec__") if m is not None and k in m.__dict__}
    try:
        for k in saved:
            setattr(m, k, None) if k == "__spec__" else delattr(m, k)
        yield
    finally:
        for k, v in saved.items():
            setattr(m, k, v)


def _pool(t: Target, a: Analysis) -> ProcessPoolExecutor:
    """Workers from a fork server (forking the MCP server itself, with its threads, can deadlock); where there is
    none, spawned. Use inside _main_hidden()."""
    if "forkserver" in multiprocessing.get_all_start_methods():
        ctx = multiprocessing.get_context("forkserver")
        ctx.set_forkserver_preload(["mcpsynth.audiomatch", "mcpsynth.studio"])  # imported once, then forked
    else:
        ctx = multiprocessing.get_context("spawn")
    ex = ProcessPoolExecutor(_workers(), mp_context=ctx, initializer=_init_worker, initargs=(t, a))
    list(ex.map(_warm, range(_workers())))  # every worker up (and its first render done) before the clock runs
    return ex


def _warm(_i) -> None:
    a = _W["a"]
    lay, var = variants(a)[0] if variants(a) else ("noise", "bandpass:white")
    params, build = BUILDERS[lay](a, var)
    _render(build({p.name: p.init for p in params}), a)


def search(x: np.ndarray, time_s: float = 120.0, layouts=LAYOUTS, seed: int = 0, keep: int = 3,
           max_evals: int | None = None) -> dict:
    """Match the note in x (stereo, from its onset). Returns {"analysis", "candidates": [{layout, variant,
    distance, terms, values, patch}], "evaluations"}."""
    a = analyze_note(x)
    t = prepare_target(x, a.decaying)
    if "physical" in layouts and a.pitched and a.inharmonic < 0.4 and not a.decaying:
        a.tube_tables = _tube_tables(x, a)
    vs = variants(a, tuple(layouts))
    if not vs:
        raise ValueError(f"none of the layouts {list(layouts)} fit this sound")
    if any("friction" in var for _, var in vs):
        a.bow_tables = _bow_tables(x, a)
    states = {}
    with _main_hidden(), _pool(t, a) as ex:
        t0 = time.time()
        # a coarse grid over each variant's two main tone parameters puts CMA-ES in the right valley
        jobs, owners = [], []
        for lay, var in vs:
            params, _ = BUILDERS[lay](a, var)
            u0 = [p.to_u(p.init) for p in params]
            idx = [i for i, p in enumerate(params) if p.name in (BOW_SCAN if "friction" in var else TUBE_SCAN if "tube" in var else SCAN[lay])]
            jobs.append((lay, var, u0))
            owners.append((lay, var))
            starts = [u0]
            if not a.decaying and a.noise > NOISY and any(p.name == "noise_db" for p in params):
                # a held note's air lasts as long as it does: a valley of its own, found by luck otherwise
                starts.append([p.to_u(HELD_NOISE.get(p.name, p.init)) for p in params])
            for base in starts:
                for g in np.linspace(0.05, 0.95, 5):
                    for h in np.linspace(0.05, 0.95, 5) if len(idx) > 1 else [None]:
                        u = list(base)
                        u[idx[0]] = float(g)
                        if h is not None:
                            u[idx[1]] = float(h)
                        jobs.append((lay, var, u))
                        owners.append((lay, var))
        fs = list(ex.map(_eval, jobs, chunksize=max(1, len(jobs) // (4 * _workers()))))
        evals = len(fs)
        for i, k in enumerate(vs):
            mine = [(f, j[2]) for f, j, o in zip(fs, jobs, owners) if o == k]
            f, u = min(mine, key=lambda m: m[0])
            states[k] = CMA(u, 0.15, seed + i)
            states[k].best = (f, np.array(u))
        alive = list(states)
        rounds = 0
        while True:
            jobs, owners, asks = [], [], {}
            for k in alive:
                xs = states[k].ask()
                asks[k] = xs
                for xi in xs:
                    jobs.append((k[0], k[1], np.clip(xi, -0.2, 1.2).tolist()))
                    owners.append(k)
            fs = list(ex.map(_eval, jobs, chunksize=max(1, len(jobs) // (4 * _workers()))))
            evals += len(fs)
            rounds += 1
            for k in alive:
                states[k].tell(asks[k], [f for f, o in zip(fs, owners) if o == k])
            el = time.time() - t0
            if max_evals:  # a budget in renders instead of seconds: the same result on any machine
                el = time_s * evals / max_evals
            # successive halving: at 25%, 50% and 75% of the time the better half races on (each variant gets
            # at least MIN_GENS generations first)
            stage = int(4 * el / time_s)
            want = max(1, math.ceil(len(vs) / 2 ** stage))
            if len(alive) > want and rounds >= MIN_GENS * (1 + stage):
                alive = sorted(alive, key=lambda k: states[k].best[0])[:want]
                # fewer variants: bigger populations keep the workers busy (a fixed size, not the core count,
                # so a run is the same on any machine)
                for k in alive:
                    lam = max(4 + int(3 * math.log(states[k].d)), POP_TOTAL // len(alive))
                    if lam > states[k].lam:
                        states[k].set_lam(lam)
            if el >= time_s:
                break
    ranked = sorted(states, key=lambda k: states[k].best[0])
    cands, seen = [], set()
    for k in ranked:
        kind = k[0] + (":tube" if "tube" in k[1] else "")  # the best of each layout, a bow and a blown tube apart
        if kind in seen:
            continue
        seen.add(kind)
        params, build = BUILDERS[k[0]](a, k[1])
        v = {p.name: p.from_u(u) for p, u in zip(params, states[k].best[1])}
        patch = build(v)
        if "friction" in k[1]:
            patch = _bow_finish(patch, x, t, a)
        elif "tube" in k[1]:
            patch = _blown_finish(patch, x, t, a)
        y = _render(patch, a)
        d, terms = distance(t, y, parts=True)
        terms["late"] = round(late(y, a.attack_s), 3)
        d += terms["late"]
        cands.append({"layout": k[0], "variant": k[1], "distance": round(d, 4), "terms": terms, "speaks_ms": round(speaks_ms(y)),
                      "values": {n: round(x, 5) for n, x in v.items()}, "patch": patch})
    cands = sorted(cands, key=lambda c: c["distance"])  # (a bow's curve can move it up)
    for c in cands:
        c["too_close_to_call"] = len(cands) > 1 and c["distance"] < CLOSE * cands[0]["distance"]
    if len(cands) > 1 and not cands[1]["too_close_to_call"]:
        cands[0]["too_close_to_call"] = False
    cands = cands[:max(keep, min(MAX_CLOSE, sum(c["too_close_to_call"] for c in cands)))]
    return {"analysis": a, "candidates": cands, "evaluations": evals, "rounds": rounds,
            "variants": [f"{lay}/{var}" for lay, var in vs]}


# ---------------------------------------------------------------- finishing

def finish_patch(c: dict, a: Analysis, name: str) -> dict:
    """The candidate as a preset: name, description, two macros centred on the fit, level matched."""
    from .analysis import loudness_lufs
    p = dict(c["patch"])
    lay = c["layout"]
    mods = list(p.get("modulation", []))
    bowed = "friction" in c["variant"] or "tube" in c["variant"]  # driven for as long as it's held
    # Brightness: the layout's tone control, moved +-; at 0.5 the fitted value
    if lay in ("subtractive", "noise", "wavetable"):
        f = dict(p["filters"][0])
        f["cutoff_hz"] = round(max(20.0, f["cutoff_hz"] / 2.0), 2)  # amount 2 octaves, centred
        p["filters"] = [f]
        mods.append({"source": "macro1", "target": "filter1.cutoff", "amount": 2.0})
    elif lay == "fm":
        o = dict(p["oscillators"][0])
        amt = round(max(0.5, o["index"]), 3)
        o["index"] = round(max(0.0, o["index"] - amt / 2), 3)
        p["oscillators"] = [o] + p["oscillators"][1:]
        mods.append({"source": "macro1", "target": "osc1.index", "amount": amt})
    else:
        b = p["oscillators"][0]["brightness"]
        amt = round(max(0.05, min(0.6, 2 * b, 2 * (1 - b))), 3)
        n = len(p["oscillators"]) if bowed else 1  # (a stereo bow is two strings)
        p["oscillators"] = [{**o, "brightness": round(max(0.0, b - amt / 2), 4)} if i < n else o
                            for i, o in enumerate(p["oscillators"])]
        mods += [{"source": "macro1", "target": f"osc{i + 1}.brightness", "amount": amt} for i in range(n)]
    # Length: decay and release (physical: the ring time; a bow rings as long as it's held), +-1 octave
    knob2 = "Length"
    env = dict(p["envelopes"]["amp"])
    vib = next((i for i, m in enumerate(mods) if bowed and m["target"] == "pitch"), None)
    if vib is not None:  # a bowed note's second knob is its vibrato: none to twice the recording's
        knob2 = "Vibrato"
        mods[vib] = {**mods[vib], "amount": round(2 * mods[vib]["amount"], 3), "via": "macro2"}
    elif bowed:
        env["release_s"] = round(max(0.001, env["release_s"] / 2), 4)
    elif lay == "physical":
        o = dict(p["oscillators"][0])
        o["decay_s"] = round(max(0.02, o["decay_s"] / 2), 4)
        p["oscillators"] = [o] + p["oscillators"][1:]
        mods.append({"source": "macro2", "target": "osc1.decay", "amount": 2.0})
        env["release_s"] = round(max(0.001, env["release_s"] / 2), 4)
    else:
        env["decay_s"] = round(max(0.001, env["decay_s"] / 2), 4)
        env["release_s"] = round(max(0.001, env["release_s"] / 2), 4)
        mods.append({"source": "macro2", "target": "amp_env.decay", "amount": 2.0})
    if knob2 == "Length":
        mods.append({"source": "macro2", "target": "amp_env.release", "amount": 2.0})
    p["envelopes"] = {**p["envelopes"], "amp": env}
    p["modulation"] = mods
    p["macros"] = [{"name": "Brightness", "value": 0.5}, {"name": knob2, "value": 0.5}]
    p["name"] = name
    p["description"] = (f"Matched from a recording ({lay} layout, {c['variant']}). Brightness and {knob2} sit at "
                        f"the fitted sound in the middle.")
    p["tags"] = ["matched", lay]
    p["master"] = {"level_db": -6.0, "velocity_sensitivity": 0.5}
    y = np.asarray(_render(p, a))
    lufs = loudness_lufs(y, SR)
    if np.isfinite(lufs):  # -16 LUFS as the analysis suggests, keeping 1 dB of headroom
        peak = 20 * math.log10(max(float(np.abs(y).max()), 1e-9))
        p["master"]["level_db"] = round(max(-40.0, min(6.0, -6.0 + min(-16.0 - lufs, -1.0 - peak))), 1)
    Patch.model_validate(p)
    return p


def match_file(path, at_s: float | None = None, time_s: float = 120.0, layouts=LAYOUTS, out_dir=None,
               name: str | None = None, keep: int = 3, max_evals: int | None = None) -> dict:
    """The whole job: slice, analyse, search, finish; writes the target slice and each candidate as WAVs."""
    from scipy.io import wavfile
    bad = [lay for lay in layouts if lay not in LAYOUTS]
    if bad:
        raise ValueError(f"unknown layouts {bad}: use {list(LAYOUTS)}")
    x = load_audio(path)
    note, nt, ns = pick_note(x, at_s)
    r = search(note, time_s=time_s, layouts=layouts, keep=keep, max_evals=max_evals)
    a = r["analysis"]
    out_dir = Path(out_dir) if out_dir else None
    stem = Path(path).stem
    nm = name or f"Matched {stem}"[:60]
    res = {"note": {"start_s": round(nt["start"] / SR, 3), "end_s": round(nt["end"] / SR, 3),
                    "notes_found": len(ns), "midi": a.midi},
           "analysis": a.summary(), "variants_tried": r["variants"], "evaluations": r["evaluations"],
           "candidates": []}
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        tw = out_dir / f"match-{stem}-target.wav"
        peak = np.abs(note).max() or 1.0
        wavfile.write(tw, SR, np.ascontiguousarray((note / peak * 0.7).T.astype(np.float32)))
        res["target_wav"] = str(tw)
    for i, c in enumerate(r["candidates"]):
        p = finish_patch(c, a, f"{nm} ({c['layout']})" if i else nm)
        row = {"layout": c["layout"], "variant": c["variant"], "distance": c["distance"], "terms": c["terms"],
               "speaks_ms": c["speaks_ms"], "too_close_to_call": c["too_close_to_call"], "patch": p}
        if out_dir:
            y = np.asarray(_render(p, a))
            w = out_dir / f"match-{stem}-{i + 1}-{c['layout']}.wav"
            wavfile.write(w, SR, np.ascontiguousarray(y.T.astype(np.float32)))
            row["wav"] = str(w)
        res["candidates"].append(row)
    if out_dir and res["candidates"]:
        from . import melody
        m = melody.for_recording(x, [c["patch"] for c in res["candidates"]], out_dir, stem, a.midi)
        for row, w in zip(res["candidates"], m.pop("melody_wavs")):
            row["melody_wav"] = w
        res.update(m)
    close = sum(c["too_close_to_call"] for c in res["candidates"])
    res["next"] = (f"The first {close} are too close for the score to call (it agrees with the user's ears ~70% of the time "
                   f"at this distance): let them rank these blind (ab_test, target_wav as the reference) before "
                   f"calling one the best." if close else
                   "The first is clearly the closest by score. Still let the user hear it against target_wav.")
    if res.get("melody_reference_wav"):
        res["next"] += (" Rank the melody_wav renders too (melody_reference_wav as the reference): late starts, "
                        "note ends and balance show in a phrase before they do in one note.")
    elif res.get("melody_notes"):
        res["next"] += (" The recording is one note, so each candidate's melody_wav plays a tune around it with "
                        "nothing to compare to: play it to hear key tracking and note ends.")
    return res
