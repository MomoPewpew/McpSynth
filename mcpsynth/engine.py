"""Offline reference renderer.

render(patch, notes) -> float32 array (2, N) at SR. Deterministic for a given
patch (including seed) and note list. This is the reference implementation the
real-time plugin must later match.
"""
from __future__ import annotations

import math
import os
import zlib

import numpy as np
from scipy import signal

from . import fx as fxmod
from . import tables
from .rand import GLOBAL, TAG_LFO, TAG_NOTE_RANDOM, hash_uniform
from .notes import hz_to_midi, midi_to_hz, to_midi
from .schema import (Envelope, FMOsc, GranularOsc, LFO, NoiseOsc, Note, Patch, PhysicalOsc, SamplerOsc, VAOsc, WavetableOsc,
                     sync_seconds)

SR = int(os.environ.get("MCPSYNTH_SR", "48000"))
"""Sample rate of the reference renders. MCPSYNTH_SR (read at import) lets the golden tests check other rates."""
MAX_SECONDS = 60.0
INTERNAL_GAIN = 1.0  # a default single note (osc -6 dB, master -6 dB) peaks around -12 dBFS
FILTER_BLOCK = 64  # filter coefficients follow modulation every 64 samples, on a grid aligned to absolute time


def _rng(*keys) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(repr(keys).encode()))


def db(x):
    return 10 ** (np.asarray(x) / 20)


# --------------------------------------------------------------------------- envelopes & LFOs

def envelope(e: Envelope, n: int, gate: int, sr: int = SR) -> np.ndarray:
    """Single note: key down at 0, up at `gate` samples."""
    return envelope_segments(e, n, [(0, gate)], sr)


ENV_LOOP_LEVEL = np.exp(-4.6)
"""A looping envelope restarts its attack where its decay has gone 99% of the way: s + (1 - s) * this."""


def envelope_segments(e: Envelope, n: int, segs: list[tuple[int, int]], sr: int = SR,
                      scales: list | None = None) -> np.ndarray:
    """ADSR (+ delay, hold, attack curve, loop) over one voice with retriggers. segs: sorted (on, off) sample pairs,
    off <= next on. Each retrigger attacks from the current level (no click); release starts from the level at
    key-up. scales: per segment (attack, decay, release) time multipliers, from modulation read at key-down."""
    out = np.zeros(n)
    level = 0.0
    for k, (on, off) in enumerate(segs):
        if on >= n:
            break
        end = segs[k + 1][0] if k + 1 < len(segs) else n
        end = min(end, n)
        off = min(max(off, on + 1), end)
        sa, sd, sr_ = scales[k] if scales else (1.0, 1.0, 1.0)
        t = np.arange(off - on) / sr
        ads = _env_ads(e, t, level, e.attack_s * sa, e.decay_s * sd)
        out[on:off] = ads
        level = float(ads[-1]) if len(ads) else level
        if off < end:
            tr = np.arange(end - off) / sr
            out[off:end] = level * np.exp(-tr / (e.release_s * sr_ / 4.6))
            level = float(out[end - 1])
    return out


def _env_ads(e: Envelope, t: np.ndarray, level0: float, a: float, d: float) -> np.ndarray:
    """Key-down part: delay, attack from level0, hold, decay toward sustain (99% in d); with loop, repeated."""
    s, h, dl = e.sustain, e.hold_s, e.delay_s
    tau_d = d / 4.6
    p = 2.0 ** (-2 * e.attack_curve)

    def cycle(u, lv, ta):  # u: seconds since this cycle's attack began
        with np.errstate(divide="ignore", invalid="ignore"):
            rise = lv + (1 - lv) * (u / ta) ** p if ta > 0 else u
        return np.where(u < ta, rise, np.where(u < ta + h, 1.0, s + (1 - s) * np.exp(-(u - ta - h) / tau_d)))

    ta = a * (1 - level0)
    out = np.where(t < dl, level0, cycle(t - dl, level0, ta))
    if e.loop:
        first_end = dl + ta + h + d
        lv = s + (1 - s) * ENV_LOOP_LEVEL
        ta2 = a * (1 - lv)
        m = t >= first_end
        if m.any():
            out[m] = cycle((t[m] - first_end) % (ta2 + h + d), lv, ta2)
    return out


def lfo_rate(l: LFO, bpm: float) -> float:
    return 1.0 / sync_seconds(l.sync, bpm) if l.sync else l.rate_hz


LFO_EDGE_S = 0.004
"""The jumps of square, saw and sample & hold LFOs ramp over this long (at most a quarter cycle): a jump in
one sample clicks audibly on amp.level, amp.pan and oscillator levels."""


def lfo_edge(rate: float) -> float:
    """Ramp width of an LFO's jumps, in cycles."""
    return min(LFO_EDGE_S * rate, 0.25)


def lfo_wave(l: LFO, n: int, sr: int, rand_key: tuple, rate: float | None = None) -> np.ndarray:
    """rand_key = (seed, lfo index, note ordinal or rand.GLOBAL): picks the random values of random shapes."""
    rate = l.rate_hz if rate is None else rate
    ph = l.phase + rate * np.arange(n) / sr
    frac = ph % 1.0
    e = lfo_edge(rate)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _lfo_shape(l, ph, frac, e, rand_key)


def _lfo_shape(l: LFO, ph, frac, e, rand_key):
    if l.shape == "sine":
        w = np.sin(2 * np.pi * ph)
    elif l.shape == "triangle":
        w = 1 - 4 * np.abs(frac - 0.5)
    elif l.shape == "saw":  # the drop from +1 to -1 ramps over the first e of each cycle
        w = np.where(frac < e, 1 - 2 * (1 - e) * frac / e, 2 * frac - 1)
    elif l.shape == "square":  # up-edge ramps over [0, e), down-edge over [0.5, 0.5 + e)
        w = np.where(frac < e, -1 + 2 * frac / e,
            np.where(frac < 0.5, 1.0, np.where(frac < 0.5 + e, 1 - 2 * (frac - 0.5) / e, -1.0)))
    else:
        seed, li, who = rand_key
        cyc = np.floor(ph - l.phase).astype(np.int64)
        v0 = hash_uniform(seed, TAG_LFO + li, who, cyc)
        if l.shape == "sample_hold":  # glides from the previous value over the first e of each cycle
            f = (ph - l.phase) % 1.0
            vp = hash_uniform(seed, TAG_LFO + li, who, cyc - 1)
            w = np.where(f < e, vp + (v0 - vp) * f / e, v0)
        else:  # smooth_random: cosine interpolation between random points
            f = (ph - l.phase) % 1.0
            m = (1 - np.cos(np.pi * f)) / 2
            w = v0 * (1 - m) + hash_uniform(seed, TAG_LFO + li, who, cyc + 1) * m
    return w


def _fade(t_on: np.ndarray, fade_s: float) -> np.ndarray | float:
    if fade_s <= 0:
        return 1.0
    return np.clip(t_on / fade_s, 0, 1)


# --------------------------------------------------------------------------- filters

def _biquad_coeffs(kind: str, fc: np.ndarray, q: np.ndarray, sr: int):
    """RBJ cookbook, vectorized. Returns b (k,3), a (k,3) normalized."""
    w0 = 2 * np.pi * np.clip(fc, 10, 0.45 * sr) / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2 * q)
    if kind == "lowpass":
        b = np.stack([(1 - cw) / 2, 1 - cw, (1 - cw) / 2], -1)
    elif kind == "highpass":
        b = np.stack([(1 + cw) / 2, -(1 + cw), (1 + cw) / 2], -1)
    elif kind == "bandpass":  # constant 0 dB peak gain
        b = np.stack([alpha, np.zeros_like(alpha), -alpha], -1)
    elif kind == "notch":
        b = np.stack([np.ones_like(cw), -2 * cw, np.ones_like(cw)], -1)
    else:
        raise ValueError(kind)
    a = np.stack([1 + alpha, -2 * cw, 1 - alpha], -1)
    return b / a[:, :1], a / a[:, :1]


def block_starts(n: int, offset: int, block: int = FILTER_BLOCK) -> np.ndarray:
    """Coefficient update points of a voice starting at absolute sample `offset`: its first sample, then every
    absolute multiple of `block` (the real-time engine updates on the same grid)."""
    first = (-offset) % block
    starts = np.arange(first, n, block)
    return starts if first == 0 else np.concatenate([[0], starts])


def biquad_mod(x: np.ndarray, kind: str, fc, q, sr: int = SR, offset: int = 0) -> np.ndarray:
    """Filter x (C, N) with possibly time-varying fc/q (scalar or (N,)). offset = absolute start sample."""
    n = x.shape[-1]
    fc = np.broadcast_to(np.asarray(fc, dtype=np.float64), (n,))
    q = np.broadcast_to(np.asarray(q, dtype=np.float64), (n,))
    if np.ptp(fc) < 1e-6 and np.ptp(q) < 1e-9:
        b, a = _biquad_coeffs(kind, fc[:1], q[:1], sr)
        return signal.lfilter(b[0], a[0], x, axis=-1)
    starts = block_starts(n, offset)
    ends = np.append(starts[1:], n)
    b, a = _biquad_coeffs(kind, fc[starts], q[starts], sr)
    y = np.empty_like(x)
    zi = np.zeros(x.shape[:-1] + (2,))
    for k, (s, e) in enumerate(zip(starts, ends)):
        y[..., s:e], zi = signal.lfilter(b[k], a[k], x[..., s:e], axis=-1, zi=zi)
    return y


def _drive(x: np.ndarray, drive_db) -> np.ndarray:
    """Pre-filter tanh saturation (drive_db scalar or per sample)."""
    if isinstance(drive_db, np.ndarray):  # modulated drive, per sample
        d = np.clip(drive_db, 0, 48)
        g = db(d)
        return np.where(d > 0, np.tanh(g * x) / np.tanh(g), x)
    if drive_db > 0:
        g = db(min(drive_db, 48))
        return np.tanh(g * x) / np.tanh(g)
    return x


LADDER_MAX_K = 4.2
"""Ladder feedback at resonance 1: it self-oscillates from k = 4 (resonance ~0.95) up."""
LADDER_COMP = 0.5
"""A ladder loses bass as resonance rises (passband gain 1/(1+k)); the input is raised by 1 + LADDER_COMP*k."""


def ladder_filter(x: np.ndarray, fc, res) -> np.ndarray:
    """4-pole transistor-ladder lowpass: four zero-delay-feedback one-poles, the feedback solved each sample, and a
    tanh where the feedback meets the input (it growls when pushed and self-oscillates near resonance 1).
    Per sample: the cutoff can move at audio rate (filter FM)."""
    import math

    n = x.shape[-1]
    fc = np.broadcast_to(np.asarray(fc, dtype=np.float64), (n,)).tolist()
    k_ = np.broadcast_to(LADDER_MAX_K * np.clip(res, 0, 1), (n,)).tolist()
    out = np.empty_like(x)
    for ch in range(x.shape[0]):
        xs = x[ch].tolist()
        ys = [0.0] * n
        s1 = s2 = s3 = s4 = 0.0
        for i in range(n):
            g = math.tan(math.pi * min(fc[i], 0.45 * SR) / SR)
            G = g / (1 + g)
            k = k_[i]
            b = 1 - G
            S = G * G * G * b * s1 + G * G * b * s2 + G * b * s3 + b * s4
            u = math.tanh((xs[i] * (1 + LADDER_COMP * k) - k * S) / (1 + k * G * G * G * G))
            v = (u - s1) * G
            y1 = v + s1
            s1 = y1 + v
            v = (y1 - s2) * G
            y2 = v + s2
            s2 = y2 + v
            v = (y2 - s3) * G
            y3 = v + s3
            s3 = y3 + v
            v = (y3 - s4) * G
            y4 = v + s4
            s4 = y4 + v
            ys[i] = y4
        out[ch] = ys
    return out


COMB_MIN_HZ = 48.0
COMB_MAX_DELAY = 2047


def comb_filter(x: np.ndarray, fc, res) -> np.ndarray:
    """Feedback comb: peaks at fc and its multiples (a tuned, metallic resonance). Delay = 1/fc, read with linear
    interpolation; feedback = 0.95 x resonance; output scaled to keep the average level."""
    import math

    n = x.shape[-1]
    dl = np.minimum(SR / np.broadcast_to(np.asarray(fc, dtype=np.float64), (n,)), COMB_MAX_DELAY).tolist()
    fb_ = np.broadcast_to(0.95 * np.clip(res, 0, 1), (n,)).tolist()
    out = np.empty_like(x)
    for ch in range(x.shape[0]):
        xs = x[ch].tolist()
        ys = [0.0] * n
        for i in range(n):
            p = i - dl[i]
            j = math.floor(p)
            fr = p - j
            a = ys[j] if j >= 0 else 0.0
            b = ys[j + 1] if j + 1 >= 0 else 0.0
            fb = fb_[i]
            ys[i] = xs[i] + fb * (a * (1 - fr) + b * fr)
        y = np.array(ys)
        out[ch] = y * np.sqrt(1 - np.asarray(fb_) ** 2)
    return out


VOWELS = np.array([  # formant frequencies (Hz) of A, E, I, O, U
    [730, 1090, 2440],
    [530, 1840, 2480],
    [270, 2290, 3010],
    [570, 840, 2410],
    [300, 870, 2240],
], dtype=np.float64)
FORMANT_GAINS = (6.0, 3.6, 1.8)
FORMANT_REF_HZ = 2000.0
"""cutoff_hz at which a formant filter sits at the natural vowel (the filter default): higher = smaller voice."""


def vowel_formants(vowel) -> np.ndarray:
    """(3,) or (3, N) formant frequencies at vowel position 0..1 (linear between neighbouring vowels)."""
    v = np.clip(np.asarray(vowel, dtype=np.float64), 0, 1) * (len(VOWELS) - 1)
    i = np.minimum(np.floor(v).astype(np.int64), len(VOWELS) - 2)
    f = v - i
    return (VOWELS[i] * (1 - f)[..., None] + VOWELS[i + 1] * f[..., None]).T


def formant_filter(x: np.ndarray, shift, vowel, res, sr: int = SR, offset: int = 0) -> np.ndarray:
    """Three parallel band-passes at the vowel's formants (x shift: cutoff_hz / FORMANT_REF_HZ), Q 4..20 by resonance."""
    n = x.shape[-1]
    fr = np.broadcast_to(vowel_formants(np.broadcast_to(vowel, (n,))), (3, n))
    shift = np.broadcast_to(shift, (n,))
    q = 4 + 16 * np.clip(res, 0, 1)
    return sum(g * biquad_mod(x, "bandpass", fr[k] * shift, q, sr, offset) for k, g in enumerate(FORMANT_GAINS))


def apply_filter(x: np.ndarray, kind: str, slope: int, fc, res, drive_db: float, sr: int = SR, offset: int = 0) -> np.ndarray:
    x = _drive(x, drive_db)
    res = np.clip(res, 0, 1)
    if slope == 12:
        return biquad_mod(x, kind, fc, 0.707 + res ** 2 * 24, sr, offset)
    # 24 dB: Butterworth-ish first stage, resonant second stage
    y = biquad_mod(x, kind, fc, 0.541, sr, offset)
    return biquad_mod(y, kind, fc, 1.307 + res ** 2 * 22, sr, offset)


# --------------------------------------------------------------------------- noise

def colored_noise(color: str, shape: tuple, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(shape)
    if color == "white":
        out = w
    else:
        spec = np.fft.rfft(w, axis=-1)
        f = np.fft.rfftfreq(shape[-1], 1 / SR)
        f[0] = f[1] if len(f) > 1 else 1.0
        tilt = f ** (-0.5 if color == "pink" else -1.0)
        out = np.fft.irfft(spec * tilt, shape[-1], axis=-1)
    return out / (np.sqrt(np.mean(out ** 2)) + 1e-12) * 0.3


# --------------------------------------------------------------------------- voice

def _has_target(patch: Patch, target: str) -> bool:
    return any(m.target == target for m in patch.modulation)


def lfo_rate_mult(octaves):
    return 2.0 ** np.clip(octaves, -8, 8)


def env_time_mult(octaves):
    return 2.0 ** np.clip(octaves, -8, 8)


class _Mods:
    """Evaluates the mod matrix for one voice."""

    def __init__(self, patch: Patch, sources: dict):
        self.patch = patch
        self.sources = sources

    def get(self, target: str, n: int) -> np.ndarray | float:
        total = 0.0
        for m in self.patch.modulation:
            if m.target == target:
                s = self.sources[m.source]
                if m.curve:  # Rust: Route::value (np.interp's formula, flat beyond the ends)
                    s = np.interp(s, [p[0] for p in m.curve], [p[1] for p in m.curve])
                v = m.amount * s
                v = v * self.sources[m.via] if m.via else v
                total = total + (np.floor(v + 0.5) if m.quantize else v)
        if isinstance(total, np.ndarray) and total.shape[-1] != n:
            total = total[:n]
        return total

    def max_abs(self, *targets: str) -> float:
        return sum(abs(m.amount) * m.headroom_scale() for m in self.patch.modulation if m.target in targets)


def _pan_gains(pan) -> tuple:
    p = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    return np.cos(p) * np.sqrt(2), np.sin(p) * np.sqrt(2)


def _tail_samples(e: Envelope) -> int:
    return int(2.0 * e.release_s * SR) + 64  # ~ -80 dB


class VoicePlan:
    """What one voice plays: a pitch curve, key-down segments, and per-sample velocity / note ordinal.
    note_ord = position of the note-on in time order (keys note_random and retriggered random LFOs)."""

    def __init__(self, start: int, pitch: np.ndarray, segs: list, vel: np.ndarray, note_ord: np.ndarray, expr=None):
        self.start, self.pitch, self.segs, self.vel, self.note_ord = start, pitch, segs, vel, note_ord
        self.expr = expr  # None, or per sample (pressure, slide, bend semitones): the notes' MPE curves
        self.rel = [0.0] * len(segs)  # per segment: the release_velocity source after its key-up (-1..1)
        self.keys = [0] * len(segs)  # per segment: the key it was struck on (samplers pick their zones by it)


def rel_bipolar(release_vel: float) -> float:
    return (release_vel - 0.5) * 2.0


EXPR_KINDS = ("pressure", "slide", "bend")


def has_expr(nt: Note) -> bool:
    return any(getattr(nt, k) for k in EXPR_KINDS)


def expr_curves(nt: Note, on: int, idx: np.ndarray) -> np.ndarray:
    """A note's (pressure, slide, bend) at absolute sample positions idx; it started at sample `on`. Breakpoints
    fall on whole samples; linear between them, held outside (the plugin's offline render does the same)."""
    out = np.zeros((3, len(idx)))
    for k, name in enumerate(EXPR_KINDS):
        pts = getattr(nt, name)
        if pts:
            out[k] = np.interp(idx, [on + _round(t * SR) for t, _ in pts], [v for _, v in pts])
    return out


def _step(n: int, segs: list, values: list) -> np.ndarray:
    """Per-sample array holding values[k] from segs[k].on until the next segment's on."""
    out = np.full(n, float(values[0]))
    for (on, _), v in zip(segs, values):
        out[on:] = v
    return out


def note_events(notes: list[Note], chord=(), exmap=None) -> list[tuple[int, bool, int, float, int]]:
    """(sample, is_on, midi, vel, ordinal), in time order; at the same sample note-offs come first
    (the real-time render feeds the plugin engine the same sequence). `chord`: offsets each key plays.
    exmap: filled with {ordinal: (on sample, Note)} for notes with MPE curves."""
    order = sorted(range(len(notes)), key=lambda i: notes[i].start)
    ev = []
    j = 0
    for i in order:
        nt = notes[i]
        on = int(nt.start * SR)
        off = on + max(1, int(nt.dur * SR))
        for iv in list(chord) or [0]:
            k = to_midi(nt.note) + iv
            if 0 <= k <= 127:
                if exmap is not None and has_expr(nt):
                    exmap[j] = (on, nt)
                ev.append((on, True, k, nt.vel, j))
                ev.append((off, False, k, nt.release_vel, j))
                j += 1
    ev.sort(key=lambda e: (e[0], e[1]))
    return ev


TAG_ARP = 8


def _round(x: float) -> int:
    return int(math.floor(x + 0.5))


def arp_step_samples(arp, bpm: float) -> int:
    return max(1, _round(sync_seconds(arp.rate, bpm) * SR))


def _arp_pick(patch: Patch, held: dict, step: int, count: int) -> list[tuple[int, float]]:
    """The notes one arp step plays, from the held keys {midi: (vel, press order)}."""
    a = patch.arp
    base, seen = [], set()
    for k, (v, _) in sorted(held.items(), key=lambda kv: kv[1][1]):
        for iv in list(patch.voice.chord) or [0]:
            m = k + iv
            if 0 <= m <= 127 and m not in seen:
                seen.add(m)
                base.append((m, v))
    if not base:
        return []
    if a.mode != "played":
        base.sort(key=lambda x: x[0])
    if a.mode == "chord":
        o = period_keys(patch) * (step % a.octaves)
        return [(m + o, v) for m, v in base if m + o <= 127]
    pk = period_keys(patch)
    exp = [(m + pk * o, v) for o in range(a.octaves) for m, v in base if m + pk * o <= 127]
    n = len(exp)
    if a.mode == "down":
        i = n - 1 - step % n
    elif a.mode == "updown":
        c = 2 * n - 2
        i = 0 if n == 1 else (step % c if step % c < n else c - step % c)
    elif a.mode == "random":
        u = float(hash_uniform(patch.seed, TAG_ARP, 0, count)[0])
        i = min(n - 1, int((u + 1) / 2 * n))
    else:  # up, played
        i = step % n
    return [exp[i]]


def arp_events(patch: Patch, raw: list, bpm: float) -> list[tuple[int, bool, int, float, int]]:
    """Turn key events into the arpeggiator's notes. The first key down starts the clock (a step right away);
    every step reads the keys held at that sample (keys pressed at that very sample count, keys released don't);
    the run stops when the last key goes up. Arp notes get the ordinals."""
    L = arp_step_samples(patch.arp, bpm)
    gate = max(1, _round(patch.arp.gate * L))
    held: dict = {}
    out = []
    presses = running = nxt = step = count = j = 0
    for t, is_on, k, v, _ in raw:
        while running and nxt < t:
            for m, vel in _arp_pick(patch, held, step, count):
                out += [(nxt, True, m, vel, j), (nxt + gate, False, m, 0.0, j)]
                j += 1
            step += 1
            count += 1
            nxt += L
        if is_on:
            if not held:
                running, nxt, step = True, t, 0
            presses += 1
            held[k] = (max(v, 1e-9), presses)
        else:
            held.pop(k, None)
            running = running and bool(held)
    out.sort(key=lambda e: (e[0], e[1]))
    return out


def _mono_plans(patch: Patch, events: list, tail: int, exmap: dict) -> list[VoicePlan]:
    """One voice with a stack of held notes (last note wins; releasing it returns to the newest one still held).
    mono retriggers the envelopes on every note change, legato only when no note was held. Glide goes into
    notes played while another is held (glide_mode legato) or into every note (always). A voice that has
    finished its release (amp release x2) is gone: the next note starts a new one."""
    v = patch.voice
    tau = v.glide_s / 4.6
    plans: list[VoicePlan] = []
    cur = None  # the sounding voice: dict(start, segs, vel, ord, changes, off)
    stack: list[tuple[int, float, int]] = []  # held (midi, vel, ordinal)
    last_pitch = None  # where the previous voice ended (for glide_mode always)
    kp = key_pitches(patch)

    def finish(c, n):
        pitch = np.empty(n)
        prev = c["from"]
        for k, (s0, target, glide, _) in enumerate(c["changes"]):
            s1 = c["changes"][k + 1][0] if k + 1 < len(c["changes"]) else n
            if s1 <= s0:
                continue
            p_before = pitch[s0 - 1] if s0 > 0 else prev
            if glide and p_before is not None:
                t = np.arange(s1 - s0) / SR
                pitch[s0:s1] = target + (p_before - target) * np.exp(-t / tau)
            else:
                pitch[s0:s1] = target
        segs = [(on, off if off is not None else n) for on, off in c["segs"]]
        expr = None
        if exmap:
            # the expression follows the note the voice is playing
            expr = np.zeros((3, n))
            for k, (s0, _, _, o) in enumerate(c["changes"]):
                s1 = min(n, c["changes"][k + 1][0] if k + 1 < len(c["changes"]) else n)
                if o in exmap and s1 > s0:
                    on, nt = exmap[o]
                    expr[:, s0:s1] = expr_curves(nt, on, c["start"] + np.arange(s0, s1))
        plans.append(VoicePlan(c["start"], pitch, segs, _step(n, segs, c["vel"]), _step(n, segs, c["ord"]), expr))
        plans[-1].rel = list(c["rv"])
        plans[-1].keys = list(c["keys"])
        return float(pitch[n - 1])

    def change_to(t, midi, vel, ordn, retrig, glide):
        nonlocal cur
        rel = t - cur["start"]
        if retrig:
            if cur["segs"] and cur["segs"][-1][1] is None:
                cur["segs"][-1] = (cur["segs"][-1][0], rel)  # cut short by the retrigger
            cur["segs"].append((rel, None))
            cur["rv"].append(0.0)
            cur["keys"].append(midi)
            cur["vel"].append(vel)
            cur["ord"].append(ordn)
        cur["changes"].append((rel, kp[midi], glide and v.glide_s > 0, ordn))
        cur["off"] = None

    for t, is_on, midi, vel, ordn in events:
        if cur is not None and cur["off"] is not None and t >= cur["off"] + tail:
            last_pitch = finish(cur, cur["off"] + tail - cur["start"])
            cur = None
        if is_on:
            held = bool(stack)
            stack.append((midi, vel, ordn))
            if cur is None:
                cur = {"start": t, "segs": [], "vel": [], "ord": [], "changes": [], "off": None, "from": last_pitch,
                       "rv": [], "keys": []}
                change_to(t, midi, vel, ordn, True, v.glide_mode == "always")
            elif held:
                change_to(t, midi, vel, ordn, v.mode == "mono", True)
            else:
                change_to(t, midi, vel, ordn, True, v.glide_mode == "always")
        else:
            idx = next((k for k in range(len(stack) - 1, -1, -1) if stack[k][2] == ordn), None)
            if idx is None:
                continue
            was_top = idx == len(stack) - 1
            stack.pop(idx)
            if not was_top or cur is None:
                continue
            if stack:
                m, vl, o = stack[-1]
                change_to(t, m, vl, o, v.mode == "mono", True)
            else:
                rel = t - cur["start"]
                on = cur["segs"][-1][0]
                cur["segs"][-1] = (on, max(rel, on + 1))
                cur["rv"][-1] = rel_bipolar(vel)
                cur["off"] = cur["start"] + max(rel, on + 1)
    if cur is not None:
        end = (cur["off"] + tail) if cur["off"] is not None else max(e[0] for e in events) + tail
        finish(cur, end - cur["start"])
    return plans


def key_pitches(patch: Patch) -> list[float]:
    """The pitch each key plays (fractional MIDI note numbers): the patch's tuning, else 12-tone equal."""
    return patch.tuning.key_pitches() if patch.tuning else [float(k) for k in range(128)]


def period_keys(patch: Patch) -> int:
    """Keys per octave (per period of the tuning): what the arp's octaves and chord memory's +12 mean in keys."""
    return len(patch.tuning.degree_cents()) if patch.tuning else 12


def plan_voices(patch: Patch, notes: list[Note], bpm: float = 120.0) -> list[VoicePlan]:
    tail = max(_tail_samples(patch.envelopes.amp), release_tail(patch))
    exmap: dict = {}  # MPE curves (not with the arpeggiator: its notes are its own)
    if patch.arp:
        events = arp_events(patch, note_events(notes), bpm)
    else:
        events = note_events(notes, patch.voice.chord, exmap)
    if patch.voice.mode != "poly":
        return _mono_plans(patch, events, tail, exmap)
    offs = {e[4]: e[0] for e in events if not e[1]}
    offs_rv = {e[4]: e[3] for e in events if not e[1]}
    kp = key_pitches(patch)
    plans = []
    for t, is_on, midi, vel, ordn in events:
        if not is_on:
            continue
        gate = offs[ordn] - t
        n = gate + tail
        expr = None
        if ordn in exmap:
            expr = expr_curves(exmap[ordn][1], t, t + np.arange(n))
        plans.append(VoicePlan(t, np.full(n, kp[midi]), [(0, gate)], np.full(n, vel), np.full(n, ordn), expr))
        plans[-1].keys = [midi]
        if not patch.arp:
            plans[-1].rel = [rel_bipolar(offs_rv[ordn])]
    return plans


def render_voice(patch: Patch, plan: VoicePlan, vi: int, global_lfos: list, bpm: float, ctl=None, live=None) -> np.ndarray:
    n = len(plan.pitch)
    segs = plan.segs
    on_idx = np.zeros(n, dtype=np.int64)  # sample index of the current segment's key-down
    for on, _ in segs:
        on_idx[on:] = on
    t_on = (np.arange(n) - on_idx) / SR

    seg_rand = [[float(v) for v in hash_uniform(patch.seed, TAG_NOTE_RANDOM, int(plan.note_ord[on]), np.arange(3))]
                for on, _ in segs]
    sources: dict = {
        "velocity": plan.vel,
        "key": (plan.pitch - 60) / 12,
        "note_random": _step(n, segs, [r[0] for r in seg_rand]),
        "note_random2": _step(n, segs, [r[1] for r in seg_rand]),
        "note_random3": _step(n, segs, [r[2] for r in seg_rand]),
        **patch.macro_values(),
        "mod_wheel": ctl.mod_wheel if ctl else 0.0,
        "aftertouch": ctl.aftertouch if ctl else 0.0,
        "slide": ctl.slide if ctl else 0.0,
        "amp_env": 0.0, "env1": 0.0, "env2": 0.0,
    }
    if plan.expr is not None:
        # a note's own pressure / slide, or the whole keyboard's, whichever is higher
        sources["aftertouch"] = np.maximum(sources["aftertouch"], plan.expr[0])
        sources["slide"] = np.maximum(sources["slide"], plan.expr[1])
    seg_end = [segs[k + 1][0] if k + 1 < len(segs) else n for k in range(len(segs))]
    # release velocity: 0 while the key is down, the key-up's value after it
    relv = np.zeros(n)
    for k, (on, off) in enumerate(segs):
        end = min(seg_end[k], n)
        relv[min(max(off, on + 1), end):end] = plan.rel[k]
    sources["release_velocity"] = relv

    def retrig_lfo(li, l, mult=None):
        """A retriggered LFO, restarting at every key-down; mult: per-sample rate multiplier (rate modulation)."""
        w = np.zeros(n)
        rate = lfo_rate(l, bpm)
        for k, (on, _) in enumerate(segs):
            end = seg_end[k]
            key = (patch.seed, li, int(plan.note_ord[on]))
            if mult is None:
                w[on:end] = lfo_wave(l, end - on, SR, key, rate)
            else:
                inc = rate * mult[on:end] / SR
                ph = l.phase + np.concatenate(([0.0], np.cumsum(inc)[:-1]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    w[on:end] = _lfo_shape(l, ph, ph % 1.0, lfo_edge(rate), key)
        return w

    # LFOs as at key-down (an LFO's value there doesn't depend on its rate): envelope times read them
    for li, l in enumerate(patch.lfos):
        if l.retrigger:
            w = retrig_lfo(li, l)
        else:
            g = global_lfos[li]
            w = g[plan.start:plan.start + n]
            if len(w) < n:
                w = np.pad(w, (0, n - len(w)))
        sources[f"lfo{li + 1}"] = w * _fade(t_on, l.fade_in_s)
    mods = _Mods(patch, sources)

    def env_scales(name):
        if not any(m.target.startswith(name + ".") for m in patch.modulation):
            return None
        out = []
        # release_velocity -> release time: read at key-up (it is 0 at key-down)
        rel_amt = sum(m.amount for m in patch.modulation if m.source == "release_velocity" and m.target == name + ".release")
        for k, (on, _) in enumerate(segs):
            sc = []
            for prm in ("attack", "decay", "release"):
                v = mods.get(f"{name}.{prm}", n)
                v = v[on] if isinstance(v, np.ndarray) else v
                if prm == "release":
                    v = v + rel_amt * plan.rel[k]
                sc.append(float(env_time_mult(v)))
            out.append(tuple(sc))
        return out

    sources["amp_env"] = envelope_segments(patch.envelopes.amp, n, segs, scales=env_scales("amp_env"))
    for name in ("env1", "env2"):
        e = getattr(patch.envelopes, name)
        if e is not None:
            sources[name] = envelope_segments(e, n, segs, scales=env_scales(name))
    # rate-modulated retriggered LFOs (their rate may follow envelopes, so they come after them)
    for li, l in enumerate(patch.lfos):
        if l.retrigger and _has_target(patch, f"lfo{li + 1}.rate"):
            mult = np.broadcast_to(lfo_rate_mult(mods.get(f"lfo{li + 1}.rate", n)), (n,))
            sources[f"lfo{li + 1}"] = retrig_lfo(li, l, mult) * _fade(t_on, l.fade_in_s)
    global_pitch = mods.get("pitch", n)
    if ctl and ctl.pitch_bend:
        global_pitch = global_pitch + ctl.pitch_bend * patch.voice.bend_range
    if plan.expr is not None:
        global_pitch = global_pitch + plan.expr[2]
    out = np.zeros((2, n))
    raw: dict = {}  # oscillator -> first unison voice's waveform x its own envelope (what cross FM / ring mod use)
    cycle_t: dict = {}  # oscillator -> per sample: where in the sample its first unison voice began a cycle (sync)
    post = None  # release samples, added after the filters and envelopes

    for oi, osc in enumerate(patch.oscillators):
        key = f"osc{oi + 1}"
        level = db(osc.level_db + mods.get(f"{key}.level", n))
        oenv = envelope_segments(osc.amp_env, n, segs) if osc.amp_env is not None else None
        if oenv is not None:
            level = level * oenv
        pan = osc.pan + mods.get(f"{key}.pan", n)

        if isinstance(osc, NoiseOsc):
            rng = _rng(patch.seed, "noise", vi, oi)
            ns = colored_noise(osc.color, (2 if osc.stereo else 1, n), rng)
            if not osc.stereo:
                ns = np.repeat(ns, 2, axis=0)
            gl, gr = _pan_gains(pan)
            out[0] += ns[0] * level * gl
            out[1] += ns[1] * level * gr
            continue

        note_pitch = np.full(n, hz_to_midi(osc.fixed_hz)) if osc.fixed_hz else plan.pitch
        base_pitch = note_pitch + osc.semitones + osc.cents / 100
        pitch_mod = global_pitch + mods.get(f"{key}.pitch", n)
        if isinstance(osc, GranularOsc):
            headroom = mods.max_abs("pitch", f"{key}.pitch") + osc.unison.detune_cents / 200 \
                + max(0.0, patch.voice.bend_range - 2)
            offset = osc.semitones + osc.cents / 100
            cache: dict = {}
            gspec = patch.table_spectra(osc.table)

            def frames_for(k):
                if k not in cache:
                    cache[k] = tables.build_frames(osc.table, round(float(midi_to_hz(k + offset)), 3), SR, headroom,
                                                   spectra=gspec)
                return cache[k]
            bc = lambda v: np.broadcast_to(np.asarray(v, dtype=np.float64), (n,))  # noqa: E731
            cloud = granular_wave(
                osc, n, segs, plan.note_ord, patch.seed, oi, bc(base_pitch + pitch_mod), bc(note_pitch),
                bc(np.clip(osc.position + mods.get(f"{key}.position", n), 0, 1)),
                bc(2.0 ** np.clip(mods.get(f"{key}.density", n), -10, 10)),
                bc(2.0 ** np.clip(mods.get(f"{key}.grain", n), -10, 10)), bc(pan), frames_for,
                live=(live, plan.start) if live is not None and osc.live_input else None)
            out[0] += cloud[0] * level
            out[1] += cloud[1] * level
            continue
        if isinstance(osc, SamplerOsc):
            att, rel = sampler_wave(osc, oi, n, segs, plan, patch.seed, note_pitch, osc.semitones + osc.cents / 100,
                                    pitch_mod, pan, patch.master.velocity_sensitivity)
            out += att * level
            if rel is not None:
                post = rel if post is None else post + rel
            continue
        if isinstance(osc, PhysicalOsc):
            freq = np.broadcast_to(midi_to_hz(base_pitch + pitch_mod), (n,))
            posm = np.broadcast_to(np.clip(osc.position + mods.get(f"{key}.position", n), 0, 1), (n,))
            brm = np.broadcast_to(np.clip(osc.brightness + mods.get(f"{key}.brightness", n), 0, 1), (n,))
            dmul = np.broadcast_to(2.0 ** np.clip(mods.get(f"{key}.decay", n), -8, 8), (n,))
            hdm = np.broadcast_to(np.clip(osc.hardness + mods.get(f"{key}.hardness", n), 0, 1), (n,))
            stm = np.broadcast_to(np.clip(osc.stiffness + mods.get(f"{key}.stiffness", n), 0, 1), (n,))
            dtm = np.broadcast_to(np.clip(osc.string_detune_cents + mods.get(f"{key}.detune", n), 0,
                                          STRING_DETUNE_MAX), (n,))
            wave = physical_wave(osc, freq, segs, plan.note_ord, patch.seed, oi, posm, brm, dmul, hdm, stm, dtm,
                                 plan.vel)
            if osc.ring_with:
                ra = np.clip(osc.ring_amount + mods.get(f"{key}.ring", n), 0, 1)
                wave = wave * (1 - ra + ra * raw[osc.ring_with - 1])
            raw[oi] = wave * oenv if oenv is not None else wave
            if osc.audible:
                gl, gr = _pan_gains(pan)
                out[0] += wave * level * gl
                out[1] += wave * level * gr
            continue
        u = osc.unison
        if u.voices > 1:
            dmod = mods.get(f"{key}.detune", n)
            if isinstance(dmod, np.ndarray) or dmod != 0:  # modulated: per sample, as linspace would
                d = np.clip(u.detune_cents + dmod, 0, 100) / 2
                detunes = [(-d + (i / (u.voices - 1)) * (2 * d)) / 100 for i in range(u.voices)]
            else:
                detunes = np.linspace(-u.detune_cents / 2, u.detune_cents / 2, u.voices) / 100
            pans = np.linspace(-u.spread, u.spread, u.voices)
        else:
            detunes, pans = np.zeros(1), np.zeros(1)
        ugain = 1 / np.sqrt(u.voices)
        # bends within 2 semitones fold their extra harmonics above ~21 kHz (inaudible): no headroom for those
        headroom = mods.max_abs("pitch", f"{key}.pitch") + (u.detune_cents + mods.max_abs(f"{key}.detune")) / 200 \
            + max(0.0, patch.voice.bend_range - 2)
        # Band-limited tables per MIDI note: the voice uses the table of the current pitch rounded up (so glides
        # never alias); fixed-pitch oscillators use one table.
        offset = osc.semitones + osc.cents / 100
        if osc.fixed_hz:
            table_note = np.zeros(n, dtype=np.int64)
            table_f = lambda _k: midi_to_hz(hz_to_midi(osc.fixed_hz) + offset)  # noqa: E731
        else:
            table_note = np.clip(np.ceil(plan.pitch - 1e-6), 0, 127).astype(np.int64)
            table_f = lambda k: midi_to_hz(k + offset)  # noqa: E731

        tname = position = None
        if isinstance(osc, VAOsc):
            if osc.wave == "pulse":
                tname = "pwm"
                position = tables.pw_to_position(np.asarray(osc.pulse_width + mods.get(f"{key}.pulse_width", n)))
            else:
                tname, position = tables.VA_TABLE[osc.wave]
        elif isinstance(osc, WavetableOsc):
            tname = osc.table
            position = np.clip(osc.position + mods.get(f"{key}.position", n), 0, 1)
        if tname is not None:
            position = np.broadcast_to(np.asarray(position, dtype=np.float64), (n,))
            runs = [(k, table_note == k) for k in np.unique(table_note)]

            spectra = patch.table_spectra(tname) if isinstance(osc, WavetableOsc) else None
            frames_k = {k: tables.build_frames(tname, round(float(table_f(k)), 3), SR, headroom, spectra=spectra)
                        for k, _ in runs}
            # hard sync restarts 1/harmonics of a cycle in: past the ripple of a jump the table may have at phase 0
            sync_skip = np.zeros(n)
            for k, mask in runs:
                sync_skip[mask] = 1.0 / tables.harmonic_count(round(float(table_f(k)), 3), SR, headroom)

            def look(ph, sel=slice(None)):
                """Table value at phases `ph` for samples `sel` (each sample uses its own pitch's table)."""
                tn, pos = table_note[sel], position[sel]
                w = np.empty(len(tn))
                for k in np.unique(tn):
                    m = tn == k
                    w[m] = tables.lookup(frames_k[k], ph[m], pos[m])
                return w

        # phase offset from cross FM (radians), and the ring-mod gain
        xph = 0.0
        if osc.fm_from:
            xph = np.clip(osc.fm_amount + mods.get(f"{key}.fm", n), 0, 40) * raw[osc.fm_from - 1]
        ring = None
        if osc.ring_with:
            ra = np.clip(osc.ring_amount + mods.get(f"{key}.ring", n), 0, 1)
            ring = 1 - ra + ra * raw[osc.ring_with - 1]

        rng = _rng(patch.seed, "phase", vi, oi)
        for ui in range(u.voices):
            freq = np.broadcast_to(midi_to_hz(base_pitch + detunes[ui] + pitch_mod), (n,))
            ph0 = rng.random() if osc.random_phase else 0.0
            phase = ph0 + np.cumsum(freq) / SR
            if isinstance(osc, FMOsc):
                index = np.clip(osc.index + mods.get(f"{key}.index", n), 0, 40)
                mod_freq = freq * osc.mod_ratio + osc.mod_fixed_hz
                mphase = np.cumsum(mod_freq) / SR
                arg = 2 * np.pi * phase * osc.carrier_ratio + index * np.sin(2 * np.pi * mphase) + xph
                fb = np.broadcast_to(np.clip(osc.feedback + mods.get(f"{key}.feedback", n), 0, 1), (n,))
                wave = fm_feedback(arg, fb) if fb.any() else np.sin(arg)
                cyc, cinc = phase * osc.carrier_ratio, freq * osc.carrier_ratio / SR
                cyc0 = ph0 * osc.carrier_ratio
            elif osc.sync_to:
                wave = synced_wave(look, freq / SR, ph0, cycle_t[osc.sync_to - 1], np.broadcast_to(xph / TAU, (n,)),
                                   sync_skip)
            else:
                wave = look(phase + xph / TAU) if osc.fm_from else look(phase)
                cyc, cinc, cyc0 = phase, freq / SR, ph0
            if ring is not None:
                wave = wave * ring
            if ui == 0:
                raw[oi] = wave * oenv if oenv is not None else wave
                if not osc.sync_to:
                    # a cycle starts where the phase passes a whole number; t = how far into the sample it did
                    fl = np.floor(cyc)
                    started = fl > np.concatenate(([np.floor(cyc0)], fl[:-1]))
                    cycle_t[oi] = np.where(started, (cyc - fl) / cinc, np.nan)
            if not osc.audible:
                continue
            gl, gr = _pan_gains(pan + pans[ui])
            sig = wave * level * ugain
            out[0] += sig * gl
            out[1] += sig * gr

    key_oct = sources["key"]
    dry = out
    filtered = []
    for fi, f in enumerate(patch.filters):
        fk = f"filter{fi + 1}"
        cutoff = f.cutoff_hz * 2 ** (f.key_track * key_oct + mods.get(f"{fk}.cutoff", n))
        if f.fm_from:  # filter FM: the oscillator moves the cutoff every sample
            cutoff = cutoff * 2 ** (np.clip(f.fm_amount + mods.get(f"{fk}.fm", n), 0, 16) * raw[f.fm_from - 1])
        res = f.resonance + mods.get(f"{fk}.resonance", n)
        drive = f.drive_db + mods.get(f"{fk}.drive", n)
        x = dry if patch.filter_routing == "parallel" else out
        if f.type == "ladder":
            y = ladder_filter(_drive(x, drive), np.clip(cutoff, 20, 20000), res)
        elif f.type == "comb":
            y = comb_filter(_drive(x, drive), np.clip(cutoff, COMB_MIN_HZ, 20000), res)
        elif f.type == "formant":
            vowel = f.vowel + mods.get(f"{fk}.vowel", n)
            y = formant_filter(_drive(x, drive), np.clip(cutoff, 20, 20000) / FORMANT_REF_HZ, vowel, res, SR, plan.start)
        else:
            y = apply_filter(x, f.type, f.slope_db, np.clip(cutoff, 20, 20000), res, drive, SR, plan.start)
        filtered.append(y)
        out = y
    if patch.filter_routing == "parallel" and len(filtered) == 2:
        m = np.clip(patch.filter_mix + mods.get("filter_mix", n), 0, 1)
        out = filtered[0] * (1 - m) + filtered[1] * m

    vel_gain = plan.vel ** (2 * patch.master.velocity_sensitivity)
    amp = sources["amp_env"] * vel_gain * db(mods.get("amp.level", n))
    gl, gr = _pan_gains(mods.get("amp.pan", n))
    out[0] *= amp * gl
    out[1] *= amp * gr
    if post is not None:
        out += post  # release samples: past the filters and envelopes
    return out


# --------------------------------------------------------------------------- cross modulation

TAU = 2 * np.pi
FM_FEEDBACK_SCALE = 2.5
"""Self-modulation depth (radians) at feedback 1. The carrier hears the average of its last two outputs, which
keeps high feedback from flipping between two states (the DX7 trick)."""


# --------------------------------------------------------------------------- physical models

TAG_PHYS = 24  # + oscillator index: exciter noise
TAG_GRAIN = 32  # + oscillator index: grain parameters
TAG_SAMPLER = 40  # + oscillator index: a note's random number for zone variations


def pick_zones(osc: SamplerOsc, key: int, vel: float, u: float, ordn: int, trigger: str = "attack") -> list:
    """The zones a key-down (or key-up: trigger "release") plays: key, velocity, random number and round-robin step
    match; the first MAX_LAYERS."""
    from .schema import MAX_LAYERS
    out = []
    for z in sampler_zones(osc):
        if z.trigger == trigger and z.lo_key <= key <= z.hi_key and z.lo_vel <= vel <= z.hi_vel and z.rand_lo <= u < z.rand_hi \
                and ordn % z.seq_length + 1 == z.seq_position:
            out.append(z)
            if len(out) == MAX_LAYERS:
                break
    return out


def read_sample(x: np.ndarray, mp: np.ndarray) -> np.ndarray:
    """One channel of a sample at fractional frame positions: 4-point Catmull-Rom, zero outside the sample.
    Rust: engine.rs, read_sample (same arithmetic)."""
    frames = len(x)
    i0 = np.floor(mp).astype(np.int64)
    f = mp - i0

    def tap(j):
        ok = (j >= 0) & (j < frames)
        return np.where(ok, x[np.clip(j, 0, frames - 1)].astype(np.float64), 0.0)
    xm1, x0, x1, x2 = tap(i0 - 1), tap(i0), tap(i0 + 1), tap(i0 + 2)
    c1 = 0.5 * (x1 - xm1)
    c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2
    c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1)
    return ((c3 * f + c2) * f + c1) * f + x0


LIVE_GUARD = 8
"""Live input: frames kept beyond input_seconds plus one second (a grain's longest read), so nothing a grain reads
is overwritten while it plays. Rust: LIVE_GUARD."""


def live_capacity(seconds: float) -> int:
    """Frames of live input that position 0..1 spans."""
    return _round(seconds * SR)


def live_valid(C: int) -> int:
    """How far back from the write position frames stay readable."""
    return C + _round(SR) + LIVE_GUARD


def read_live(x: np.ndarray, mp: np.ndarray, w_t, V: int) -> np.ndarray:
    """One channel of the live input buffer at fractional frame positions: x[a] is the a-th frame recorded; at a
    moment where w frames have been recorded, frames w-V..w-1 are readable and others read 0. Catmull-Rom as
    read_sample. Rust: engine.rs, LiveRing::read."""
    i0 = np.floor(mp).astype(np.int64)
    f = mp - i0

    def tap(j):
        ok = (j >= 0) & (j < w_t) & (j >= w_t - V)
        return np.where(ok, x[np.clip(j, 0, len(x) - 1)].astype(np.float64), 0.0)
    xm1, x0, x1, x2 = tap(i0 - 1), tap(i0), tap(i0 + 1), tap(i0 + 2)
    c1 = 0.5 * (x1 - xm1)
    c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2
    c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1)
    return ((c3 * f + c2) * f + c1) * f + x0


def live_input(patch: Patch, notes: list, total: int, gmods) -> dict | None:
    """Offline stand-in for the plugin's Sidechain input: the first live granular oscillator's input_preview,
    played from the first note's start (silence without one); and which live oscillators are frozen (freeze
    + its macro / mod wheel routes, held still offline). Rust: render()."""
    lives = [oi for oi, o in enumerate(patch.oscillators) if isinstance(o, GranularOsc) and o.live_input]
    if not lives:
        return None
    x = np.zeros((2, total), dtype=np.float32)  # the plugin's input arrives as f32
    prev = next((patch.oscillators[oi].input_preview for oi in lives if patch.oscillators[oi].input_preview), None)
    if prev:
        from . import samples
        w = samples.load(prev)
        n0 = min(int(nt.start * SR) for nt in notes)
        if n0 < total:
            rate = w.sr / SR
            mp = np.arange(total - n0) * rate
            frames = w.data.shape[1]
            for c in range(2):
                ch = w.data[min(c, w.data.shape[0] - 1)]
                x[c, n0:] = np.where(mp < frames, read_sample(ch, mp), 0.0)
    frozen = {}
    for oi in lives:
        fz = patch.oscillators[oi].freeze + gmods.get(f"osc{oi + 1}.freeze", 1)
        frozen[oi] = bool(np.asarray(fz).reshape(-1)[0] >= 0.5)
    return {"input": x, "frozen": frozen}


def sampler_zones(osc: SamplerOsc):
    if osc.zones is not None:
        return osc.zones
    from . import samples
    return samples.load_zones(osc.instrument)


def zone_loop(z, frames: int) -> tuple:
    """(mode, start, end) with the loop clipped to the sample; a loop with nothing left in it plays once."""
    le = min(z.loop_end, frames)
    if z.loop == "none" or le <= z.loop_start:
        return "none", 0, 0
    return z.loop, z.loop_start, le


def release_tail(patch: Patch) -> int:
    """Samples a voice lives after key-up for its release zones: the longest at its own speed (pitched lower, it is
    cut there). Rust: CompiledPatch::release_tail."""
    from . import samples
    tail = 0
    for osc in patch.oscillators:
        if isinstance(osc, SamplerOsc):
            for z in sampler_zones(osc):
                if z.trigger == "release":
                    w = samples.load(z.sample)
                    tail = max(tail, int(w.data.shape[1] / (w.sr / SR)) + 64)
    return tail


def sampler_wave(osc: SamplerOsc, oi: int, n: int, segs: list, plan, seed: int, note_pitch, offset: float, pitch_mod,
                 pan, vel_sens: float = 0.5) -> tuple:
    """Stereo sampler output for one voice. Each key-down picks its zones; each zone reads its sample from `offset`
    at 2^((note - root) x keytrack + tune + pitch mods) x (sample rate / output rate) frames per output sample, with
    4-point Catmull-Rom interpolation, looping as the zone says. Rust: engine.rs, OscKind::Sampler (same arithmetic)."""
    from . import samples
    out = np.zeros((2, n))
    note_pitch = np.broadcast_to(np.asarray(note_pitch, dtype=np.float64), (n,))
    pm = np.broadcast_to(np.asarray(pitch_mod, dtype=np.float64), (n,))
    pan = np.broadcast_to(np.asarray(pan, dtype=np.float64), (n,))
    for k, (on, off) in enumerate(segs):
        end = min(segs[k + 1][0] if k + 1 < len(segs) else n, n)
        if on >= end:
            continue
        ordn = int(plan.note_ord[on])
        u = (float(hash_uniform(seed, TAG_SAMPLER + oi, ordn, 0)[0]) + 1.0) / 2.0
        for z in pick_zones(osc, plan.keys[k], float(plan.vel[on]), u, ordn):
            w = samples.load(z.sample)
            frames = w.data.shape[1]
            m = end - on
            rate = w.sr / SR
            ex = (note_pitch[on:end] - z.root) * z.keytrack + z.tune_cents / 100 + offset + pm[on:end]
            inc = 2.0 ** (ex / 12) * rate
            p = np.cumsum(np.concatenate(([float(z.offset)], inc[:-1])))
            mode, ls, le = zone_loop(z, frames)
            if mode == "none":
                mp = p
            else:
                wrap = lambda q: np.where(q >= le, ls + np.mod(q - ls, le - ls), q)  # noqa: E731
                mp = wrap(p)
                r = min(max(off, on + 1), end) - on
                if mode == "sustain" and r < m:
                    # key-up: the loop lets go; play on from where it was
                    mp[r:] = np.cumsum(np.concatenate(([float(wrap(p[r:r + 1])[0])], inc[r:m - 1])))
            ys = [np.where(mp < frames, read_sample(w.data[c], mp), 0.0) for c in range(w.data.shape[0])]
            yl, yr = ys[0], ys[-1]
            g = db(z.gain_db)
            gl, gr = _pan_gains(pan[on:end] + z.pan)
            out[0, on:end] += yl * g * gl
            out[1, on:end] += yr * g * gr
    # key-ups: release zones, each trigger playing until its samples end or the voice's next key-up
    rels = [(off, k) for k, (on, off) in enumerate(segs)
            if off < min(segs[k + 1][0] if k + 1 < len(segs) else n, n)]
    if not any(z.trigger == "release" for z in sampler_zones(osc)) or not rels:
        return out, None
    post = np.zeros((2, n))
    for r, (off, k) in enumerate(rels):
        end = rels[r + 1][0] if r + 1 < len(rels) else n
        on = segs[k][0]
        ordn = int(plan.note_ord[on])
        vel = float(plan.vel[on])
        u = (float(hash_uniform(seed, TAG_SAMPLER + oi, ordn, 1)[0]) + 1.0) / 2.0
        held = (off - on) / SR
        vg = vel ** (2 * vel_sens)
        for z in pick_zones(osc, plan.keys[k], vel, u, ordn, "release"):
            w = samples.load(z.sample)
            frames = w.data.shape[1]
            rate = w.sr / SR
            ex = (float(note_pitch[off]) - z.root) * z.keytrack + z.tune_cents / 100 + offset
            inc = 2.0 ** (ex / 12) * rate
            m = end - off
            p = np.cumsum(np.concatenate(([float(z.offset)], np.full(m - 1, inc))))
            ys = [np.where(p < frames, read_sample(w.data[c], p), 0.0) for c in range(w.data.shape[0])]
            g = db(z.gain_db - z.rt_decay * held) * db(osc.level_db) * vg
            gl, gr = _pan_gains(osc.pan + z.pan)
            post[0, off:end] += ys[0] * g * gl
            post[1, off:end] += ys[-1] * g * gr
    return out, post
MAX_GRAINS = 32
"""Grains sounding at once per voice and oscillator: a grain that would be the 33rd is skipped."""
GRAIN_GAIN = 1.5
"""Grain cloud level, so it sits near a saw at the same level_db."""


def _grain_snap(so: float, mode: str) -> float:
    if mode == "semitone":
        return float(_round(so))
    if mode == "octave":
        return 12.0 * _round(so / 12)
    if mode == "fifth":
        b = 12.0 * math.floor(so / 12)
        best = b
        for c in (b + 7, b + 12):
            if abs(c - so) < abs(best - so):
                best = c
        return best
    return so


_SOURCES: dict = {}


def source_recording(src):
    """A granular source patch played once (src.note for src.hold_s, recorded for src.seconds) and scaled to peak
    1, as a sample at the engine rate. Cached per source. Rust: engine.rs, source_recording."""
    key = (SR, src.model_dump_json())
    if key not in _SOURCES:
        from types import SimpleNamespace
        y = render(src.patch, [Note(note=src.note, start=0.0, dur=src.hold_s, vel=src.vel)])
        n = int(src.seconds * SR)
        y = np.asarray(y[:, :n], dtype=np.float32)
        y = np.pad(y, ((0, 0), (0, n - y.shape[1])))
        pk = float(np.abs(y).max())
        if pk > 0:
            y = (y * np.float32(1.0 / pk)).astype(np.float32)
        if len(_SOURCES) > 16:
            _SOURCES.clear()
        _SOURCES[key] = SimpleNamespace(data=y.astype(np.float64), sr=float(SR))
    return _SOURCES[key]


def granular_wave(osc: GranularOsc, n: int, segs: list, ords, seed: int, oi: int, key_pitch, note_pitch, pos,
                  dens, gsize, pan, frames_for, live=None) -> np.ndarray:
    """A grain cloud for one voice, stereo (2, n). A grain starts at the first held sample at or after the
    scheduled time; its pitch, table position, pan and phase are drawn from hash_uniform(seed, TAG_GRAIN + oi, note
    ordinal, 8 * grain + j) and fixed for its life. frames_for(table note) gives the band-limited table.
    Rust: engine.rs, OscKind::Granular."""
    held = np.zeros(n, dtype=bool)
    for s0, s1 in segs:
        held[s0:min(s1, n)] = True
    hidx = np.flatnonzero(held)
    out = np.zeros((2, n))
    rise = max(0.02, 0.5 * (1 - osc.shape))
    if live is not None:
        lv, start = live
        x_in, C, frozen = lv["input"], live_capacity(osc.input_seconds), lv["frozen"][oi]
        V = live_valid(C)
    smp, root = None, osc.sample_root
    if osc.sample:
        from . import samples
        smp = samples.load(osc.sample)
    elif osc.source is not None:
        smp, root = source_recording(osc.source), osc.source.note
    ends: list = []
    nxt, g = 0, 0
    tag = TAG_GRAIN + oi
    while True:
        j = np.searchsorted(hidx, nxt)
        if j >= len(hidx):
            break
        s = int(hidx[j])
        u = hash_uniform(seed, tag, int(ords[s]), np.arange(8 * g, 8 * g + 6, dtype=np.int64)).tolist()
        g += 1
        d = min(max(osc.density_hz * float(dens[s]), 0.5), 2000.0)
        nxt = s + max(1, _round(SR / d * (1 + osc.jitter * u[0])))
        L = min(max(_round(osc.grain_ms / 1000 * float(gsize[s]) * SR), 16), SR)
        ends = [e for e in ends if e > s]
        if len(ends) >= MAX_GRAINS:
            continue
        ends.append(s + L)
        so = _grain_snap(osc.pitch_spread * u[1], osc.pitch_snap)
        f = float(midi_to_hz(float(key_pitch[s]) + so))
        tk = min(max(math.ceil(float(note_pitch[s]) + so - 1e-6), 0), 127)
        gpos = min(max(float(pos[s]) + osc.position_spread * u[2], 0.0), 1.0)
        gl, gr = _pan_gains(float(pan[s]) + osc.pan_spread * u[3])
        gain = GRAIN_GAIN / math.sqrt(min(max(1.0, d * L / SR), MAX_GRAINS))  # the overlap that can sound
        m = min(L, n - s)
        k = np.arange(m)
        x = (k + 0.5) / L
        w = np.where(x < rise, 0.5 - 0.5 * np.cos(np.pi * x / rise), 0.5 + 0.5 * np.cos(np.pi * (x - rise) / (1 - rise)))
        if live is not None:
            # the live input: D samples back from the newest frame written (w), at the note's pitch over sample_root,
            # kept clear of the write head (and of audio about to be overwritten). Rust: engine.rs, LiveRing.
            S = s + start
            inc = 2.0 ** ((float(key_pitch[s]) + so - osc.sample_root) / 12)
            dmin = inc * L + 4 if frozen else max(4.0, (inc - 1) * L + 4)
            D = min(max(gpos * C, dmin), float(C))
            w_s = 0 if frozen else S + 1
            mp = (w_s - D) + inc * k
            w_t = np.zeros(m, dtype=np.int64) if frozen else S + k + 1
            for c in range(2):
                v = read_live(x_in[c], mp, w_t, V) * w * gain
                out[c, s:s + m] += v * (gl if c == 0 else gr)
            continue
        if smp is not None:
            # a sample: the grain reads from gpos of its length, at the note's pitch over sample_root
            sf = smp.data.shape[1]
            inc = 2.0 ** ((float(key_pitch[s]) + so - root) / 12) * (smp.sr / SR)
            mp = gpos * (sf - 1) + inc * k
            vs = [read_sample(smp.data[c], mp) * w * gain for c in range(smp.data.shape[0])]
            out[0, s:s + m] += vs[0] * gl
            out[1, s:s + m] += vs[-1] * gr
            continue
        ph = ((u[4] + 1) / 2 + (f / SR) * k) % 1.0
        v = tables.lookup(frames_for(tk), ph, gpos) * w * gain
        out[0, s:s + m] += v * gl
        out[1, s:s + m] += v * gr
    return out
PHYS_GRID = 16
"""Physical models follow modulation (pitch, brightness, decay, position) every 16 voice samples."""
PHYS_BUF = 8192  # string delay line (power of two): down to ~12 Hz at 96 kHz
STRING_DC_MAX = 0.999999
"""The string loop's gain at DC stays below this (stability) even when a dull string should ring long."""
STRING_RING4 = (0.07, 0.98)
"""brightness 0..1: the 4th harmonic rings 7%..98% as long as the fundamental (log scale), at every pitch. Long rings
reach their dullest (the loop must stay stable) before 0: add a lowpass after the oscillator for duller."""


STIFF_M = 32
"""Stiff strings: at most this many first-order allpass stages in the loop (Python and Rust). With 4, solved at
~1.5 kHz, a piano's partials above it fell flat of the stretch (C4: the 20th -59 cents, the 30th -167), an
out-of-tune cluster up top heard as an irritating high noise (by ear, 2026-12-10: 32 stages solved at 3 kHz were
preferred and the noise "barely audible"). 32 at 3 kHz keep C4 within 2 cents to 5 kHz and C5 to 10 kHz; the bass
is still flat up top (C2 ~100 cents by 5 kHz: first-order stages can't follow it)."""
STIFF_REF_HZ = 3000.0
"""The partial nearest this frequency is tuned exactly (2nd to STIFF_REF_MAX-th)."""
STIFF_REF_MAX = 20
"""In the bass, a higher reference pulls the low partials sharp (A1 tuned at its 40th: the 6th +12 cents; at its
20th: within 2.2 cents to the 8th, in tune to 2 kHz; its weaker partials above stay flat)."""
STIFF_LOOP_SHARE = 0.5
"""The stages may take at most this share of the loop's delay at the fundamental; high notes get fewer (halved
until they fit: C6's loop is ~46 samples, 32 stages would delay it ~47)."""
STIFF_B = 0.0016
"""Inharmonicity B at C4 for stiffness 1 (scaled by stiffness^2; like a piano's, lowest around C3 and rising into
the treble and the wound bass): f_n = n f0 sqrt(1 + B n^2)."""
STIFF_EXP, STIFF_BASS = 1.0, 0.25
"""B's shape over the keyboard: (f / C4)^STIFF_EXP + STIFF_BASS (C2 / f)^2 (the wound bass strings)."""


def _ap1_delay(a: float, w: float) -> float:
    """Phase delay (samples) of the allpass (a + z^-1) / (1 + a z^-1) at w."""
    num = math.atan2(-math.sin(w), a + math.cos(w))
    den = math.atan2(-a * math.sin(w), 1 + a * math.cos(w))
    return -(num - den) / w


def stiff_coeff(f: float, stiffness: float) -> tuple[float, int]:
    """(coefficient, stages) of the allpass chain that stretches the overtones like a stiff string; (0, 0) = none.
    Solved at one reference partial (near STIFF_REF_HZ) by bisection, with STIFF_M stages halved until they fit
    the loop; the loop is retuned for the stages' delay at f."""
    if stiffness <= 0:
        return 0.0, 0
    B = min(STIFF_B * stiffness * stiffness * ((f / 261.63) ** STIFF_EXP + STIFF_BASS * (65.4 / f) ** 2), 0.05)
    nr = max(2, min(STIFF_REF_MAX, int(STIFF_REF_HZ / f + 0.5)))
    while nr > 2 and nr * f * math.sqrt((1 + B * nr * nr) / (1 + B)) >= 0.45 * SR:
        nr -= 1
    if nr * f * math.sqrt((1 + B * nr * nr) / (1 + B)) >= 0.45 * SR:
        return 0.0, 0
    w1 = TAU * f / SR
    wn = TAU * nr * f * math.sqrt((1 + B * nr * nr) / (1 + B)) / SR
    want = SR / f * (math.sqrt((1 + B) / (1 + B * nr * nr)) - 1)  # the loop is this much shorter at partial nr
    m = STIFF_M
    while True:
        lo, hi = -0.99, 0.0
        for _ in range(40):
            a = 0.5 * (lo + hi)
            if m * (_ap1_delay(a, wn) - _ap1_delay(a, w1)) < want:
                lo = a
            else:
                hi = a
        a = 0.5 * (lo + hi)
        if m == 1 or m * _ap1_delay(a, w1) <= STIFF_LOOP_SHARE * SR / f:
            return a, m
        m //= 2


def string_coeffs(f: float, ring_s: float, bright: float, extra: float = 0.0) -> tuple:
    """Loop coefficients for a string at f Hz: (N, c, b, p). The loop is an N-sample delay, a first-order allpass
    fractional delay (coefficient c, lossless) and a one-pole loss filter b / (1 - p z^-1), solved so that the
    fundamental rings exactly ring_s and the 4th harmonic the brightness's share of it."""
    w = TAU * f / SR
    cw = math.cos(w)
    t = min(10 ** (-3 / (f * ring_s)), STRING_DC_MAX)
    A, B = t * t - STRING_DC_MAX ** 2, 2 * (STRING_DC_MAX ** 2 - t * t * cw)
    p_cap = (B - math.sqrt(max(B * B - 4 * A * A, 0.0))) / (-2 * A)  # the largest p keeping the DC gain below 1
    lo, hi = STRING_RING4
    r = lo * (hi / lo) ** bright
    R2 = 10 ** (-6 / (f * ring_s) * (1 / r - 1))  # (loss-filter gain at 4w / gain at w) squared
    c4 = math.cos(min(4 * w, math.pi))
    M = (cw - R2 * c4) / (1 - R2)
    p = min(M - math.sqrt(M * M - 1) if M > 1 else p_cap, p_cap)
    b = t * math.sqrt(1 - 2 * p * cw + p * p)  # gain exactly t at the fundamental
    total = SR / f - math.atan2(p * math.sin(w), 1 - p * cw) / w - extra  # extra: other loop delay at f
    N = max(1, math.floor(total - 0.5))
    d = total - N
    c = (1 - d) / (1 + d)
    # the allpass's delay at w drifts from d at high notes: correct once with its exact phase delay
    pd = math.atan2((1 - c * c) * math.sin(w), 2 * c + (1 + c * c) * cw) / w
    d = min(max(d + (d - pd), 0.05), 1.95)
    return N, (1 - d) / (1 + d), b, p


BOW_GAIN = 2.0
EXC_GAIN = {("string", "pluck"): 3.0, ("string", "strike"): 2.0, ("string", "bow"): 6.0,
            ("modal", "pluck"): 6.0, ("modal", "strike"): 2.5, ("modal", "bow"): 1.5}
"""Exciter level per model and exciter, so the models sit near a saw at the same level_db."""
# modal materials: (frequency ratio, amplitude, ring-time multiplier) per mode
MODES = {
    "marimba": [(1.0, 1.0, 1.0), (3.99, 0.35, 0.35), (10.65, 0.12, 0.15)],
    "vibraphone": [(1.0, 1.0, 1.0), (4.0, 0.45, 0.6), (10.0, 0.18, 0.4)],
    "bar": [(1.0, 1.0, 1.0), (2.756, 0.6, 0.8), (5.404, 0.4, 0.6), (8.933, 0.25, 0.45)],
    "bell": [(0.5, 0.6, 1.6), (1.0, 1.0, 1.0), (1.2, 0.7, 0.8), (1.5, 0.5, 0.7), (2.0, 0.8, 0.6), (2.5, 0.4, 0.45),
             (3.0, 0.3, 0.35), (4.0, 0.2, 0.3)],
    "glass": [(1.0, 1.0, 1.0), (2.32, 0.5, 0.85), (4.25, 0.3, 0.7), (6.63, 0.2, 0.55)],
    "membrane": [(1.0, 1.0, 1.0), (1.594, 0.7, 0.7), (2.136, 0.55, 0.55), (2.296, 0.5, 0.5), (2.653, 0.4, 0.45),
                 (2.918, 0.35, 0.4), (3.156, 0.3, 0.35), (3.501, 0.25, 0.3)],
    "plate": [(1.0, 1.0, 1.0), (1.58, 0.8, 0.9), (2.31, 0.7, 0.8), (2.93, 0.6, 0.7), (3.65, 0.5, 0.6), (4.31, 0.45, 0.5),
              (5.01, 0.4, 0.45), (5.63, 0.35, 0.4)],
}


# instrument bodies: (frequency Hz, Q, gain) per resonance; the last, broad one keeps the presence
BODIES = {
    "guitar": [(100, 10, 1.0), (205, 14, 0.9), (400, 10, 0.55), (580, 10, 0.4), (950, 6, 0.35), (2200, 1.5, 0.35)],
    "violin": [(275, 14, 0.8), (460, 16, 1.0), (540, 16, 0.9), (1000, 4, 0.4), (2500, 1.5, 0.6)],
    "cello": [(100, 12, 0.8), (175, 14, 1.0), (220, 14, 0.9), (450, 6, 0.4), (1200, 1.5, 0.4)],
    "zither": [(150, 10, 0.9), (290, 12, 0.8), (470, 10, 0.6), (760, 8, 0.45), (2000, 1.5, 0.35)],
    "box": [(180, 8, 1.0), (360, 8, 0.7), (720, 6, 0.5), (1400, 3, 0.35)],
    "soundboard": [(95, 4, 0.7), (190, 5, 0.8), (340, 5, 0.7), (600, 4, 0.55), (1100, 2.5, 0.45), (2600, 1.2, 0.3)],
}
BODY_GAIN = 2.0
"""The body's output level (its resonances pass only parts of the spectrum)."""


FRICTION_V = 0.2
"""Bow speed while the key is held (string velocity units)."""
FRICTION_T = 0.15
"""The bow speeds up and slows down with this time constant (s): the start and stop of a stroke."""
FRICTION_GAIN = 1.5


def _bow_speed(n: int, segs: list, bite: dict | None = None) -> tuple:
    """The bow's speed per sample: FRICTION_V while a key is held, slewing with FRICTION_T. bite: {key-down: the share
    of its speed the bow has at once}. Also {key-down: the speed that added}."""
    downs = {s0 for s0, _ in segs if s0 < n}
    added = {}
    held = np.zeros(n, dtype=bool)
    for s0, s1 in segs:
        held[s0:min(s1, n)] = True
    k = 1 - math.exp(-1 / (FRICTION_T * SR))
    v, out = 0.0, [0.0] * n
    for i, h in enumerate(held.tolist()):
        if bite and i in downs and bite[i] * FRICTION_V > v:
            added[i] = bite[i] * FRICTION_V - v
            v = bite[i] * FRICTION_V
        v += ((FRICTION_V if h else 0.0) - v) * k
        out[i] = v if (h or v > 1e-4) else -1.0  # -1 = the bow is lifted
    return out, added


def friction_string(osc: PhysicalOsc, fq: list, br: list, dm: list, ps: list, segs: list,
                    ords=None, seed: int = 0, oi: int = 0, hd=None, vel=None) -> np.ndarray:
    """A bowed string (stick-slip): the string is split at the bow; each sample the bow grips or slides by the
    friction curve of the speed difference. Rust: engine.rs, the `friction` branch."""
    n = len(fq)
    # tongue: a bowed string builds up over many periods, where a player has it swinging within a few. It starts with a
    # share (tongue x velocity) of the steady motion already on it: Helmholtz's corner, a sawtooth of height speed / 2 beta
    vl = np.ones(n) if vel is None else np.asarray(vel, dtype=np.float64)
    bow, added = _bow_speed(n, segs, {s0: osc.tongue * float(vl[s0]) for s0, _ in segs if s0 < n} if osc.tongue else None)
    if osc.bow_noise and ords is not None:  # rosin and hair: the speed jitters by this fraction, every sample
        o = np.asarray(ords, dtype=np.int64)
        jit = np.ones(n)
        for u in np.unique(o):  # per note: hash_uniform(seed, tag, note ordinal, voice sample)
            m = o == u
            jit[m] = 1 + osc.bow_noise * hash_uniform(seed, TAG_PHYS + oi, int(u), np.nonzero(m)[0])
        jit = jit.tolist()
        bow = [v * j if v >= 0 else v for v, j in zip(bow, jit)]
    half = PHYS_BUF // 2
    mask = half - 1
    nbuf, bbuf = [0.0] * half, [0.0] * half
    ap = lp = 0.0
    if hd is None:
        hd = [osc.hardness] * n
    out = [0.0] * n
    key = None
    for i in range(n):
        k = (fq[i], br[i], dm[i], ps[i]) if i % PHYS_GRID == 0 else key
        if k != key:
            key = k
            N, c, b, p = string_coeffs(fq[i], osc.decay_s * dm[i], br[i])
            beta = min(max(ps[i], 0.02), 0.5)
            nb = min(max(1, _round(N * beta)), mask)
            nn = min(max(1, N - nb), mask)
        if i in added:
            N2 = nb + nn
            A = added[i] * N2 / (2 * nb)
            for a in range(1, N2 + 1):
                nbuf[(i - a) & mask] += A * (2 * (a % N2) / N2 - 1)
                bbuf[(i - a) & mask] -= A * (2 * ((a - nb) % N2) / N2 - 1)
        x0 = bbuf[(i - nb) & mask]  # (before the first samples arrive the line is empty, or holds the start above)
        x1 = bbuf[(i - nb - 1) & mask]
        ap = c * x0 + x1 - c * ap
        lp = b * ap + p * lp
        bridge = -lp
        nut = -nbuf[(i - nn) & mask]
        v = bow[i]
        if v < 0:
            new = 0.0
        else:
            dv = v - (bridge + nut)
            new = dv * min(1.0, (abs(dv * (5 - 4 * hd[i])) + 0.75) ** -4)  # bow pressure: hardness
        nbuf[i & mask] = bridge + new
        bbuf[i & mask] = nut + new
        out[i] = lp * FRICTION_GAIN
    out = np.asarray(out)
    if osc.excitation and any(e.vel is not None or e.onset for e in osc.excitation):
        out = tube_excite(out, fq, segs, np.ones(n) if vel is None else vel, osc.excitation)
    elif osc.excitation:
        out = friction_excite(out, fq, segs, osc.excitation)
    return out


def friction_excite(x: np.ndarray, fq: list, segs: list, table: list) -> np.ndarray:
    """A bowed string's sound through its key's excitation filter: the key (12-TET, rounded) taken at each key-down,
    the filter switched there (its history runs on). Rust: the friction branch, after the string."""
    starts = sorted({s0 for s0, _ in segs if s0 < len(x)})
    if not starts:
        return x
    y = np.zeros_like(x)
    firs = {}
    bounds = starts[1:] + [len(x)]
    for k, (a, b) in enumerate(zip([0] + starts[1:], bounds)):
        s0 = starts[k]
        q = min(127, max(0, _round(69 + 12 * math.log2(fq[s0] / 440))))
        if q not in firs:
            firs[q] = excitation_fir(table, q, FRICTION_EXC_TAPS)
        h = firs[q]
        lo = max(0, a - len(h) + 1)
        y[a:b] = np.convolve(x[lo:b], h)[a - lo:b - lo]
    return y


HAMMER_P = 3.59
"""The hammer's constants (HAMMER_*, BRIDGE_COUPLING, STRING_WEIGHT) were fitted to recorded grand-piano notes
(Salamander, C2/C4/C6 soft and loud) with tools/fit, then chosen by ear.
Felt: force = K x compression^HAMMER_P (stiffer the harder it is squeezed: louder = shorter contact = brighter)."""
HAMMER_MASS = 0.22
"""Hammer mass in string periods at middle C (wave impedance 1 per sample), x sqrt(f / 261.63): the treble's light
strings meet relatively heavier hammers."""
HAMMER_T = 0.0008
"""At middle C, a felt this stiff would hold a linear contact this long (s) at hammer speed 1; x (f/261.63)^-0.4."""
HAMMER_V = (0.25, 2.0)
"""Hammer speed at hardness 0 and 1 (exponential between): the felt's nonlinearity makes faster = shorter = brighter."""
HAMMER_GAIN = 8.0
HAMMER_KNOCK = 0.0
"""The hammer's blow also reaches the soundboard directly: this much of the contact force joins the output."""
BOARD_GAIN, BOARD_RING = 0.0, 1.0
THUMP_GAIN, THUMP_RING = 0.002, 0.5
"""A hammered string's `thump` (0..1) sets the soundboard modes' level to thump x THUMP_GAIN, ringing THUMP_RING x their
ring times (ear-tested on the Salamander grand: thump 0.5 filled the energy between the partials under 1.5 kHz at the
strike; a direct knock on top was masked by the attack)."""
"""The soundboard's own modes, rung by the hammer's force (the low boom that blooms under a piano note and the
energy between its partials): their level, and a multiplier on their ring times."""
BOARD_MODES = [(55 * 2 ** (i / 3) * (1 + 0.07 * math.sin(2.3 * i)), (55 / (55 * 2 ** (i / 3))) ** 0.5) for i in range(16)]
"""(Hz, amplitude) of the soundboard modes, 55 Hz-2 kHz, a little irregular; they ring 1.5 s x (55 / f)^0.6."""


def board_coeffs(ring_mul: float) -> list:
    """(2 r cos w, r^2, amplitude x sin w) per soundboard mode."""
    out = []
    for f, a in BOARD_MODES:
        w = TAU * f / SR
        r = 10 ** (-3 / (1.5 * (55 / f) ** 0.6 * ring_mul * SR))
        out.append((2 * r * math.cos(w), r * r, a * math.sin(w)))
    return out
"""Output level per unit of hammer speed: near the pluck exciter's loudness at level_db 0."""
BRIDGE_COUPLING = 0.0036
"""Strings of one key share the bridge: their in-phase motion loses this much more per pass (it drives the
soundboard), so it dies first and the strings' drift apart rings on: the piano's two-stage decay."""
STRING_WEIGHT = (1.0, 0.89, 0.65)
STRING_DETUNE_MAX = 20.0
"""A hammered key's strings are detuned at most this much (cents) with modulation (`oscN.detune`, read at key-down:
e.g. key -> detune for less beating in the bass, where it sounds like a slow flanger)."""
"""How strongly each of a key's strings reaches the bridge: never equal on a real piano, so their beating dips
instead of cancelling (three equal strings 1.5 cents apart go silent every few seconds)."""


EXC_TAPS = 1024
"""A hammer's excitation filter at 48 kHz (scaled with the sample rate): minimum phase, it runs for this long after
each blow. Offline, 512 and 2048 taps sounded the same on G1-C3 (2048 matched the recorded partial pattern a
little closer in the bass)."""


FRICTION_EXC_TAPS = 256
"""A friction bow's excitation filter at 48 kHz (scaled with the sample rate): its curves are smooth (each key's
trend over its harmonics), so a short filter resolves them (~190 Hz: the harmonics of the violin's lowest note)."""


def excitation_fir(table: list, q: int, taps48: int = EXC_TAPS) -> np.ndarray:
    """The minimum-phase filter that gives key q's partials the table's levels: the dB curves of the listed keys
    around q blended linearly by key (the nearest beyond them), read at each bin's ratio to q's 12-TET pitch, flat
    beyond the ends; real-cepstrum folding, cut to EXC_TAPS with a half-Hann taper."""
    taps = max(16, _round(taps48 * SR / 48000))
    nfft = 1 << math.ceil(math.log2(8 * taps))
    r = np.arange(nfft // 2 + 1) * (SR / nfft) / (440 * 2 ** ((q - 69) / 12))

    def curve(e):
        pts = np.asarray(e.points, float)
        return np.interp(r, pts[:, 0], pts[:, 1])
    keys = [e.key for e in table]
    if q <= keys[0]:
        db = curve(table[0])
    elif q >= keys[-1]:
        db = curve(table[-1])
    else:
        i = max(j for j in range(len(keys)) if keys[j] <= q)
        t = (q - keys[i]) / (keys[i + 1] - keys[i])
        db = (1 - t) * curve(table[i]) + t * curve(table[i + 1])
    c = np.fft.irfft(db * (math.log(10) / 20), nfft)
    c[1:nfft // 2] *= 2
    c[nfft // 2 + 1:] = 0
    h = np.fft.irfft(np.exp(np.fft.rfft(c)), nfft)[:taps]
    return h * (0.5 - 0.5 * np.cos(TAU * np.arange(taps, 2 * taps) / (2 * taps - 1)))


def hammer_string(osc: PhysicalOsc, fq: list, br: list, dm: list, ps: list, segs: list, hd: list,
                  seg_st: dict | None = None, seg_det: dict | None = None) -> np.ndarray:
    """Hammered stiff strings: each of the key's `strings` (detuned by string_detune_cents) is split at the hammer.
    Each key-down launches one felt hammer at all of them; each pushes it back by K/strings x compression^HAMMER_P
    until it bounces off. Level is normalized by the hammer speed (velocity sets the level elsewhere); hardness =
    a faster hammer, which the felt's nonlinearity makes brighter."""
    n = len(fq)
    S = osc.strings
    def ratios(cents):
        return [1.0] if S == 1 else [2 ** (cents * (2 * j / (S - 1) - 1) / 2 / 1200) for j in range(S)]
    rat = ratios(osc.string_detune_cents)
    dt = None  # the detune set at the last key-down
    wt = STRING_WEIGHT[:S]
    wnorm = 1 / math.sqrt(sum(w * w for w in wt))  # the strings share the hammer's energy
    half = PHYS_BUF // 2
    mask = half - 1
    nbuf = [[0.0] * half for _ in range(S)]
    bbuf = [[0.0] * half for _ in range(S)]
    ap, lp, ys = [0.0] * S, [0.0] * S, [0.0] * S
    sx = [[0.0] * STIFF_M for _ in range(S)]
    sy = [[0.0] * STIFF_M for _ in range(S)]
    nx = [[0.0] * STIFF_M for _ in range(S)]
    ny = [[0.0] * STIFF_M for _ in range(S)]
    co = [None] * S
    # commuted excitation: the blow (all strings' force) through key's filter, shared by the strings
    exc = osc.excitation
    if exc:
        ET = max(16, _round(EXC_TAPS * SR / 48000))
        ebuf = np.zeros(2 * ET)
        ew, eleft, eh = 0, 0, None
        efirs = {}
    out = [0.0] * n
    starts = {s0 for s0, _ in segs if s0 < n}
    key = sq = None
    sa, sm = 0.0, 0
    xh = vh = 0.0
    m = kk = 0.0
    gain = 0.0
    active = False
    cpl = BRIDGE_COUPLING if S > 1 else 0.0
    board_gain = osc.thump * THUMP_GAIN if osc.thump else BOARD_GAIN
    bco = board_coeffs(THUMP_RING if osc.thump else BOARD_RING) if board_gain else []
    by1, by2 = [0.0] * len(bco), [0.0] * len(bco)
    if seg_st is None:
        seg_st = {s0: osc.stiffness for s0 in starts}
    st = sst = None  # stiffness set at the last key-down, and the one sa was solved for
    for i in range(n):
        if i in seg_st and seg_st[i] != st:
            st = seg_st[i]
            key = None  # re-solve at the next grid point
        if seg_det is not None and i in seg_det and seg_det[i] != dt:
            dt = seg_det[i]
            rat = ratios(dt)
            key = None
        k = (fq[i], br[i], dm[i], ps[i]) if i % PHYS_GRID == 0 else key
        if k != key:
            key = k
            q = _round(192 * math.log2(fq[i] / 440))
            if q != sq or st != sst:
                sq, sst = q, st
                sa, sm = stiff_coeff(440 * 2 ** (q / 192), st)
            for j in range(S):
                f = fq[i] * rat[j]
                extra = sm * _ap1_delay(sa, TAU * f / SR) if sa else 0.0
                N, c, b, p = string_coeffs(f, osc.decay_s * dm[i], br[i], extra)
                beta = min(max(ps[i], 0.02), 0.5)
                if sa:
                    # the stiffness stages are spread along the string: the hammer-to-bridge part holds its share of
                    # them (the rest sit on the nut side), so the strike position counts their delay
                    mb = _round(beta * sm)
                    d1 = _ap1_delay(sa, TAU * f / SR)
                    nb = min(max(1, _round(beta * (N + extra) - mb * d1)), mask)
                else:
                    mb = sm
                    nb = min(max(1, _round(N * beta)), mask)
                nn = min(max(1, N - nb), mask)
                co[j] = (c, b, p, nb, nn, mb)
        if i in starts:
            h = hd[i]
            rel = fq[i] / 261.63
            m = HAMMER_MASS * math.sqrt(rel) * SR / fq[i]
            t = HAMMER_T * rel ** -0.4
            v0 = HAMMER_V[0] * (HAMMER_V[1] / HAMMER_V[0]) ** h
            # the felt: a linear spring with that contact time (T = pi sqrt(m/K)) at speed 1, bent into the power
            # law around the compression it reaches there (sqrt(m/K)); shared by the strings
            k_lin = m * (math.pi / (t * SR)) ** 2
            kk = k_lin * math.sqrt(m / k_lin) ** (1 - HAMMER_P) / S
            xh, vh, active = sum(ys) / S, v0, True
            gain = HAMMER_GAIN / v0
            if exc:
                qk = _round(69 + 12 * math.log2(fq[i] / 440))
                if qk not in efirs:
                    efirs[qk] = excitation_fir(exc, qk)[::-1].copy()
                eh = efirs[qk]
        # each string's wave arriving at the bridge end (stiffness in that path)
        ybr = [0.0] * S
        for j in range(S):
            c, b, p, nb, nn, mb = co[j]
            bb = bbuf[j]
            x0 = bb[(i - nb) & mask] if i >= nb else 0.0
            x1 = bb[(i - nb - 1) & mask] if i > nb else 0.0
            ap[j] = c * x0 + x1 - c * ap[j]
            lp[j] = b * ap[j] + p * lp[j]
            y = lp[j]
            if sa:
                xs, yy = sx[j], sy[j]
                for mm in range(mb):
                    o = sa * y + xs[mm] - sa * yy[mm]
                    xs[mm], yy[mm] = y, o
                    y = o
            ybr[j] = y
        mean = sum(ybr) / S
        ftot = 0.0
        fj = [0.0] * S
        if active:
            for j in range(S):
                comp = xh - ys[j]
                if comp > 0:
                    fj[j] = kk * comp ** HAMMER_P
                    ftot += fj[j]
        fin = fj  # what goes into the strings' waves (the hammer's contact feels its own blow, fj)
        if exc:
            if ftot > 0:
                eleft = ET
            if eleft:
                ebuf[ew] = ebuf[ew + ET] = ftot
                fe = float(np.dot(eh, ebuf[ew + 1:ew + ET + 1])) / S
                ew = (ew + 1) % ET
                eleft -= 1
                fin = [fe] * S
        for j in range(S):
            c, b, p, nb, nn, mb = co[j]
            bridge = -(ybr[j] - cpl * mean)
            nut = -nbuf[j][(i - nn) & mask] if i >= nn else 0.0
            if sa and mb < sm:
                xs, yy = nx[j], ny[j]
                for mm in range(sm - mb):
                    o = sa * nut + xs[mm] - sa * yy[mm]
                    xs[mm], yy[mm] = nut, o
                    nut = o
            f = fin[j] / 2  # into each direction
            ys[j] += bridge + nut + fj[j]
            nbuf[j][i & mask] = bridge + f
            bbuf[j][i & mask] = nut + f
        if active:
            vh -= ftot / m
            xh += vh
        board = 0.0
        for mi, (c1, c2, gk) in enumerate(bco):
            yb = c1 * by1[mi] - c2 * by2[mi] + gk * ftot
            by2[mi], by1[mi] = by1[mi], yb
            board += yb
        out[i] = (sum(w * v for w, v in zip(wt, lp)) * wnorm + HAMMER_KNOCK * ftot + board_gain * board) * gain
    return np.asarray(out)


TUBE_AIR_HZ = 2500.0
"""Breath noise is lowpassed here: unfiltered, it hisses at 12-24 kHz while the tube starts."""
TUBE_T = 0.02
"""Breath pressure rises and falls with this time constant (s)."""


def _breath(n: int, segs: list, target: list, noise: float, ords, seed: int, oi: int, tongue: float = 0.0) -> list:
    """Breath pressure per sample: `target[i]` while a key is held (slewing with TUBE_T), with hash-noise air.
    tongue: how far the pressure has already built up behind the tongue at the key-down (0..1)."""
    downs = {s0 for s0, _ in segs if s0 < n} if tongue else set()
    held = np.zeros(n, dtype=bool)
    for s0, s1 in segs:
        held[s0:min(s1, n)] = True
    k = 1 - math.exp(-1 / (TUBE_T * SR))
    o = np.asarray(ords, dtype=np.int64)
    air = np.zeros(n)
    for u in np.unique(o):
        m = o == u
        air[m] = hash_uniform(seed, TAG_PHYS + oi, int(u), np.nonzero(m)[0])
    ka = 1 - math.exp(-TAU * TUBE_AIR_HZ / SR)
    v, a1, a2, out = 0.0, 0.0, 0.0, [0.0] * n
    for i, (h, a, tg) in enumerate(zip(held.tolist(), air.tolist(), target)):
        if i in downs:
            v = max(v, tongue * tg)
        v += ((tg if h else 0.0) - v) * k
        a1 += (a - a1) * ka  # breath noise is soft: two one-pole lowpasses (x2 keeps its level)
        a2 += (a1 - a2) * ka
        out[i] = v * (1 + noise * 2 * a2)
    return out


def _frac_delay(total: float) -> tuple:
    """A delay of `total` samples as an integer part and a first-order allpass (coefficient c)."""
    N = max(1, math.floor(total - 0.5))
    d = total - N
    return N, (1 - d) / (1 + d)


TUBE_DC_HZ = 38.2
"""DC blockers in the tube loops cut below this."""
TUBE_OFFSET = {"reed": (0.0, 0.0), "jet": (-1.78, 0.0096), "lips": (0.0, 0.0)}
"""Residual loop delay each tube's nonlinear exciter adds (samples at 48 kHz + fraction of the bore), measured."""
LIPS_BORE = (2.5533, -0.0189)
"""Lips: the bore is this many periods long (+ per octave): its upper modes sit around the note and the lips,
resonating at the note, lock it there (measured, in tune within a few cents at any breath)."""
BELL_HZ, BELL_DRY, LIPS_GAIN = 2000.0, 0.1, 7.0
"""Lips: the bell radiates through a one-pole highpass (plus a little of the bore), so the low harmonics come out
weaker and harmonics 3-6 carry the sound; LIPS_GAIN brings it to a saw's level."""
REED_EVEN = 0.6
"""Reed: a small square term in the radiated sound, for the clarinet's faint even harmonics."""
TUBE_PULL = {"reed": (0.0,), "jet": (85.83, -154.88, -21.56), "lips": (0.0,)}
"""Cents the exciter pulls the pitch, as a polynomial in position (measured): the bore is retuned to cancel it."""
LIP_K, LIP_REST, LIP_BW = 30.0, 0.3, 76.4
"""Lips: valve gain, resting opening, resonator bandwidth in Hz (a bandpass at the note: steady pressure doesn't
move the lips)."""


def _phase_delay_onepole(a: float, w: float) -> float:
    """Phase delay (samples) of y = (1-a) x + a y at w."""
    return math.atan2(a * math.sin(w), 1 - a * math.cos(w)) / w


def _phase_delay_dcblock(R: float, w: float) -> float:
    """Phase delay (samples) of y = x - x1 + R y1 at w (negative: a DC blocker leads)."""
    num = math.atan2(math.sin(w), 1 - math.cos(w))
    den = math.atan2(R * math.sin(w), 1 - R * math.cos(w))
    return -(num - den) / w


def tube_wave(osc: PhysicalOsc, fq: list, br: list, ps: list, segs: list, ords, seed: int, oi: int,
              hd: list) -> np.ndarray:
    """Blown tubes. reed: a clarinet bore (closed end: inverting reflection, half-period loop) with a reed valve
    (after STK's clarinet); jet: a flute bore 1.5 periods long plus a jet delay through a cubic jet (after STK's
    flute); lips: a brass bore ~2.6 periods long, reflecting without inversion, driven by a lip valve whose
    resonator is a bandpass at the note and that rests slightly open; the sound leaves through a bell (highpass).
    Rust: engine.rs, the tube branch."""
    n = len(fq)
    ex = osc.exciter
    # breath pressure per sample (hardness, modulatable). The reed sounds in a band: a stiffer reed (position)
    # needs more breath, so its pressure is relative
    if ex == "reed":
        target = [0.5 + 0.36 * p + 0.2 * (h - 0.5) for p, h in zip(ps, hd)]
    elif ex == "jet":
        target = [0.9 + 0.4 * h for h in hd]
    else:
        target = [0.6 + 0.8 * h for h in hd]
    bp = _breath(n, segs, target, osc.breath_noise * {"reed": 0.2, "jet": 0.15, "lips": 0.1}[ex], ords, seed, oi,
                 osc.tongue)
    buf = [0.0] * PHYS_BUF
    jbuf = [0.0] * 2048
    mask = PHYS_BUF - 1
    ap = lp = dc_x = dc_y = l1 = l2 = x1 = x2 = ox = oy = tone = tone2 = 0.0
    out = [0.0] * n
    kb = 1 / (1 + TAU * BELL_HZ / SR)
    dcr = math.exp(-TAU * TUBE_DC_HZ / SR)
    lr = math.exp(-math.pi * LIP_BW / SR)
    key = None
    for i in range(n):
        k = (fq[i], br[i], ps[i]) if i % PHYS_GRID == 0 else key
        if k != key:
            key = k
            f = fq[i]
            w = TAU * f / SR
            a = {"reed": math.exp(-TAU * 1200 * 2 ** (2.5 * br[i]) / SR), "jet": math.exp(-TAU * 470 * 2 ** (3.32 * br[i]) / SR), "lips": math.exp(-TAU * 4000 / SR)}[ex]  # bore loss cutoffs
            if ex == "lips":
                kt = 1 - math.exp(-TAU * 700 * 2 ** (4 * br[i]) / SR)  # brightness: a 2-pole tone lowpass, 0.7-11 kHz
            k0, k1 = TUBE_OFFSET[ex]
            pull = sum(cf * ps[i] ** e for e, cf in enumerate(TUBE_PULL[ex]))
            bore = {"reed": SR / (2 * f), "jet": 1.5 * SR / f,
                    "lips": (LIPS_BORE[0] + LIPS_BORE[1] * math.log2(f / 261.63)) * SR / f}[ex] * 2 ** (pull / 1200)
            pd = _phase_delay_onepole(a, w) + k0 * SR / 48000 + k1 * bore
            if ex == "reed":
                N, c = _frac_delay(min(bore - pd, PHYS_BUF - 4))
                slope = -0.5 + 0.24 * ps[i]
            elif ex == "jet":
                jl = min(2047, max(2, _round((0.25 + 0.15 * ps[i]) * 1.5 * SR / f)))  # beyond 0.4 the jet jumps modes
                # Rust keeps the jet in the upper half of the delay line: the bore gets the lower half
                N, c = _frac_delay(min(bore - pd - _phase_delay_dcblock(dcr, w), PHYS_BUF // 2 - 4))
            else:
                N, c = _frac_delay(min(bore - pd - _phase_delay_dcblock(dcr, w), PHYS_BUF - 4))
                la1, la2 = -2 * lr * math.cos(w), lr * lr
                lk = LIP_K * (0.75 + 1.25 * ps[i])  # position = buzz: how hard the lips snap shut
                lb0 = 0.5 - 0.5 * la2
        x0 = buf[(i - N) & mask] if i >= N else 0.0
        x1b = buf[(i - N - 1) & mask] if i > N else 0.0
        ap = c * x0 + x1b - c * ap
        lp = (1 - a) * ap + a * lp
        p = bp[i]
        if ex == "reed":
            diff = -0.95 * lp - p
            new = p + diff * min(1.0, max(-1.0, 0.7 + slope * diff))
            q = new + REED_EVEN * new * new
            oy = q - ox + dcr * oy  # the square term's DC goes
            ox = q
            s = oy
        elif ex == "jet":
            t = -lp
            dc_y = t - dc_x + dcr * dc_y
            dc_x = t
            jbuf[i & 2047] = p - 0.5 * dc_y
            jx = jbuf[(i - jl) & 2047] if i >= jl else 0.0
            new = min(1.0, max(-1.0, jx * (jx * jx - 1))) + 0.5 * dc_y
            s = 0.3 * new
        else:
            mouth = 0.3 * p
            bore_p = 0.85 * lp
            d = mouth - bore_p
            y = lb0 * (d - x2) - la1 * l1 - la2 * l2
            x2, x1 = x1, d
            l2, l1 = l1, y
            g = min(1.0, max(0.0, LIP_REST + lk * y)) ** 2
            v = g * mouth + (1 - g) * bore_p
            dc_y = v - dc_x + dcr * dc_y
            dc_x = v
            new = dc_y
            oy = kb * (oy + new - ox)  # the bell: a one-pole highpass
            ox = new
            tone += (LIPS_GAIN * (oy + BELL_DRY * new) - tone) * kt
            tone2 += (tone - tone2) * kt
            s = tone2
        buf[i & mask] = new
        out[i] = s
    return np.asarray(out)


ONSET_KNOTS = (0.0, 0.04, 0.1, 0.2, 0.35, 0.6)
"""Seconds after the key-down of a tube's excitation onset rows; the held curve from the last one on."""


def tube_firs(table: list, q: int, vel: float) -> list:
    """The filters key q runs through at velocity vel: one per ONSET_KNOTS (the last = the held sound), or only the
    held one when no entry has an onset. Between two velocity layers the filters themselves are blended, by the
    square of the way up (close to a blend in dB)."""
    layers: dict = {}
    for e in table:
        layers.setdefault(1.0 if e.vel is None else e.vel, []).append(e)
    vs = sorted(layers)
    knots = range(len(ONSET_KNOTS)) if any(e.onset for e in table) else [len(ONSET_KNOTS) - 1]

    def at(v, j):
        t = layers[v]
        if j < len(ONSET_KNOTS) - 1:
            t = [e.model_copy(update={"points": [(r, d + o) for (r, d), o in zip(e.points, e.onset[j])]})
                 if e.onset else e for e in t]
        return excitation_fir(t, q)
    lo = max((v for v in vs if v <= vel), default=vs[0])
    hi = min((v for v in vs if v >= vel), default=vs[-1])
    if lo == hi:
        return [at(lo, j) for j in knots]
    w = ((vel - lo) / (hi - lo)) ** 2
    return [(1 - w) * at(lo, j) + w * at(hi, j) for j in knots]


def tube_excite(x: np.ndarray, fq: list, segs: list, vel, table: list) -> np.ndarray:
    """A blown tube's or bowed string's sound through its key's excitation filters, crossfading through the note's start (as
    friction_excite otherwise). Rust: TubeExc::run."""
    starts = sorted({s0 for s0, _ in segs if s0 < len(x)})
    if not starts:
        return x
    y = np.zeros_like(x)
    vel = np.broadcast_to(np.asarray(vel, dtype=float), (len(x),))
    for k, (a, b) in enumerate(zip([0] + starts[1:], starts[1:] + [len(x)])):
        s0 = starts[k]
        q = min(127, max(0, _round(69 + 12 * math.log2(fq[s0] / 440))))
        hs = tube_firs(table, q, float(vel[s0]))
        lo = max(0, a - len(hs[0]) + 1)
        t = (np.arange(a, b) - s0) / SR
        for j, h in enumerate(hs):
            w = np.interp(t, ONSET_KNOTS, np.eye(len(hs))[j]) if len(hs) > 1 else np.ones(b - a)
            m = int(np.nonzero(w)[0][-1]) + 1 if w.any() else 0
            if m:
                y[a:a + m] += w[:m] * np.convolve(x[lo:a + m], h)[a - lo:a + m - lo]
    return y


def body_filter(osc: PhysicalOsc, x: np.ndarray) -> np.ndarray:
    """The instrument body: a parallel bank of resonant bandpasses (RBJ, 0 dB peak), blended with the bare sound."""
    if osc.body == "none" or osc.body_mix == 0:
        return x
    y = np.zeros_like(x)
    for f, q, g in BODIES[osc.body]:
        f = f / osc.body_size
        if f >= 0.45 * SR:
            continue
        w = TAU * f / SR
        alpha = math.sin(w) / (2 * q)
        a0 = 1 + alpha
        y += g * signal.lfilter([alpha / a0, 0.0, -alpha / a0], [1.0, -2 * math.cos(w) / a0, (1 - alpha) / a0], x)
    return (1 - osc.body_mix) * x + osc.body_mix * BODY_GAIN * y


def _exciter(osc: PhysicalOsc, n: int, segs: list, ords, seed: int, oi: int, freq, pos, hd) -> np.ndarray:
    """The excitation: at each key-down a noise burst (pluck) or mallet pulse (strike); or noise while held (bow).
    The hardness is read at key-down (velocity -> hardness = a hammer that hits brighter)."""
    exc = np.zeros(n)
    for s0, s1 in segs:
        if s0 >= n:
            continue
        hard = hd[s0]
        a = 0.9 * (1 - hard)  # exciter lowpass: soft = dull
        e1 = n if s1 is None else min(s1, n)
        f0 = float(freq[s0])
        ordn = int(ords[s0])
        if osc.exciter == "strike":
            T = max(2, _round(SR * (0.0005 + 0.004 * (1 - hard))))
            burst = np.sin(np.pi * (np.arange(T) + 0.5) / T)
            if osc.model == "modal":
                burst /= burst.sum()
        else:
            L = (e1 - s0) if osc.exciter == "bow" else (max(2, _round(SR / f0)) if osc.model == "string" else max(2, _round(SR * 0.003)))
            burst = hash_uniform(seed, TAG_PHYS + oi, ordn, np.arange(L))
            burst = signal.lfilter([1 - a], [1, -a], burst)
            if osc.model == "modal" and osc.exciter == "pluck":
                burst /= np.sqrt(L)
            elif osc.model == "modal":  # bowed resonators: steady level independent of their ring time
                burst *= math.sqrt(1 - 10 ** (-6 / (osc.decay_s * SR)))
            elif osc.exciter == "bow":
                burst *= BOW_GAIN * (1 - 10 ** (-3 / (f0 * osc.decay_s)))
        if osc.model == "string":
            # pick / hammer position: the reflection from the near end cancels the partials with a node there
            P = max(1, _round(min(float(pos[s0]), 1 - float(pos[s0])) * SR / f0))
            burst = burst - np.concatenate((np.zeros(P), burst[:-P]))[:len(burst)]
        m = min(len(burst), n - s0)
        exc[s0:s0 + m] += burst[:m]
    g = EXC_GAIN[(osc.model, osc.exciter)]
    if osc.model == "modal":
        g /= math.sqrt(sum(amp * amp for _, amp, _ in MODES[osc.material]))
    return exc * g


def physical_wave(osc: PhysicalOsc, freq, segs: list, ords, seed: int, oi: int, pos, bright, dmul,
                  hard=None, stiff=None, det=None, vel=None) -> np.ndarray:
    """One physical-model oscillator for one voice (Rust: engine.rs `Phys`). Per sample, as the plugin runs it.
    hard: hardness per sample (modulatable): the exciters read it at key-down; friction and tubes follow it.
    stiff: stiffness per sample (modulatable), read at each key-down.
    det: the hammered strings' detune per sample (cents, modulatable), read at each key-down.
    vel: the velocity per sample, read at each key-down by a tube's excitation."""
    n = len(freq)
    if hard is None:
        hard = np.full(n, osc.hardness)
    if stiff is None:
        stiff = np.full(n, osc.stiffness)
    seg_st = {s0: float(stiff[s0]) for s0, _ in segs if s0 < n}  # the stiffness each key-down sets
    seg_det = {s0: float(det[s0]) for s0, _ in segs if s0 < n} if det is not None else None
    fq, br, dm, ps, hd = (np.asarray(v, dtype=np.float64).tolist() for v in (freq, bright, dmul, pos, hard))
    if osc.exciter == "friction":
        return body_filter(osc, friction_string(osc, fq, br, dm, ps, segs, ords, seed, oi, hd, vel))
    if osc.exciter == "hammer":
        return body_filter(osc, hammer_string(osc, fq, br, dm, ps, segs, hd, seg_st, seg_det))
    if osc.model == "tube":
        out = tube_wave(osc, fq, br, ps, segs, ords, seed, oi, hd)
        if osc.excitation:
            out = tube_excite(out, fq, segs, np.ones(n) if vel is None else vel, osc.excitation)
        return body_filter(osc, out)
    exc = _exciter(osc, n, segs, ords, seed, oi, freq, pos, hd).tolist()
    out = [0.0] * n
    if osc.model == "string":
        buf = [0.0] * PHYS_BUF
        mask = PHYS_BUF - 1
        ap = lp = 0.0
        sx = [0.0] * STIFF_M  # stiffness allpasses: input and output of each stage
        sy = [0.0] * STIFF_M
        key = None
        sq = None  # the stiffness coefficient is solved on a 1/16-semitone grid (vibrato doesn't re-solve it)
        st = sst = None  # stiffness set at the last key-down, and the one sa was solved for
        for i in range(n):
            if i in seg_st and seg_st[i] != st:
                st = seg_st[i]
                key = None  # re-solve at the next grid point
            k = (fq[i], br[i], dm[i]) if i % PHYS_GRID == 0 else key
            if k != key:
                key = k
                q = _round(192 * math.log2(fq[i] / 440))
                if q != sq or st != sst:
                    sq, sst = q, st
                    sa, sm = stiff_coeff(440 * 2 ** (q / 192), st)
                extra = sm * _ap1_delay(sa, TAU * fq[i] / SR) if sa else 0.0
                N, c, b, p = string_coeffs(fq[i], osc.decay_s * dm[i], br[i], extra)
            x0 = buf[(i - N) & mask] if i >= N else 0.0
            x1 = buf[(i - N - 1) & mask] if i > N else 0.0
            ap = c * x0 + x1 - c * ap
            lp = b * ap + p * lp
            y = lp
            if sa:
                for m in range(sm):
                    o = sa * y + sx[m] - sa * sy[m]
                    sx[m], sy[m] = y, o
                    y = o
            s = exc[i] + y
            buf[i & mask] = s
            out[i] = s
        return body_filter(osc, np.asarray(out))
    modes = MODES[osc.material]
    nm = len(modes)
    y1, y2 = [0.0] * nm, [0.0] * nm
    key = None
    for i in range(n):
        k = (fq[i], br[i], dm[i], ps[i]) if i % PHYS_GRID == 0 else key
        if k != key:
            key = k
            co = []
            for mi, (ratio, amp, mult) in enumerate(modes):
                f = fq[i] * ratio
                if f >= 0.45 * SR:
                    co.append((0.0, 0.0, 0.0))
                    continue
                w = TAU * f / SR
                ring = osc.decay_s * dm[i] * mult / ratio ** (2 * (1 - br[i]))
                r = 10 ** (-3 / (ring * SR))
                weight = 0.25 + 0.75 * abs(math.sin(math.pi * (mi + 1) * ps[i]))
                co.append((2 * r * math.cos(w), r * r, amp * weight * math.sin(w)))
        x = exc[i]
        s = 0.0
        for mi in range(nm):
            c1, c2, gk = co[mi]
            y = c1 * y1[mi] - c2 * y2[mi] + gk * x
            y2[mi] = y1[mi]
            y1[mi] = y
            s += y
        out[i] = s
    return body_filter(osc, np.asarray(out))


def fm_feedback(arg: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """sin(arg + feedback x the carrier's own recent output), one sample at a time (it depends on itself)."""
    import math

    out = np.empty(len(arg))
    k = (fb * (FM_FEEDBACK_SCALE * 0.5)).tolist()
    y1 = y2 = 0.0
    for i, a in enumerate(arg.tolist()):
        y = math.sin(a + k[i] * (y1 + y2))
        y2, y1 = y1, y
        out[i] = y
    return out


def synced_wave(look, inc: np.ndarray, ph0: float, cycle_t: np.ndarray, xoff: np.ndarray,
                skip: np.ndarray) -> np.ndarray:
    """Hard sync: the phase restarts where the source starts a cycle (cycle_t = fraction of the sample since then).
    Each restart's jump is smoothed with a 2-sample polyBLEP, which needs the next sample: the output is one
    sample late. xoff: phase offset in cycles (cross FM). skip: where in the cycle a restart lands (1/harmonics:
    a saw's band-limited jump at phase 0 would otherwise play half, un-smoothed; about 12 dB less aliasing)."""
    n = len(inc)
    phs = np.empty(n)
    ev, ev_t, ev_pa = [], [], []
    ph = ph0
    incl, ctl, skl = inc.tolist(), cycle_t.tolist(), skip.tolist()
    for i in range(n):
        ph = (ph + incl[i]) % 1.0
        t = ctl[i]
        if t == t:  # not nan
            ev.append(i)
            ev_t.append(t)
            ev_pa.append((ph - t * incl[i]) % 1.0)
            ph = (skl[i] + t * incl[i]) % 1.0
        phs[i] = ph
    cur = look(phs + xoff)
    out = np.empty(n)
    if ev:
        ev = np.array(ev)
        t = np.array(ev_t)
        j = look(skip[ev] + xoff[ev], ev) - look(np.array(ev_pa) + xoff[ev], ev)  # value after the restart - before it
        cur[ev] -= j / 2 * (1 - t) ** 2
    out[0] = 0.0
    out[1:] = cur[:-1]
    if len(ev):
        out[ev] += j / 2 * t ** 2
    return out


# --------------------------------------------------------------------------- patch

def render_length(patch: Patch, notes: list[Note], tempo_bpm: float = 120.0) -> int:
    """Samples a render of these notes lasts before trimming: the notes, the release, and the effect tails."""
    note_end = max(nt.start + nt.dur for nt in notes)
    tail = max(2.0 * patch.envelopes.amp.release_s, release_tail(patch) / SR) \
        + fxmod.tail_seconds(patch.effective_fx(), tempo_bpm)
    if patch.arp:
        tail += arp_step_samples(patch.arp, tempo_bpm) / SR
    return int(min(note_end + tail + 0.1, MAX_SECONDS) * SR)


KICK_S = 0.5
"""Ghost kick (offline sidechain): a 45 Hz sine with a pitch drop from 155 Hz, decaying over 0.1 s, cut at 0.5 s."""
KICK_AUDIBLE = 0.5
"""The ghost kick's level in the render when kick_audible (-6 dB)."""


def ghost_kick(total: int, period_s: float, sr: int = SR) -> np.ndarray:
    """A kick every period_s from sample 0 (each at floor(k * period_s * sr + 0.5)), as float32 values (the plugin's
    sidechain arrives as f32)."""
    t = np.arange(int(KICK_S * sr)) / sr
    hit = 0.8 * np.exp(-t / 0.1) * np.sin(2 * np.pi * (45 * t + 4.4 * (1 - np.exp(-t / 0.04))))
    out = np.zeros(total)
    k = 0
    while (s := math.floor(k * period_s * sr + 0.5)) < total:
        e = min(total, s + len(hit))
        out[s:e] += hit[:e - s]
        k += 1
    return out.astype(np.float32).astype(np.float64)


def render(patch: Patch, notes: list[Note], tempo_bpm: float = 120.0, controllers=None) -> np.ndarray:
    """controllers: optional schema.Controllers (mod wheel, aftertouch, pitch bend held still for the render)."""
    if not notes:
        raise ValueError("no notes to render")
    note_end = max(nt.start + nt.dur for nt in notes)
    effects = patch.effective_fx()
    total = render_length(patch, notes, tempo_bpm)

    gsrc = {**patch.macro_values(), "mod_wheel": controllers.mod_wheel if controllers else 0.0,
            "aftertouch": controllers.aftertouch if controllers else 0.0,
            "slide": controllers.slide if controllers else 0.0}
    gmods = _Mods(patch, gsrc)
    global_lfos = []
    for li, l in enumerate(patch.lfos):
        rate = lfo_rate(l, tempo_bpm)
        if not l.retrigger and _has_target(patch, f"lfo{li + 1}.rate"):
            # knobs / wheel set a free LFO's speed (held still for a render)
            ph = l.phase + rate * lfo_rate_mult(gmods.get(f"lfo{li + 1}.rate", 1)) * np.arange(total) / SR
            with np.errstate(divide="ignore", invalid="ignore"):
                global_lfos.append(_lfo_shape(l, ph, ph % 1.0, lfo_edge(rate), (patch.seed, li, GLOBAL)))
        else:
            global_lfos.append(lfo_wave(l, total, SR, (patch.seed, li, GLOBAL), rate))
    live = live_input(patch, notes, total, gmods)
    mix = np.zeros((2, total))
    for vi, plan in enumerate(plan_voices(patch, notes, tempo_bpm)):
        s = plan.start
        if s >= total:
            continue
        v = render_voice(patch, plan, vi, global_lfos, tempo_bpm, controllers, live)
        e = min(total, s + v.shape[1])
        mix[:, s:e] += v[:, :e - s]

    mix *= INTERNAL_GAIN
    tracks = fx_lfo_tracks(patch, global_lfos, total)
    kick = None
    if controllers is not None and controllers.sidechain_kick:
        from .schema import sync_seconds
        kick = ghost_kick(total, sync_seconds(controllers.sidechain_kick, tempo_bpm))
    key = None if kick is None else np.abs(kick)
    for i, effect in enumerate(effects):
        mix = fxmod.apply(effect, mix, SR, patch.seed, tempo_bpm, tracks.get(i), key)

    # DC blocker (5 Hz highpass), as on any real synth output: asymmetric waveshaping (fold, drive) shifts the average
    b, a = signal.butter(1, 5, "highpass", fs=SR)
    mix = signal.lfilter(b, a, mix, axis=-1)

    w = patch.master.width
    if w != 1.0:
        mid, side = (mix[0] + mix[1]) / 2, (mix[0] - mix[1]) / 2 * w
        mix = np.stack([mid + side, mid - side])
    mix *= db(patch.master.level_db)
    if kick is not None and controllers.kick_audible:
        mix = mix + KICK_AUDIBLE * kick

    return trim_tail(mix, notes).astype(np.float32)


FX_GRID = 64
"""Effect parameters moved by LFOs update on this absolute sample grid (the plugin does the same)."""


def fx_lfo_tracks(patch: Patch, global_lfos: list, total: int) -> dict[int, dict[str, np.ndarray]]:
    """Per effect, the parameters free LFOs move: {fx index: {field: per-sample array}}. Each value = patch value +
    macro routes + LFO routes (LFO read at the grid point), clamped, held for FX_GRID samples."""
    from .schema import FX_TARGETS
    vals = patch.macro_values()
    grid = np.arange(0, total, FX_GRID)
    out: dict = {}
    for i, e in enumerate(patch.fx):
        for param, (field, types) in FX_TARGETS.items():
            if e.type not in types:
                continue
            routes = [m for m in patch.modulation if m.target == f"fx{i + 1}.{param}"]
            if not any(m.source.startswith("lfo") for m in routes):
                continue
            d = np.zeros(len(grid))
            for m in routes:
                scale = m.amount * (vals[m.via] if m.via else 1.0)
                d += scale * (global_lfos[int(m.source[3:]) - 1][grid] if m.source.startswith("lfo") else vals[m.source])
            lo, hi = types[e.type]
            out.setdefault(i, {})[field] = np.repeat(np.clip(getattr(e, field) + d, lo, hi), FX_GRID)[:total]
    return out


def trim_tail(mix: np.ndarray, notes: list[Note]) -> np.ndarray:
    """Cut trailing silence (below -90 dBFS), but never before the last note-off."""
    note_end = max(nt.start + nt.dur for nt in notes)
    env = np.max(np.abs(mix), axis=0)
    loud = np.nonzero(env > db(-90))[0]
    end = max(int(note_end * SR), (loud[-1] + int(0.05 * SR)) if len(loud) else 0)
    return mix[:, :min(end, mix.shape[1])]
