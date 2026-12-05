"""Offline reference renderer.

render(patch, notes) -> float32 array (2, N) at SR. Deterministic for a given
patch (including seed) and note list. This is the reference implementation the
real-time plugin must later match.
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy import signal

from . import fx as fxmod
from . import tables
from .notes import hz_to_midi, midi_to_hz, to_midi
from .schema import Envelope, FMOsc, LFO, NoiseOsc, Note, Patch, VAOsc, WavetableOsc, sync_seconds

SR = 48000
MAX_SECONDS = 60.0
INTERNAL_GAIN = 1.0  # a default single note (osc -6 dB, master -6 dB) peaks around -12 dBFS


def _rng(*keys) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(repr(keys).encode()))


def db(x):
    return 10 ** (np.asarray(x) / 20)


# --------------------------------------------------------------------------- envelopes & LFOs

def envelope(e: Envelope, n: int, gate: int, sr: int = SR) -> np.ndarray:
    """Single note: key down at 0, up at `gate` samples."""
    return envelope_segments(e, n, [(0, gate)], sr)


def envelope_segments(e: Envelope, n: int, segs: list[tuple[int, int]], sr: int = SR) -> np.ndarray:
    """ADSR over one voice with retriggers. segs: sorted (on, off) sample pairs, off <= next on.
    Each retrigger attacks from the current level (no click); release starts from the level at key-up."""
    a, d, s, r = e.attack_s, e.decay_s, e.sustain, e.release_s
    tau_d, tau_r = d / 4.6, r / 4.6  # reach ~99% of the way in the stated time
    out = np.zeros(n)
    level = 0.0
    for k, (on, off) in enumerate(segs):
        if on >= n:
            break
        end = segs[k + 1][0] if k + 1 < len(segs) else n
        end = min(end, n)
        off = min(max(off, on + 1), end)
        t = np.arange(off - on) / sr
        ta = a * (1 - level)
        if ta > 0:
            ads = np.where(t < ta, level + (1 - level) * t / ta, s + (1 - s) * np.exp(-(t - ta) / tau_d))
        else:
            ads = s + (1 - s) * np.exp(-t / tau_d)
        out[on:off] = ads
        level = float(ads[-1]) if len(ads) else level
        if off < end:
            tr = np.arange(end - off) / sr
            out[off:end] = level * np.exp(-tr / tau_r)
            level = float(out[end - 1])
    return out


def lfo_rate(l: LFO, bpm: float) -> float:
    return 1.0 / sync_seconds(l.sync, bpm) if l.sync else l.rate_hz


def lfo_wave(l: LFO, n: int, sr: int, rng: np.random.Generator, rate: float | None = None) -> np.ndarray:
    ph = l.phase + (l.rate_hz if rate is None else rate) * np.arange(n) / sr
    frac = ph % 1.0
    if l.shape == "sine":
        w = np.sin(2 * np.pi * ph)
    elif l.shape == "triangle":
        w = 1 - 4 * np.abs(frac - 0.5)
    elif l.shape == "saw":
        w = 2 * frac - 1
    elif l.shape == "square":
        w = np.where(frac < 0.5, 1.0, -1.0)
    else:
        cyc = np.floor(ph - l.phase).astype(np.int64)
        vals = rng.uniform(-1, 1, int(cyc.max()) + 2)
        if l.shape == "sample_hold":
            w = vals[cyc]
        else:  # smooth_random: cosine interpolation between random points
            f = (ph - l.phase) % 1.0
            m = (1 - np.cos(np.pi * f)) / 2
            w = vals[cyc] * (1 - m) + vals[cyc + 1] * m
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


def biquad_mod(x: np.ndarray, kind: str, fc, q, sr: int = SR, block: int = 64) -> np.ndarray:
    """Filter x (C, N) with possibly time-varying fc/q (scalar or (N,))."""
    n = x.shape[-1]
    fc = np.broadcast_to(np.asarray(fc, dtype=np.float64), (n,))
    q = np.broadcast_to(np.asarray(q, dtype=np.float64), (n,))
    if np.ptp(fc) < 1e-6 and np.ptp(q) < 1e-9:
        b, a = _biquad_coeffs(kind, fc[:1], q[:1], sr)
        return signal.lfilter(b[0], a[0], x, axis=-1)
    starts = np.arange(0, n, block)
    b, a = _biquad_coeffs(kind, fc[starts], q[starts], sr)
    y = np.empty_like(x)
    zi = np.zeros(x.shape[:-1] + (2,))
    for k, s in enumerate(starts):
        y[..., s:s + block], zi = signal.lfilter(b[k], a[k], x[..., s:s + block], axis=-1, zi=zi)
    return y


def apply_filter(x: np.ndarray, kind: str, slope: int, fc, res, drive_db: float, sr: int = SR) -> np.ndarray:
    if drive_db > 0:
        g = db(drive_db)
        x = np.tanh(g * x) / np.tanh(g)
    res = np.clip(res, 0, 1)
    if slope == 12:
        return biquad_mod(x, kind, fc, 0.707 + res ** 2 * 24, sr)
    # 24 dB: Butterworth-ish first stage, resonant second stage
    y = biquad_mod(x, kind, fc, 0.541, sr)
    return biquad_mod(y, kind, fc, 1.307 + res ** 2 * 22, sr)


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

class _Mods:
    """Evaluates the mod matrix for one voice."""

    def __init__(self, patch: Patch, sources: dict):
        self.patch = patch
        self.sources = sources

    def get(self, target: str, n: int) -> np.ndarray | float:
        total = 0.0
        for m in self.patch.modulation:
            if m.target == target:
                total = total + m.amount * self.sources[m.source]
        if isinstance(total, np.ndarray) and total.shape[-1] != n:
            total = total[:n]
        return total

    def max_abs(self, *targets: str) -> float:
        return sum(abs(m.amount) for m in self.patch.modulation if m.target in targets)


def _pan_gains(pan) -> tuple:
    p = (np.clip(pan, -1, 1) + 1) * np.pi / 4
    return np.cos(p) * np.sqrt(2), np.sin(p) * np.sqrt(2)


def _tail_samples(e: Envelope) -> int:
    return int(2.0 * e.release_s * SR) + 64  # ~ -80 dB


class VoicePlan:
    """What one voice plays: a pitch curve, key-down segments, and per-sample velocity / note index."""

    def __init__(self, start: int, pitch: np.ndarray, segs: list, vel: np.ndarray, note_idx: np.ndarray):
        self.start, self.pitch, self.segs, self.vel, self.note_idx = start, pitch, segs, vel, note_idx


def _step(n: int, segs: list, values: list) -> np.ndarray:
    """Per-sample array holding values[k] from segs[k].on until the next segment's on."""
    out = np.full(n, float(values[0]))
    for (on, _), v in zip(segs, values):
        out[on:] = v
    return out


def plan_voices(patch: Patch, notes: list[Note]) -> list[VoicePlan]:
    tail = _tail_samples(patch.envelopes.amp)
    order = sorted(range(len(notes)), key=lambda i: notes[i].start)
    if patch.voice.mode == "poly":
        plans = []
        for i in order:
            nt = notes[i]
            gate = max(1, int(nt.dur * SR))
            n = gate + tail
            plans.append(VoicePlan(int(nt.start * SR), np.full(n, float(to_midi(nt.note))), [(0, gate)],
                                   np.full(n, nt.vel), np.full(n, i)))
        return plans

    # mono / legato: one voice, last-note priority
    v = patch.voice
    t0 = int(notes[order[0]].start * SR)
    starts = [int(notes[i].start * SR) - t0 for i in order]
    ends = [int((notes[i].start + notes[i].dur) * SR) - t0 for i in order]
    pitches = [float(to_midi(notes[i].note)) for i in order]
    n = max(ends) + tail
    eff_end = [min(ends[j], starts[j + 1]) if j + 1 < len(order) else ends[j] for j in range(len(order))]
    legato_into = [False] + [starts[j] < ends[j - 1] for j in range(1, len(order))]  # note j overlaps note j-1

    segs, seg_vel, seg_idx = [], [], []
    for j, i in enumerate(order):
        if v.mode == "legato" and legato_into[j] and segs:
            segs[-1] = (segs[-1][0], max(eff_end[j], starts[j] + 1))  # extend: no retrigger
        else:
            segs.append((starts[j], max(eff_end[j], starts[j] + 1)))
            seg_vel.append(notes[i].vel)
            seg_idx.append(i)

    pitch = np.full(n, pitches[0])
    tau = v.glide_s / 4.6
    for j in range(len(order)):
        s0 = starts[j]
        s1 = starts[j + 1] if j + 1 < len(order) else n
        if s1 <= s0:
            continue
        glide = v.glide_s > 0 and j > 0 and (v.glide_mode == "always" or legato_into[j])
        if glide:
            prev = pitch[s0 - 1] if s0 > 0 else pitches[j]
            t = np.arange(s1 - s0) / SR
            pitch[s0:s1] = pitches[j] + (prev - pitches[j]) * np.exp(-t / tau)
        else:
            pitch[s0:s1] = pitches[j]
    return [VoicePlan(t0, pitch, segs, _step(n, segs, seg_vel), _step(n, segs, seg_idx))]


def render_voice(patch: Patch, plan: VoicePlan, vi: int, global_lfos: list, bpm: float) -> np.ndarray:
    n = len(plan.pitch)
    segs = plan.segs
    on_idx = np.zeros(n, dtype=np.int64)  # sample index of the current segment's key-down
    for on, _ in segs:
        on_idx[on:] = on
    t_on = (np.arange(n) - on_idx) / SR

    seg_rand = [float(_rng(patch.seed, "note_random", int(plan.note_idx[on])).uniform(-1, 1)) for on, _ in segs]
    sources: dict = {
        "amp_env": envelope_segments(patch.envelopes.amp, n, segs),
        "velocity": plan.vel,
        "key": (plan.pitch - 60) / 12,
        "note_random": _step(n, segs, seg_rand),
        "env1": envelope_segments(patch.envelopes.env1, n, segs) if patch.envelopes.env1 else 0.0,
        "env2": envelope_segments(patch.envelopes.env2, n, segs) if patch.envelopes.env2 else 0.0,
    }
    for li, l in enumerate(patch.lfos):
        if l.retrigger:  # restart at every key-down
            w = np.zeros(n)
            for k, (on, _) in enumerate(segs):
                end = segs[k + 1][0] if k + 1 < len(segs) else n
                w[on:end] = lfo_wave(l, end - on, SR, _rng(patch.seed, "lfo", li, int(plan.note_idx[on])), lfo_rate(l, bpm))
        else:
            g = global_lfos[li]
            w = g[plan.start:plan.start + n]
            if len(w) < n:
                w = np.pad(w, (0, n - len(w)))
        sources[f"lfo{li + 1}"] = w * _fade(t_on, l.fade_in_s)

    mods = _Mods(patch, sources)
    global_pitch = mods.get("pitch", n)
    out = np.zeros((2, n))

    for oi, osc in enumerate(patch.oscillators):
        key = f"osc{oi + 1}"
        level = db(osc.level_db + mods.get(f"{key}.level", n))
        if osc.amp_env is not None:
            level = level * envelope_segments(osc.amp_env, n, segs)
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
        u = osc.unison
        if u.voices > 1:
            detunes = np.linspace(-u.detune_cents / 2, u.detune_cents / 2, u.voices) / 100
            pans = np.linspace(-u.spread, u.spread, u.voices)
        else:
            detunes, pans = np.zeros(1), np.zeros(1)
        ugain = 1 / np.sqrt(u.voices)
        headroom = mods.max_abs("pitch", f"{key}.pitch") + u.detune_cents / 200
        f_table = midi_to_hz(float(base_pitch.max()))  # highest pitch the voice reaches: no aliasing anywhere

        frames = position = None
        if isinstance(osc, VAOsc):
            if osc.wave == "pulse":
                frames = tables.build_frames("pwm", round(f_table, 3), SR, headroom)
                position = tables.pw_to_position(np.asarray(osc.pulse_width + mods.get(f"{key}.pulse_width", n)))
            else:
                tname, position = tables.VA_TABLE[osc.wave]
                frames = tables.build_frames(tname, round(f_table, 3), SR, headroom)
        elif isinstance(osc, WavetableOsc):
            frames = tables.build_frames(osc.table, round(f_table, 3), SR, headroom)
            position = np.clip(osc.position + mods.get(f"{key}.position", n), 0, 1)

        rng = _rng(patch.seed, "phase", vi, oi)
        for ui in range(u.voices):
            freq = np.broadcast_to(midi_to_hz(base_pitch + detunes[ui] + pitch_mod), (n,))
            ph0 = rng.random() if osc.random_phase else 0.0
            phase = ph0 + np.cumsum(freq) / SR
            if isinstance(osc, FMOsc):
                index = np.clip(osc.index + mods.get(f"{key}.index", n), 0, 40)
                mod_freq = freq * osc.mod_ratio + osc.mod_fixed_hz
                mphase = np.cumsum(mod_freq) / SR
                wave = np.sin(2 * np.pi * phase * osc.carrier_ratio + index * np.sin(2 * np.pi * mphase))
            else:
                wave = tables.lookup(frames, phase, position)
            gl, gr = _pan_gains(pan + pans[ui])
            sig = wave * level * ugain
            out[0] += sig * gl
            out[1] += sig * gr

    key_oct = sources["key"]
    for fi, f in enumerate(patch.filters):
        fk = f"filter{fi + 1}"
        cutoff = f.cutoff_hz * 2 ** (f.key_track * key_oct + mods.get(f"{fk}.cutoff", n))
        res = f.resonance + mods.get(f"{fk}.resonance", n)
        out = apply_filter(out, f.type, f.slope_db, np.clip(cutoff, 20, 20000), res, f.drive_db)

    vel_gain = plan.vel ** (2 * patch.master.velocity_sensitivity)
    amp = sources["amp_env"] * vel_gain * db(mods.get("amp.level", n))
    gl, gr = _pan_gains(mods.get("amp.pan", n))
    out[0] *= amp * gl
    out[1] *= amp * gr
    return out


# --------------------------------------------------------------------------- patch

def render(patch: Patch, notes: list[Note], tempo_bpm: float = 120.0) -> np.ndarray:
    if not notes:
        raise ValueError("no notes to render")
    note_end = max(nt.start + nt.dur for nt in notes)
    tail = 2.0 * patch.envelopes.amp.release_s + fxmod.tail_seconds(patch.fx, tempo_bpm)
    total = int(min(note_end + tail + 0.1, MAX_SECONDS) * SR)

    global_lfos = [lfo_wave(l, total, SR, _rng(patch.seed, "lfo", li), lfo_rate(l, tempo_bpm))
                   for li, l in enumerate(patch.lfos)]
    mix = np.zeros((2, total))
    for vi, plan in enumerate(plan_voices(patch, notes)):
        s = plan.start
        if s >= total:
            continue
        v = render_voice(patch, plan, vi, global_lfos, tempo_bpm)
        e = min(total, s + v.shape[1])
        mix[:, s:e] += v[:, :e - s]

    mix *= INTERNAL_GAIN
    for effect in patch.fx:
        mix = fxmod.apply(effect, mix, SR, patch.seed, tempo_bpm)

    # DC blocker (5 Hz highpass), as on any real synth output: asymmetric waveshaping (fold, drive) shifts the average
    b, a = signal.butter(1, 5, "highpass", fs=SR)
    mix = signal.lfilter(b, a, mix, axis=-1)

    w = patch.master.width
    if w != 1.0:
        mid, side = (mix[0] + mix[1]) / 2, (mix[0] - mix[1]) / 2 * w
        mix = np.stack([mid + side, mid - side])
    mix *= db(patch.master.level_db)

    # trim trailing silence (below -90 dBFS), but never before the last note-off
    env = np.max(np.abs(mix), axis=0)
    loud = np.nonzero(env > db(-90))[0]
    end = max(int(note_end * SR), (loud[-1] + int(0.05 * SR)) if len(loud) else 0)
    return mix[:, :min(end, total)].astype(np.float32)
