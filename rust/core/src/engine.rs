//! Real-time synth engine, ported from `mcpsynth/engine.py` (the reference; golden tests compare the two).
//!
//! `compile()` does everything that allocates (wavetables per MIDI note, parsed modulation routes) and must run
//! off the audio thread. `Synth` then renders with no allocation: voices are preallocated and the compiled patch
//! is swapped in as a whole.
//!
//! Per voice and sample: pitch (with glide) -> envelopes -> modulation sources -> mod matrix -> oscillators
//! -> filters (coefficients updated every 64 samples on an absolute grid) -> amp envelope, velocity, amp mods.

use crate::fx::{fx_param, Fx, N_FX_PARAMS};
use crate::patch::{Body, Envelope, ExcitationKey, GrainSnap, Material, Oscillator, Patch, PhysExciter, PhysModel};
use crate::samples::{self, SampleData};
use crate::stream;
use crate::tables::{self, NoteTable, NoteTables};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

pub const MAX_UNISON: usize = 8;
pub const MAX_OSCS: usize = 4;
pub const MAX_LFOS: usize = 4;
pub const MAX_FILTERS: usize = 2;
const MAX_ROUTES: usize = 32;
const MONO_STACK: usize = 16;
pub const FILTER_BLOCK: u64 = 64;

// modulation sources
const S_AMP: usize = 4; // 0..4 = lfo1..lfo4
const S_ENV1: usize = 5;
const S_ENV2: usize = 6;
const S_VEL: usize = 7;
const S_KEY: usize = 8;
const S_RAND: usize = 9;
const S_MACRO: usize = 10; // 10..14 = macro1..macro4
const S_WHEEL: usize = S_MACRO + MAX_MACROS;
const S_AT: usize = S_WHEEL + 1;
const S_SLIDE: usize = S_AT + 1;
const S_RELV: usize = S_SLIDE + 1;
const S_RAND2: usize = S_RELV + 1; // note_random2, note_random3: drawn independently of note_random
const N_SRC: usize = S_RAND2 + 2;
/// voice-end reports kept for the host (polyphonic modulation) between drains
const MAX_ENDED: usize = 64;
/// constant 1: the `via` of routes that have none
const S_ONE: usize = N_SRC;
/// Pitch bend glides over this (MIDI sends it in steps); mod wheel and aftertouch use MACRO_SMOOTH_S.
const BEND_SMOOTH_S: f64 = 0.005;
/// Per-note expression (MPE, host note expressions) moves to each new value along a straight line this long.
const EXPR_RAMP_S: f64 = 0.005;
/// per-note expressions: pressure, slide (0..1), bend (semitones), volume (gain), pan (-1..1)
const X_PRESS: usize = 0;
const X_SLIDE: usize = 1;
const X_BEND: usize = 2;
const X_VOL: usize = 3;
const X_PAN: usize = 4;

/// A value moving in a straight line from `from` (at absolute sample `start`) to `to` (`len` samples later).
#[derive(Debug, Clone, Copy, Default)]
struct Ramp {
    from: f64,
    to: f64,
    start: u64,
    len: u64,
}

impl Ramp {
    const fn hold(v: f64) -> Self {
        Self { from: v, to: v, start: 0, len: 0 }
    }
    #[inline]
    fn at(&self, t: u64) -> f64 {
        if t >= self.start + self.len {
            self.to
        } else if t <= self.start {
            self.from
        } else {
            self.from + (self.to - self.from) * ((t - self.start) as f64 / self.len as f64)
        }
    }
}

/// Performance controls held still for an offline render (Python `schema.Controllers`).
#[derive(Debug, Clone, Copy, serde::Deserialize)]
#[serde(default)]
pub struct Controllers {
    pub mod_wheel: f32,
    pub aftertouch: f32,
    /// MPE slide (CC74) for the whole keyboard
    pub slide: f32,
    /// -1..1 = down/up by voice.bend_range semitones
    pub pitch_bend: f32,
    /// offline renders: a ghost kick into the sidechain every this many beats (parsed from a sync like "1/4")
    #[serde(deserialize_with = "kick_beats")]
    pub sidechain_kick: Option<f64>,
    /// mix the ghost kick into the render
    pub kick_audible: bool,
}

impl Default for Controllers {
    fn default() -> Self {
        Self { mod_wheel: 0.0, aftertouch: 0.0, slide: 0.0, pitch_bend: 0.0, sidechain_kick: None, kick_audible: true }
    }
}

fn kick_beats<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
    let s: Option<String> = serde::Deserialize::deserialize(d)?;
    match s {
        None => Ok(None),
        Some(s) => sync_beats(&s).map(Some).ok_or_else(|| serde::de::Error::custom(format!("bad sync '{s}'"))),
    }
}

/// Ghost kick (Python `engine.ghost_kick`): 45 Hz with a pitch drop, 0.1 s decay, cut at 0.5 s; a hit every
/// `period_s` from sample 0.
pub fn ghost_kick(total: usize, period_s: f64, sr: f64) -> Vec<f32> {
    let len = (0.5 * sr) as usize;
    let hit: Vec<f64> = (0..len)
        .map(|j| {
            let t = j as f64 / sr;
            0.8 * (-t / 0.1).exp() * (TAU * (45.0 * t + 4.4 * (1.0 - (-t / 0.04).exp()))).sin()
        })
        .collect();
    let mut out = vec![0.0f64; total];
    let mut k = 0u64;
    loop {
        let s = (k as f64 * period_s * sr + 0.5).floor() as usize;
        if s >= total {
            break;
        }
        for (j, h) in hit.iter().enumerate().take(total - s) {
            out[s + j] += h;
        }
        k += 1;
    }
    out.into_iter().map(|v| v as f32).collect()
}

/// A sub-slice of an optional key signal (empty = no sidechain input).
fn key_part(key: &[f32], a: usize, b: usize) -> &[f32] {
    if key.is_empty() { key } else { &key[a..b] }
}
pub const MAX_MACROS: usize = 4;
/// Macro knob movements are smoothed with this time constant (no zipper noise).
const MACRO_SMOOTH_S: f64 = 0.02;

// modulation targets
const T_PITCH: usize = 0;
const T_AMP_LEVEL: usize = 1;
const T_AMP_PAN: usize = 2;
const T_OSC: usize = 3; // + osc * OSC_T + one of the O_* below
const O_PITCH: usize = 0;
const O_LEVEL: usize = 1;
const O_PAN: usize = 2;
const O_PW: usize = 3;
const O_POS: usize = 4;
const O_INDEX: usize = 5;
const O_FB: usize = 6;
const O_XFM: usize = 7;
const O_RING: usize = 8;
const O_DET: usize = 9;
const O_BRIGHT: usize = 10;
const O_DECAY: usize = 11;
const O_HARD: usize = 12;
const O_DENS: usize = 13;
const O_GRAIN: usize = 14;
const O_FREEZE: usize = 15;
const O_STIFF: usize = 16;
const OSC_T: usize = 17;
/// A hammered key's strings are detuned at most this much (cents) with modulation (Python: STRING_DETUNE_MAX).
const DETUNE_MAX: f64 = 20.0;
const T_FILTER: usize = T_OSC + MAX_OSCS * OSC_T; // + filter * FILT_T + (0 cutoff | 1 resonance | 2 drive)
const FILT_T: usize = 5; // cutoff, resonance, drive, vowel, fm
/// envelope times: + envelope (0 amp, 1 env1, 2 env2) * 3 + (0 attack | 1 decay | 2 release)
const T_ENVT: usize = T_FILTER + MAX_FILTERS * FILT_T;
const T_LFO_RATE: usize = T_ENVT + 9; // + lfo
const T_FILTER_MIX: usize = T_LFO_RATE + MAX_LFOS;
const N_TGT: usize = T_FILTER_MIX + 1;
/// Comb filters: lowest cutoff, longest delay (samples). Python: COMB_MIN_HZ, COMB_MAX_DELAY.
const COMB_MIN_HZ: f64 = 48.0;
const COMB_MAX_DELAY: f64 = 2047.0;
const COMB_BUF: usize = 2048;
/// A ladder's input rises by 1 + LADDER_COMP * k with resonance (Python: LADDER_COMP).
const LADDER_COMP: f64 = 0.5;
/// Ladder feedback at resonance 1 (Python: LADDER_MAX_K): self-oscillates from k = 4.
const LADDER_MAX_K: f64 = 4.2;
/// Formant frequencies of A, E, I, O, U and the bands' gains; cutoff_hz of the natural vowel (Python: VOWELS ...).
const VOWELS: [[f64; 3]; 5] = [[730.0, 1090.0, 2440.0], [530.0, 1840.0, 2480.0], [270.0, 2290.0, 3010.0], [570.0, 840.0, 2410.0], [300.0, 870.0, 2240.0]];
const FORMANT_GAINS: [f64; 3] = [6.0, 3.6, 1.8];
const FORMANT_REF_HZ: f64 = 2000.0;
/// A looping envelope restarts its attack where its decay has gone 99% of the way (Python: ENV_LOOP_LEVEL).
const ENV_LOOP_LEVEL: f64 = 0.010051835744633586; // exp(-4.6)

// envelopes per voice: amp, env1, env2, then each oscillator's own
const E_AMP: usize = 0;
const E_OSC: usize = 3;
const N_ENV: usize = E_OSC + MAX_OSCS;

// randomness tags shared with mcpsynth/rand.py
const TAG_NOTE_RANDOM: u64 = 1;
const TAG_LFO: u64 = 16;
const TAG_ARP: u64 = 8;
/// arp notes waiting for their note-off
const ARP_OFFS: usize = 128;
const MAX_CHORD: usize = 8;

#[derive(Clone, Copy, PartialEq)]
enum ArpMode {
    Up,
    Down,
    UpDown,
    Played,
    Random,
    Chord,
}

#[derive(Clone, Copy)]
struct CompiledArp {
    mode: ArpMode,
    beats: f64,
    octaves: u64,
    gate: f64,
}
const GLOBAL: u64 = u64::MAX;

#[inline]
pub fn midi_to_hz(m: f64) -> f64 {
    440.0 * 2f64.powf((m - 69.0) / 12.0)
}

#[inline]
fn hz_to_midi(f: f64) -> f64 {
    69.0 + 12.0 * (f / 440.0).log2()
}

#[inline]
fn db(x: f64) -> f64 {
    10f64.powf(x / 20.0)
}

#[inline]
fn pan_gains(pan: f64) -> (f64, f64) {
    let p = (pan.clamp(-1.0, 1.0) + 1.0) * std::f64::consts::FRAC_PI_4;
    (p.cos() * std::f64::consts::SQRT_2, p.sin() * std::f64::consts::SQRT_2)
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Uniform in [-1, 1) from (seed, tag, a, b); bit-identical to `mcpsynth.rand.hash_uniform`.
pub fn hash_uniform(seed: i64, tag: u64, a: u64, b: i64) -> f64 {
    let mut h = mix64(seed as u64);
    h = mix64(h ^ tag);
    h = mix64(h ^ a);
    h = mix64(h ^ b as u64);
    (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// "1/8d" -> length in beats (whole note = 4 beats), as `schema.sync_seconds`.
/// Pitch of every key under a tuning (Python `Tuning.key_pitches`), and the keys per period. 12-TET without one.
fn key_pitches(t: Option<&crate::patch::Tuning>) -> ([f64; 128], i32) {
    let mut out: [f64; 128] = std::array::from_fn(|k| k as f64);
    let Some((t, deg)) = t.and_then(|t| Some((t, t.degree_cents()?))) else { return (out, 12) };
    let n = deg.len() as i32;
    let period = deg[deg.len() - 1];
    let root = note_number(&t.root).unwrap_or(60) as i32;
    let rp = match t.root_hz {
        Some(hz) if hz > 0.0 => 69.0 + 12.0 * (hz / 440.0).log2(),
        _ => root as f64,
    };
    for (k, p) in out.iter_mut().enumerate() {
        let d = k as i32 - root;
        let (o, i) = (d.div_euclid(n), d.rem_euclid(n));
        *p = rp + (o as f64 * period + if i > 0 { deg[i as usize - 1] } else { 0.0 }) / 100.0;
    }
    (out, n)
}

pub(crate) fn sync_beats(s: &str) -> Option<f64> {
    let dotted = s.ends_with('d');
    let triplet = s.ends_with('t');
    let (num, den) = s.trim_end_matches(['d', 't']).split_once('/')?;
    let (num, den): (i64, i64) = (num.parse().ok()?, den.parse().ok()?);
    let mut beats = (4 * num) as f64 / den as f64;
    beats *= if dotted { 1.5 } else if triplet { 2.0 / 3.0 } else { 1.0 };
    Some(beats)
}

// ------------------------------------------------------------------ envelopes

/// Per-voice running state of one envelope: the exponential decay and release curves advance by one
/// multiplication per sample instead of an exp() (same values as the closed form to ~1e-14).
#[derive(Clone, Copy, Default)]
struct EnvRun {
    /// this segment's times are set (at its first sample)
    init: bool,
    /// attack and decay times (seconds), decay time constant, per-sample decay and release multipliers
    a: f64,
    d: f64,
    tau_d: f64,
    step_d: f64,
    step_r: f64,
    /// attack curve exponent
    p: f64,
    /// current attack-hold-decay cycle: start (seconds into the segment), start level, attack length
    cyc: f64,
    lv: f64,
    ta: f64,
    /// exp(-(t - decay start)/tau_d) while decaying
    e: f64,
    /// exp(-(t - off)/tau_r) while releasing, and the level at key-up
    r: f64,
    rel_level: f64,
    decaying: bool,
    releasing: bool,
}

/// Next envelope value; must be called for every sample of a segment, in order. `t`, `off` relative to the
/// segment's key-down; `last` = the value at the previous sample. Matches Python `envelope_segments`.
#[inline]
fn env_next(e: &Envelope, scale: [f64; 3], run: &mut EnvRun, t: u64, off: Option<u64>, start: f64, last: f64, sr: f64) -> f64 {
    const TINY: f64 = 1e-30; // flush to zero: no denormals
    if !run.init {
        run.init = true;
        run.a = e.attack_s as f64 * scale[0];
        run.d = e.decay_s as f64 * scale[1];
        run.tau_d = run.d / 4.6;
        run.step_d = (-1.0 / (sr * run.tau_d)).exp();
        run.step_r = (-1.0 / (sr * (e.release_s as f64 * scale[2] / 4.6))).exp();
        run.p = 2f64.powf(-2.0 * e.attack_curve as f64);
        run.cyc = e.delay_s as f64;
        run.lv = start;
        run.ta = run.a * (1.0 - start);
    }
    if let Some(o) = off {
        if t >= o {
            if !run.releasing {
                run.releasing = true;
                // the release time may have changed at key-up (release velocity)
                run.step_r = (-1.0 / (sr * (e.release_s as f64 * scale[2] / 4.6))).exp();
                run.rel_level = if o > 0 { last } else { start };
                run.r = 1.0;
            } else {
                run.r *= run.step_r;
                if run.r < TINY {
                    run.r = 0.0;
                }
            }
            return run.rel_level * run.r;
        }
    }
    let s = e.sustain as f64;
    if run.decaying && !e.looping {
        // settled into the decay: nothing but the recurrence until key-up
        run.e *= run.step_d;
        if run.e < TINY {
            run.e = 0.0;
        }
        return s + (1.0 - s) * run.e;
    }
    let ts = t as f64 / sr;
    if ts < e.delay_s as f64 {
        return start;
    }
    let h = e.hold_s as f64;
    let mut u = ts - run.cyc;
    if e.looping {
        while u >= run.ta + h + run.d {
            run.cyc += run.ta + h + run.d;
            run.lv = s + (1.0 - s) * ENV_LOOP_LEVEL;
            run.ta = run.a * (1.0 - run.lv);
            run.decaying = false;
            u = ts - run.cyc;
        }
    }
    if run.ta > 0.0 && u < run.ta {
        let x = u / run.ta;
        return run.lv + (1.0 - run.lv) * if run.p == 1.0 { x } else { x.powf(run.p) };
    }
    if u < run.ta + h {
        return 1.0;
    }
    if !run.decaying {
        run.decaying = true;
        run.e = (-(u - run.ta - h) / run.tau_d).exp();
    } else {
        run.e *= run.step_d;
        if run.e < TINY {
            run.e = 0.0;
        }
    }
    s + (1.0 - s) * run.e
}

// ------------------------------------------------------------------ physical models (Python: physical_wave)

const TAG_PHYS: u64 = 24; // + oscillator index: exciter noise
const TAG_GRAIN: u64 = 32; // + oscillator index: grain parameters
const TAG_SAMPLER: u64 = 40; // + oscillator index: a note's random number for zone variations
/// a note plays at most this many zones of one sampler (Python: schema.MAX_LAYERS)
const MAX_LAYERS: usize = 4;
const LOOP_NONE: u8 = 0;
const LOOP_FORWARD: u8 = 1;
const LOOP_SUSTAIN: u8 = 2;

/// A sampler zone, compiled (Python: schema.SampleZone, engine.zone_loop).
struct CZone {
    data: Arc<SampleData>,
    root: f64,
    lo_key: i64,
    hi_key: i64,
    lo_vel: f64,
    hi_vel: f64,
    /// semitones
    tune: f64,
    gain: f64,
    pan: f64,
    keytrack: f64,
    offset: f64,
    mode: u8,
    ls: f64,
    le: f64,
    rand_lo: f64,
    rand_hi: f64,
    seq_len: u64,
    seq_pos: u64,
    /// sample rate / output rate
    rate: f64,
    /// plays at key-up (outside the filters and envelopes), quieter by rt_decay dB per second held
    release: bool,
    gain_db: f64,
    rt_decay: f64,
}

impl SampState {
    /// Give the disk stream slots back (a new key-down, or the voice ending).
    fn let_go(&mut self) {
        for h in self.slot.iter_mut().filter_map(Option::take) {
            stream::pool().release(h);
        }
        self.n = 0;
    }
}

impl RelState {
    fn let_go(&mut self) {
        for h in self.slot.iter_mut().filter_map(Option::take) {
            stream::pool().release(h);
        }
        self.n = 0;
    }
}

/// A voice's release zones playing (Python: sampler_wave's key-ups): fixed speed and gain from the key-up.
#[derive(Clone, Copy, Default)]
struct RelState {
    slot: [Option<stream::Handle>; MAX_LAYERS],
    n: usize,
    z: [usize; MAX_LAYERS],
    pos: [f64; MAX_LAYERS],
    inc: [f64; MAX_LAYERS],
    gl: [f64; MAX_LAYERS],
    gr: [f64; MAX_LAYERS],
}

impl CZone {
    /// A looping zone's read position for an unwrapped position q.
    #[inline]
    fn wrap(&self, q: f64) -> f64 {
        if q >= self.le {
            self.ls + (q - self.ls) % (self.le - self.ls)
        } else {
            q
        }
    }
}

/// A voice's sampler playback: the zones its key-down picked, and where each reads (unwrapped while looping).
#[derive(Clone, Copy, Default)]
struct SampState {
    /// disk stream slots of streamed zones
    slot: [Option<stream::Handle>; MAX_LAYERS],
    n: usize,
    z: [usize; MAX_LAYERS],
    pos: [f64; MAX_LAYERS],
    looping: [bool; MAX_LAYERS],
    live: [bool; MAX_LAYERS],
}
/// Grains per voice and oscillator (Python: MAX_GRAINS) and the cloud's level (GRAIN_GAIN).
const MAX_GRAINS: usize = 32;
const GRAIN_GAIN: f64 = 1.5;

struct GranSpec {
    position: f64,
    density: f64,
    grain_ms: f64,
    jitter: f64,
    pitch_spread: f64,
    snap: GrainSnap,
    position_spread: f64,
    pan_spread: f64,
    rise: f64,
    /// grains read this sample (position = where in it) instead of the table; the note playing it unchanged
    sample: Option<Arc<SampleData>>,
    root: f64,
    /// grains read the live input (LiveRing): frames that position 0..1 spans
    live: Option<usize>,
}

/// Live input: frames kept beyond input_seconds plus one second (Python: LIVE_GUARD).
const LIVE_GUARD: usize = 8;

/// The last seconds of the Sidechain input, for a live granular oscillator (Python: read_live / live_input). Frame
/// a (the a-th recorded) lives in slot a % len; with w frames recorded, frames w - valid .. w - 1 are readable.
/// Recording stops while frozen. Written a chunk at a time before the voices read it: `len` leaves a chunk of room
/// so frames still readable are never overwritten mid-chunk.
pub(crate) struct LiveRing {
    oi: usize,
    freeze: f64,
    ch: [Vec<f32>; 2],
    /// frames recorded so far, and at the start of the current chunk
    w: u64,
    w0: u64,
    frozen: bool,
    valid: u64,
}

impl LiveRing {
    fn new(oi: usize, freeze: f64, cap: usize, sr: f64) -> Self {
        let valid = cap + sr.round() as usize + LIVE_GUARD;
        let len = valid + CHUNK + 8;
        Self { oi, freeze, ch: [vec![0.0; len], vec![0.0; len]], w: 0, w0: 0, frozen: false, valid: valid as u64 }
    }

    /// Frames recorded as of chunk sample `j` (0-based within the chunk).
    #[inline]
    fn w_at(&self, j: usize) -> u64 {
        if self.frozen { self.w0 } else { self.w0 + j as u64 + 1 }
    }

    #[inline]
    fn read(&self, c: usize, m: f64, w: u64) -> f64 {
        let i0 = m.floor();
        let f = m - i0;
        let i0 = i0 as i64;
        let x = &self.ch[c];
        let (w, v, len) = (w as i64, self.valid as i64, x.len() as i64);
        let tap = |j: i64| if j >= 0 && j < w && j >= w - v { x[(j % len) as usize] as f64 } else { 0.0 };
        let (xm1, x0, x1, x2) = (tap(i0 - 1), tap(i0), tap(i0 + 1), tap(i0 + 2));
        let c1 = 0.5 * (x1 - xm1);
        let c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
        let c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
        ((c3 * f + c2) * f + c1) * f + x0
    }
}

/// One channel of a sample at a fractional frame position: 4-point Catmull-Rom, zero outside (Python: read_sample).
#[inline]
fn read_sample(x: &[f32], m: f64) -> f64 {
    let i0 = m.floor();
    let f = m - i0;
    let i0 = i0 as i64;
    let n = x.len() as i64;
    let tap = |k: i64| if k >= 0 && k < n { x[k as usize] as f64 } else { 0.0 };
    let (xm1, x0, x1, x2) = (tap(i0 - 1), tap(i0), tap(i0 + 1), tap(i0 + 2));
    let c1 = 0.5 * (x1 - xm1);
    let c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
    let c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
    ((c3 * f + c2) * f + c1) * f + x0
}

#[derive(Clone, Copy, Default)]
struct Grain {
    ph0: f64,
    inc: f64,
    k: u64,
    len: u64,
    gain: f64,
    pos: f32,
    gl: f64,
    gr: f64,
    tk: usize,
    /// window phasor: cos/sin of the current angle and the per-sample rotation; `seg` 0 = rising, 1 = falling
    wc: f64,
    ws: f64,
    rc: f64,
    rs: f64,
    seg: u8,
    /// running phase, and the table frames to blend (fixed for the grain's life)
    ph: f64,
    fo: usize,
    ff: f32,
    /// sample grains: start frame and frames per output sample
    sp0: f64,
    sinc: f64,
}

impl Grain {
    /// Start a window segment at the grain's current sample (exact), then rotate per sample.
    fn window_segment(&mut self, rise: f64, seg: u8) {
        let len = self.len as f64;
        let (theta, step) = if seg == 0 {
            (PI * (self.k as f64 + 0.5) / (len * rise), PI / (len * rise))
        } else {
            (PI * ((self.k as f64 + 0.5) / len - rise) / (1.0 - rise), PI / (len * (1.0 - rise)))
        };
        (self.wc, self.ws) = (theta.cos(), theta.sin());
        (self.rc, self.rs) = (step.cos(), step.sin());
        self.seg = seg;
    }
}

#[derive(Clone, Copy, Default)]
struct GranState {
    next: u64,
    count: u64,
    grains: [Grain; MAX_GRAINS],
}

/// Snap a grain's random pitch offset (Python: _grain_snap).
fn grain_snap(so: f64, snap: GrainSnap) -> f64 {
    let round = |x: f64| (x + 0.5).floor();
    match snap {
        GrainSnap::None => so,
        GrainSnap::Semitone => round(so),
        GrainSnap::Octave => 12.0 * round(so / 12.0),
        GrainSnap::Fifth => {
            let b = 12.0 * (so / 12.0).floor();
            let mut best = b;
            for c in [b + 7.0, b + 12.0] {
                if (c - so).abs() < (best - so).abs() {
                    best = c;
                }
            }
            best
        }
    }
}
/// String delay line per voice and physical oscillator (power of two): down to ~12 Hz at 96 kHz. f64, as Python:
/// a long-ringing friction bow is sensitive enough to rounding that f32 storage audibly changes the waveform.
const PHYS_BUF: usize = 8192;
/// A hammer's excitation filter at 48 kHz, scaled with the rate (Python: EXC_TAPS); its history ring holds two
/// copies, room for 192 kHz.
const EXC_TAPS: f64 = 1024.0;
/// A friction bow's excitation filter at 48 kHz (Python: FRICTION_EXC_TAPS): its curves are smooth.
const FRICTION_EXC_TAPS: f64 = 256.0;
const EXC_BUF: usize = 8192;
/// Seconds after the key-down of a tube's excitation onset rows (Python: ONSET_KNOTS).
const ONSET_KNOTS: [f64; 6] = [0.0, 0.04, 0.1, 0.2, 0.35, 0.6];
/// Delay-line room per voice and oscillator: a hammer's three split strings take a PHYS_BUF each, then the
/// excitation's force history.
const OSC_BUF: usize = 3 * PHYS_BUF + EXC_BUF;
const MAX_MODES: usize = 8;
const MAX_BODY: usize = 6;
/// The body's output level (Python: BODY_GAIN).
const BODY_GAIN: f64 = 2.0;
/// Physical models follow modulation every 16 voice samples (Python: PHYS_GRID).
const PHYS_GRID: u64 = 16;
const BOW_GAIN: f64 = 2.0;
/// Friction bow (Python: FRICTION_*): bow speed, its slew time, output gain.
const FRICTION_V: f64 = 0.2;
const FRICTION_T: f64 = 0.15;
const FRICTION_GAIN: f64 = 1.5;
const STRING_DC_MAX: f64 = 0.999999;
/// brightness 0..1: the 4th harmonic rings 7%..98% as long as the fundamental (Python: STRING_RING4).
const STRING_RING4: (f64, f64) = (0.07, 0.98);
/// stiffness over the keyboard (Python: STIFF_EXP, STIFF_BASS)
const STIFF_CURVE: (f64, f64) = (1.0, 0.25);

#[derive(Clone, Copy, PartialEq)]
enum Exciter {
    Pluck,
    Strike,
    Bow,
    Friction,
    Hammer,
    Reed,
    Jet,
    Lips,
}

// Blown tubes (Python: TUBE_*, tube_wave).
const TUBE_AIR_HZ: f64 = 2500.0;
const TUBE_T: f64 = 0.02;
const TUBE_DC_HZ: f64 = 38.2;
/// jet: residual loop delay (samples at 48 kHz, fraction of the bore); and the pitch pull per position (cents)
const JET_OFFSET: (f64, f64) = (-1.78, 0.0096);
const JET_PULL: [f64; 3] = [85.83, -154.88, -21.56];
const LIPS_BORE: (f64, f64) = (2.5533, -0.0189);
const BELL_HZ: f64 = 2000.0;
const BELL_DRY: f64 = 0.1;
const LIPS_GAIN: f64 = 7.0;
const REED_EVEN: f64 = 0.6;
const LIP_K: f64 = 30.0;
const LIP_REST: f64 = 0.3;
const LIP_BW: f64 = 76.4;

/// A delay of `total` samples as an integer part and a first-order allpass coefficient (Python: _frac_delay).
fn frac_delay(total: f64) -> (u64, f64) {
    let n = (total - 0.5).floor().max(1.0);
    let d = total - n;
    (n as u64, (1.0 - d) / (1.0 + d))
}

fn phase_delay_onepole(a: f64, w: f64) -> f64 {
    (a * w.sin()).atan2(1.0 - a * w.cos()) / w
}

fn phase_delay_dcblock(r: f64, w: f64) -> f64 {
    let num = w.sin().atan2(1.0 - w.cos());
    let den = (r * w.sin()).atan2(1.0 - r * w.cos());
    -(num - den) / w
}

/// Blown-tube state: coefficients (updated on the physical grid) and the loop's filters.
#[derive(Clone, Copy, Default)]
struct TubeState {
    n: u64,
    c: f64,
    a: f64,
    slope: f64,
    jl: u64,
    la1: f64,
    la2: f64,
    lb0: f64,
    lk: f64,
    kt: f64,
    breath: f64,
    air1: f64,
    air2: f64,
    ap: f64,
    lp: f64,
    dc_x: f64,
    dc_y: f64,
    l1: f64,
    l2: f64,
    x1: f64,
    x2: f64,
    ox: f64,
    oy: f64,
    tone: f64,
    tone2: f64,
}

struct PhysSpec {
    /// hammer: the excitation filter per MIDI key (time-reversed), empty without a table
    exc: Vec<Vec<f64>>,
    /// blown tube, or a bow whose table has vel or onset: its excitation filters
    texc: Option<TubeExc>,
    string: bool,
    exciter: Exciter,
    /// modal: (frequency ratio, amplitude, ring-time multiplier)
    modes: Vec<(f64, f64, f64)>,
    decay_s: f64,
    brightness: f64,
    position: f64,
    hardness: f64,
    /// exciter level (Python: EXC_GAIN, over the modes' rms amplitude for modal)
    gain: f64,
    /// instrument body: (b0, a1, a2, gain) per resonance (bandpass b = [b0, 0, -b0]), and the blend
    body: Vec<[f64; 4]>,
    body_mix: f64,
    breath_noise: f64,
    tongue: f64,
    /// friction: the bow speed's random jitter (a fraction)
    bow_noise: f64,
    stiffness: f64,
    /// hammer: strings per key and their detune (cents, modulatable: read at key-down), and its constants
    /// (HAMMER_*, or a fitting override)
    strings: usize,
    det_c: f64,
    hk: HammerConsts,
}

#[derive(Clone, Copy)]
struct HammerConsts {
    mass: f64,
    t: f64,
    p: f64,
    v: (f64, f64),
    coupling: f64,
    w: [f64; 3],
    knock: f64,
    stiff: (f64, f64),
    board: f64,
    /// soundboard modes (when board != 0)
    bco: [[f64; 3]; BOARD_N],
}

// The hammer (Python: HAMMER_*, BRIDGE_COUPLING, STRING_WEIGHT, hammer_string).
const HAMMER_P: f64 = 3.59;
const HAMMER_MASS: f64 = 0.22;
const HAMMER_T: f64 = 0.0008;
const HAMMER_V: (f64, f64) = (0.25, 2.0);
const HAMMER_GAIN: f64 = 8.0;
const HAMMER_KNOCK: f64 = 0.0;
/// The soundboard's own modes, rung by the hammer's force (Python: BOARD_GAIN, BOARD_RING, BOARD_MODES).
const BOARD_GAIN: f64 = 0.0;
const BOARD_RING: f64 = 1.0;
/// A hammered string's `thump` sets the soundboard's level (x THUMP_GAIN) and ring (Python: THUMP_GAIN, THUMP_RING).
const THUMP_GAIN: f64 = 0.002;
const THUMP_RING: f64 = 0.5;
const BOARD_N: usize = 16;

fn board_coeffs(ring_mul: f64, sr: f64) -> [[f64; 3]; BOARD_N] {
    std::array::from_fn(|i| {
        let f = 55.0 * 2f64.powf(i as f64 / 3.0) * (1.0 + 0.07 * (2.3 * i as f64).sin());
        let a = (55.0 / (55.0 * 2f64.powf(i as f64 / 3.0))).sqrt();
        let w = TAU * f / sr;
        let r = 10f64.powf(-3.0 / (1.5 * (55.0 / f).powf(0.6) * ring_mul * sr));
        [2.0 * r * w.cos(), r * r, a * w.sin()]
    })
}
const BRIDGE_COUPLING: f64 = 0.0036;
const STRING_WEIGHT: [f64; 3] = [1.0, 0.89, 0.65];

/// One of a key's hammered strings: split at the hammer (nut side and bridge side rings in its buffer slot).
#[derive(Clone, Copy, Default)]
struct HString {
    ap: f64,
    lp: f64,
    ys: f64,
    sx: [f64; STIFF_M],
    sy: [f64; STIFF_M],
    /// the nut side's share of the stiffness stages
    nx: [f64; STIFF_M],
    ny: [f64; STIFF_M],
    c: f64,
    b: f64,
    p: f64,
    nb: u64,
    nn: u64,
    /// stiffness stages on the bridge side (the rest, sm - mb, on the nut side)
    mb: usize,
}

/// The felt hammer in flight: position, speed, mass, felt constant, output gain.
#[derive(Clone, Copy, Default)]
struct HammerState {
    xh: f64,
    vh: f64,
    m: f64,
    kk: f64,
    gain: f64,
    active: bool,
}

/// Instrument bodies (Python: BODIES): (frequency Hz, Q, gain) per resonance.
fn body_modes(body: Body) -> &'static [(f64, f64, f64)] {
    match body {
        Body::Guitar => &[(100.0, 10.0, 1.0), (205.0, 14.0, 0.9), (400.0, 10.0, 0.55), (580.0, 10.0, 0.4), (950.0, 6.0, 0.35), (2200.0, 1.5, 0.35)],
        Body::Violin => &[(275.0, 14.0, 0.8), (460.0, 16.0, 1.0), (540.0, 16.0, 0.9), (1000.0, 4.0, 0.4), (2500.0, 1.5, 0.6)],
        Body::Cello => &[(100.0, 12.0, 0.8), (175.0, 14.0, 1.0), (220.0, 14.0, 0.9), (450.0, 6.0, 0.4), (1200.0, 1.5, 0.4)],
        Body::Zither => &[(150.0, 10.0, 0.9), (290.0, 12.0, 0.8), (470.0, 10.0, 0.6), (760.0, 8.0, 0.45), (2000.0, 1.5, 0.35)],
        Body::Box => &[(180.0, 8.0, 1.0), (360.0, 8.0, 0.7), (720.0, 6.0, 0.5), (1400.0, 3.0, 0.35)],
        Body::Soundboard => &[(95.0, 4.0, 0.7), (190.0, 5.0, 0.8), (340.0, 5.0, 0.7), (600.0, 4.0, 0.55), (1100.0, 2.5, 0.45), (2600.0, 1.2, 0.3)],
        Body::None => &[],
    }
}

fn phys_modes(material: Material) -> Vec<(f64, f64, f64)> {
    match material {
        Material::Vibraphone => vec![(1.0, 1.0, 1.0), (4.0, 0.45, 0.6), (10.0, 0.18, 0.4)],
        Material::Bar => vec![(1.0, 1.0, 1.0), (2.756, 0.6, 0.8), (5.404, 0.4, 0.6), (8.933, 0.25, 0.45)],
        Material::Bell => vec![
            (0.5, 0.6, 1.6), (1.0, 1.0, 1.0), (1.2, 0.7, 0.8), (1.5, 0.5, 0.7), (2.0, 0.8, 0.6), (2.5, 0.4, 0.45),
            (3.0, 0.3, 0.35), (4.0, 0.2, 0.3),
        ],
        Material::Glass => vec![(1.0, 1.0, 1.0), (2.32, 0.5, 0.85), (4.25, 0.3, 0.7), (6.63, 0.2, 0.55)],
        Material::Membrane => vec![
            (1.0, 1.0, 1.0), (1.594, 0.7, 0.7), (2.136, 0.55, 0.55), (2.296, 0.5, 0.5), (2.653, 0.4, 0.45),
            (2.918, 0.35, 0.4), (3.156, 0.3, 0.35), (3.501, 0.25, 0.3),
        ],
        Material::Plate => vec![
            (1.0, 1.0, 1.0), (1.58, 0.8, 0.9), (2.31, 0.7, 0.8), (2.93, 0.6, 0.7), (3.65, 0.5, 0.6), (4.31, 0.45, 0.5),
            (5.01, 0.4, 0.45), (5.63, 0.35, 0.4),
        ],
        Material::Marimba => vec![(1.0, 1.0, 1.0), (3.99, 0.35, 0.35), (10.65, 0.12, 0.15)],
    }
}

/// String loop coefficients (N, allpass c, loss-filter b, p); see Python `string_coeffs`.
/// Stiff strings (Python: STIFF_M, STIFF_B, stiff_coeff): allpass stages in the loop stretch the overtones.
const STIFF_M: usize = 32;
/// Python STIFF_REF_HZ, STIFF_LOOP_SHARE: the partial tuned exactly, and the stages' largest share of the loop.
const STIFF_REF_HZ: f64 = 3000.0;
const STIFF_LOOP_SHARE: f64 = 0.5;
/// Python STIFF_REF_MAX: the highest partial used as the reference (the bass).
const STIFF_REF_MAX: i64 = 20;
const STIFF_B: f64 = 0.0016;

fn ap1_delay(a: f64, w: f64) -> f64 {
    let num = (-w.sin()).atan2(a + w.cos());
    let den = (-a * w.sin()).atan2(1.0 + a * w.cos());
    -(num - den) / w
}

/// The stiffness allpass chain for a string at f Hz: (coefficient, stages), (0, 0) = none. Solved at one reference
/// partial, the stages halved until they fit the loop (Python stiff_coeff).
/// The minimum-phase filter giving key q's partials the table's levels (Python: excitation_fir), time-reversed
/// for the history dot product.
fn excitation_fir(table: &[ExcitationKey], q: i64, sr: f64, taps48: f64) -> Vec<f64> {
    use realfft::RealFftPlanner;
    let taps = ((taps48 * sr / 48000.0 + 0.5).floor() as usize).max(16);
    let nfft = 1usize << ((8 * taps) as f64).log2().ceil() as u32;
    let nb = nfft / 2 + 1;
    let f0 = 440.0 * 2f64.powf((q as f64 - 69.0) / 12.0);
    let interp = |e: &ExcitationKey, r: f64| -> f64 {
        let p = &e.points;
        if r <= p[0].0 {
            return p[0].1;
        }
        if r >= p[p.len() - 1].0 {
            return p[p.len() - 1].1;
        }
        let j = p.partition_point(|x| x.0 <= r); // p[j-1].0 <= r < p[j].0
        let (a, b) = (p[j - 1], p[j]);
        a.1 + (r - a.0) * (b.1 - a.1) / (b.0 - a.0)
    };
    let qf = q as f64;
    let last = table.len() - 1;
    let db: Vec<f64> = (0..nb)
        .map(|k| {
            let r = k as f64 * (sr / nfft as f64) / f0;
            if qf <= table[0].key {
                interp(&table[0], r)
            } else if qf >= table[last].key {
                interp(&table[last], r)
            } else {
                let i = (0..table.len()).filter(|&j| table[j].key <= qf).max().unwrap();
                let t = (qf - table[i].key) / (table[i + 1].key - table[i].key);
                (1.0 - t) * interp(&table[i], r) + t * interp(&table[i + 1], r)
            }
        })
        .collect();
    let mut planner = RealFftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(nfft);
    let inv = planner.plan_fft_inverse(nfft);
    let mut spec: Vec<realfft::num_complex::Complex<f64>> =
        db.iter().map(|&d| realfft::num_complex::Complex::new(d * (10f64.ln() / 20.0), 0.0)).collect();
    let mut c = vec![0.0; nfft];
    inv.process(&mut spec, &mut c).unwrap();
    for (k, v) in c.iter_mut().enumerate() {
        *v /= nfft as f64;
        if k >= 1 && k < nfft / 2 {
            *v *= 2.0;
        } else if k > nfft / 2 {
            *v = 0.0;
        }
    }
    let mut cs = fwd.make_output_vec();
    fwd.process(&mut c, &mut cs).unwrap();
    for z in cs.iter_mut() {
        *z = z.exp();
    }
    cs[0].im = 0.0;
    cs[nb - 1].im = 0.0;
    let mut h = vec![0.0; nfft];
    inv.process(&mut cs, &mut h).unwrap();
    let mut out: Vec<f64> = (0..taps)
        .map(|n| h[n] / nfft as f64 * (0.5 - 0.5 * (TAU * (taps + n) as f64 / (2 * taps - 1) as f64).cos()))
        .collect();
    out.reverse();
    out
}

/// A tube's or a bowed string's excitation filters (Python: tube_firs): per velocity layer, onset knot and MIDI key, time-reversed.
struct TubeExc {
    vels: Vec<f64>,
    /// ONSET_KNOTS' length, or 1 without an onset (the held sound only)
    knots: usize,
    taps: usize,
    firs: Vec<Vec<f32>>,
}

impl TubeExc {
    fn new(table: &[ExcitationKey], sr: f64) -> Self {
        let mut vels: Vec<f64> = table.iter().map(|e| e.vel.unwrap_or(1.0)).collect();
        vels.sort_by(f64::total_cmp);
        vels.dedup();
        let knots = if table.iter().any(|e| e.onset.is_some()) { ONSET_KNOTS.len() } else { 1 };
        let tables: Vec<Vec<ExcitationKey>> = vels
            .iter()
            .flat_map(|&vel| (0..knots).map(move |j| (vel, j)))
            .map(|(vel, j)| {
                let layer = table.iter().filter(|e| e.vel.unwrap_or(1.0) == vel);
                layer
                    .map(|e| {
                        let mut e = e.clone();
                        if let Some(row) = e.onset.take().filter(|_| j + 1 < knots).and_then(|o| o.into_iter().nth(j)) {
                            e.points.iter_mut().zip(row).for_each(|(p, d)| p.1 += d);
                        }
                        e
                    })
                    .collect()
            })
            .collect();
        // a trumpet with two layers is 1536 filters: shared out over the cores
        let mut firs: Vec<Vec<f32>> = vec![Vec::new(); tables.len() * 128];
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
        let per = firs.len().div_ceil(workers);
        std::thread::scope(|s| {
            for (w, chunk) in firs.chunks_mut(per).enumerate() {
                let tables = &tables;
                s.spawn(move || {
                    for (i, f) in chunk.iter_mut().enumerate() {
                        let at = w * per + i;
                        let h = excitation_fir(&tables[at / 128], (at % 128) as i64, sr, EXC_TAPS);
                        *f = h.iter().map(|&x| x as f32).collect();
                    }
                });
            }
        });
        Self { vels, knots, taps: firs[0].len(), firs }
    }

    /// Key q's filter at knot j and velocity vel, blended between the layers around it.
    fn blend(&self, q: usize, j: usize, vel: f64, out: &mut [f64]) {
        let hi = self.vels.iter().position(|&x| x >= vel).unwrap_or(self.vels.len() - 1);
        let lo = self.vels.iter().rposition(|&x| x <= vel).unwrap_or(0);
        let f = |l: usize| &self.firs[(l * self.knots + j) * 128 + q];
        let w = if lo == hi { 1.0 } else { ((vel - self.vels[lo]) / (self.vels[hi] - self.vels[lo])).powi(2) };
        for ((o, &a), &b) in out.iter_mut().zip(f(lo)).zip(f(hi)) {
            *o = (1.0 - w) * a as f64 + w * b as f64;
        }
    }

    /// One sample through the key's filters (Python: tube_excite). mem: 2 x PHYS_BUF for the two blended filters,
    /// then the history ring. at: the voice's sample and its last key-down.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, x: f64, mem: &mut [f64], ew: &mut usize, eq: &mut usize, evel: &mut f64, ej: &mut usize, at: (u64, u64), f0: f64, vel: f64, sr: f64) -> f64 {
        let et = self.taps;
        let (i, on) = at;
        let (firs, ring) = mem.split_at_mut(2 * PHYS_BUF);
        let ring = &mut ring[..2 * et];
        if i == 0 {
            ring.fill(0.0);
            *ew = 0;
        }
        if i == on {
            *eq = (69.0 + 12.0 * (f0 / 440.0).log2() + 0.5).floor().clamp(0.0, 127.0) as usize;
            *evel = vel;
            *ej = usize::MAX;
        }
        let t = (i - on) as f64 / sr;
        let j = if self.knots == 1 { 0 } else { ONSET_KNOTS.iter().rposition(|&k| k <= t).unwrap_or(0) };
        let (ha, hb) = firs[..2 * et].split_at_mut(et);
        let blooming = j + 1 < self.knots;
        if j != *ej {
            *ej = j;
            self.blend(*eq, j, *evel, ha);
            if blooming {
                self.blend(*eq, j + 1, *evel, hb);
            }
        }
        ring[*ew] = x;
        ring[*ew + et] = x;
        let past = &ring[*ew + 1..*ew + et + 1];
        let mut s = dot(ha, past);
        if blooming {
            let w = (t - ONSET_KNOTS[j]) / (ONSET_KNOTS[j + 1] - ONSET_KNOTS[j]);
            s += w * (dot(hb, past) - s);
        }
        *ew = (*ew + 1) % et;
        s
    }
}

/// A dot product in eight lanes, so it vectorizes.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f64>() + rest
}

fn stiff_coeff(f: f64, stiffness: f64, sr: f64, curve: (f64, f64)) -> (f64, usize) {
    if stiffness <= 0.0 {
        return (0.0, 0);
    }
    let bb = (STIFF_B * stiffness * stiffness * ((f / 261.63).powf(curve.0) + curve.1 * (65.4 / f).powi(2))).min(0.05);
    let hz = |nr: f64| nr * f * ((1.0 + bb * nr * nr) / (1.0 + bb)).sqrt();
    let mut nr = ((STIFF_REF_HZ / f + 0.5) as i64).clamp(2, STIFF_REF_MAX) as f64;
    while nr > 2.0 && hz(nr) >= 0.45 * sr {
        nr -= 1.0;
    }
    if hz(nr) >= 0.45 * sr {
        return (0.0, 0);
    }
    let w1 = TAU * f / sr;
    let wn = TAU * hz(nr) / sr;
    let want = sr / f * (((1.0 + bb) / (1.0 + bb * nr * nr)).sqrt() - 1.0);
    let mut m = STIFF_M;
    loop {
        let (mut lo, mut hi) = (-0.99, 0.0);
        for _ in 0..40 {
            let a = 0.5 * (lo + hi);
            if m as f64 * (ap1_delay(a, wn) - ap1_delay(a, w1)) < want {
                lo = a;
            } else {
                hi = a;
            }
        }
        let a = 0.5 * (lo + hi);
        if m == 1 || m as f64 * ap1_delay(a, w1) <= STIFF_LOOP_SHARE * sr / f {
            return (a, m);
        }
        m /= 2;
    }
}

/// `extra`: other delay in the loop at f (stiffness allpasses), taken off the delay line
fn string_coeffs(f: f64, ring_s: f64, bright: f64, extra: f64, sr: f64) -> (usize, f64, f64, f64) {
    let w = TAU * f / sr;
    let cw = w.cos();
    let t = 10f64.powf(-3.0 / (f * ring_s)).min(STRING_DC_MAX);
    let (a, b) = (t * t - STRING_DC_MAX * STRING_DC_MAX, 2.0 * (STRING_DC_MAX * STRING_DC_MAX - t * t * cw));
    let p_cap = (b - (b * b - 4.0 * a * a).max(0.0).sqrt()) / (-2.0 * a);
    let (lo, hi) = STRING_RING4;
    let r = lo * (hi / lo).powf(bright);
    let r2 = 10f64.powf(-6.0 / (f * ring_s) * (1.0 / r - 1.0));
    let c4 = (4.0 * w).min(PI).cos();
    let m = (cw - r2 * c4) / (1.0 - r2);
    let p = if m > 1.0 { m - (m * m - 1.0).sqrt() } else { p_cap }.min(p_cap);
    let gain = t * (1.0 - 2.0 * p * cw + p * p).sqrt();
    let total = sr / f - (p * w.sin()).atan2(1.0 - p * cw) / w - extra;
    let n = (total - 0.5).floor().max(1.0);
    let d = total - n;
    let c = (1.0 - d) / (1.0 + d);
    let pd = ((1.0 - c * c) * w.sin()).atan2(2.0 * c + (1.0 + c * c) * cw) / w;
    let d = (d + (d - pd)).clamp(0.05, 1.95);
    (n as usize, (1.0 - d) / (1.0 + d), gain, p)
}

/// One excitation: a pluck or strike from a key-down, or a bow while the key is held.
#[derive(Clone, Copy, Default)]
struct Burst {
    on: bool,
    bow: bool,
    k: u64,
    len: u64,
    /// strike: pulse length (0 = noise)
    strike: u64,
    ord: u64,
    /// exciter lowpass coefficient, and its state for the burst and for its delayed copy
    a: f64,
    lp1: f64,
    lp2: f64,
    /// string: the pick position's reflection, `lag` samples later (0 = none)
    lag: u64,
    scale: f64,
}

impl Burst {
    /// `hard`: the hardness at key-down (modulatable: velocity -> a harder hammer)
    fn new(ps: &PhysSpec, f0: f64, pos: f64, hard: f64, ord: u64, sr: f64) -> Self {
        let round = |x: f64| (x + 0.5).floor() as u64;
        let mut b = Burst { on: true, ord, a: 0.9 * (1.0 - hard), ..Default::default() };
        match ps.exciter {
            Exciter::Strike => {
                let t = round(sr * (0.0005 + 0.004 * (1.0 - hard))).max(2);
                b.strike = t;
                b.len = t;
                b.scale = if ps.string {
                    1.0
                } else {
                    1.0 / (0..t).map(|k| (PI * (k as f64 + 0.5) / t as f64).sin()).sum::<f64>()
                };
            }
            Exciter::Pluck => {
                let l = if ps.string { round(sr / f0) } else { round(sr * 0.003) }.max(2);
                b.len = l;
                b.scale = if ps.string { 1.0 } else { 1.0 / (l as f64).sqrt() };
            }
            Exciter::Bow | Exciter::Friction | Exciter::Hammer | Exciter::Reed | Exciter::Jet | Exciter::Lips => {
                b.bow = true;
                b.len = u64::MAX;
                b.scale = if ps.string {
                    BOW_GAIN * (1.0 - 10f64.powf(-3.0 / (f0 * ps.decay_s)))
                } else {
                    (1.0 - 10f64.powf(-6.0 / (ps.decay_s * sr))).sqrt()
                };
            }
        }
        if ps.string {
            b.lag = round(pos.min(1.0 - pos) * sr / f0).max(1);
        }
        b.scale *= ps.gain;
        b
    }

    fn raw(&self, k: u64, lp: &mut f64, seed: i64, tag: u64) -> f64 {
        if self.strike > 0 {
            if k < self.strike { (PI * (k as f64 + 0.5) / self.strike as f64).sin() } else { 0.0 }
        } else {
            *lp = (1.0 - self.a) * hash_uniform(seed, tag, self.ord, k as i64) + self.a * *lp;
            *lp
        }
    }

    fn next(&mut self, seed: i64, tag: u64) -> f64 {
        let k = self.k;
        let mut lp1 = self.lp1;
        let x = self.raw(k, &mut lp1, seed, tag);
        self.lp1 = lp1;
        let mut d = 0.0;
        if self.lag > 0 && k >= self.lag {
            let mut lp2 = self.lp2;
            d = self.raw(k - self.lag, &mut lp2, seed, tag);
            self.lp2 = lp2;
        }
        self.k += 1;
        if self.k >= self.len {
            self.on = false;
        }
        (x - d) * self.scale
    }
}

#[derive(Clone, Copy)]
struct PhysState {
    key: [f64; 4],
    n: usize,
    c: f64,
    b: f64,
    p: f64,
    ap: f64,
    lp: f64,
    co: [[f64; 3]; MAX_MODES],
    y1: [f64; MAX_MODES],
    y2: [f64; MAX_MODES],
    /// body resonances: transposed direct form II state (as scipy's lfilter)
    bz: [[f64; 2]; MAX_BODY],
    /// friction bow: speed, and the delay split at the bow (bridge side, nut side)
    bow_v: f64,
    nb: u64,
    nn: u64,
    bursts: [Burst; 2],
    tb: TubeState,
    /// stiff string: allpass coefficient and the stages' input/output; the stiffness the last key-down set, and the
    /// one `sa` was solved for
    sa: f64,
    sm: usize,
    sq: i64,
    stf: f64,
    sstf: f64,
    /// hammer: the strings' detune the last key-down set (cents) and their frequency ratios
    det: f64,
    ratios: [f64; 3],
    sx: [f64; STIFF_M],
    sy: [f64; STIFF_M],
    hs: [HString; 3],
    hm: HammerState,
    by1: [f64; BOARD_N],
    by2: [f64; BOARD_N],
    /// hammer excitation: the history ring's write index, samples left to filter, the key's filter
    ew: usize,
    eleft: usize,
    eq: usize,
    /// tube excitation: the velocity at the last key-down, and the onset knot its blended filters are for
    evel: f64,
    ej: usize,
}

impl Default for PhysState {
    fn default() -> Self {
        Self {
            key: [f64::NAN; 4],
            n: 1,
            c: 0.0,
            b: 0.0,
            p: 0.0,
            ap: 0.0,
            lp: 0.0,
            co: [[0.0; 3]; MAX_MODES],
            y1: [0.0; MAX_MODES],
            y2: [0.0; MAX_MODES],
            bz: [[0.0; 2]; MAX_BODY],
            bow_v: 0.0,
            nb: 1,
            nn: 1,
            bursts: [Burst::default(); 2],
            tb: TubeState::default(),
            sa: 0.0,
            sm: 0,
            sq: i64::MIN,
            stf: f64::NAN,
            sstf: f64::NAN,
            det: f64::NAN,
            ratios: [1.0; 3],
            hs: [HString::default(); 3],
            hm: HammerState::default(),
            ew: 0,
            eleft: 0,
            eq: 0,
            evel: 1.0,
            ej: usize::MAX,
            by1: [0.0; BOARD_N],
            by2: [0.0; BOARD_N],
            sx: [0.0; STIFF_M],
            sy: [0.0; STIFF_M],
        }
    }
}

// ------------------------------------------------------------------ compiled patch

enum OscKind {
    /// `pw`: Some(pulse width) for va pulse (position follows pulse-width modulation)
    Table { position: f64, pw: Option<f64>, modulatable_position: bool },
    Fm { carrier_ratio: f64, mod_ratio: f64, mod_fixed_hz: f64, index: f64, feedback: f64 },
    Noise { color: NoiseColor, stereo: bool },
    Phys(PhysSpec),
    Granular(GranSpec),
    Sampler(Arc<Vec<CZone>>),
}

#[derive(Clone, Copy, PartialEq)]
enum NoiseColor {
    White,
    Pink,
    Brown,
}

struct CompiledOsc {
    kind: OscKind,
    level_db: f64,
    pan: f64,
    /// semitones + cents relative to the note (or to fixed_hz)
    offset: f64,
    fixed_midi: Option<f64>,
    unison: usize,
    /// 2^(detune/12): unison frequency ratios
    ratios: [f64; MAX_UNISON],
    detune_cents: f64,
    spreads: [f64; MAX_UNISON],
    /// pan gains per unison voice (incl. 1/sqrt(unison)) when the pan isn't modulated
    gains: [(f64, f64); MAX_UNISON],
    ugain: f64,
    level: f64,
    random_phase: bool,
    amp_env: Option<Envelope>,
    /// per MIDI note (or a single entry for fixed pitch)
    tables: Option<NoteTables>,
    audible: bool,
    /// earlier oscillators (0-based) for cross FM, ring mod and hard sync
    fm_from: Option<usize>,
    fm_amount: f64,
    ring_with: Option<usize>,
    ring_amount: f64,
    sync_to: Option<usize>,
    /// a later oscillator cross-modulates, ring-modulates or syncs to this one
    is_source: bool,    /// audible, and neither modulated by nor a source for another oscillator
    plain: bool,
}

/// Self-modulation depth (radians) at FM feedback 1 (Python: FM_FEEDBACK_SCALE).
const FM_FEEDBACK_SCALE: f64 = 2.5;

#[derive(Clone, Copy, PartialEq)]
enum FilterMode {
    Biquad,
    Ladder,
    Comb,
    Formant,
}

#[derive(Clone, Copy, PartialEq)]
enum FilterKind {
    Lowpass,
    Highpass,
    Bandpass,
    Notch,
}

struct CompiledFilter {
    kind: FilterKind,
    slope24: bool,
    cutoff_hz: f64,
    resonance: f64,
    drive: Option<f64>,
    drive_db: f64,
    key_track: f64,
    mode: FilterMode,
    vowel: f64,
    /// filter FM source oscillator (0-based) and depth (octaves)
    fm_from: Option<usize>,
    fm_amount: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum LfoShape {
    Sine,
    Triangle,
    Saw,
    Square,
    SampleHold,
    SmoothRandom,
}

struct CompiledLfo {
    shape: LfoShape,
    rate_hz: f64,
    sync_beats: Option<f64>,
    phase: f64,
    fade_in_s: f64,
    retrigger: bool,
}

#[derive(Clone, Copy)]
struct Route {
    src: usize,
    tgt: usize,
    amount: f64,
    via: usize,
    quantize: bool,
    /// curve points (x, y), the first `ncurve` used (0 = none)
    curve: [(f64, f64); MAX_CURVE],
    ncurve: usize,
}

const MAX_CURVE: usize = 8;

impl Route {
    /// The source through the curve: straight lines between points, flat beyond the ends (numpy's interp).
    #[inline]
    fn shaped(&self, x: f64) -> f64 {
        let c = &self.curve[..self.ncurve];
        if x <= c[0].0 {
            return c[0].1;
        }
        if x >= c[self.ncurve - 1].0 {
            return c[self.ncurve - 1].1;
        }
        let j = c.iter().rposition(|p| p.0 <= x).unwrap_or(0);
        let slope = (c[j + 1].1 - c[j].1) / (c[j + 1].0 - c[j].0);
        slope * (x - c[j].0) + c[j].1
    }

    #[inline]
    fn value(&self, src: &[f64]) -> f64 {
        let s = if self.ncurve > 0 { self.shaped(src[self.src]) } else { src[self.src] };
        let x = self.amount * s * src[self.via];
        if self.quantize {
            (x + 0.5).floor()
        } else {
            x
        }
    }
}

/// A macro or a free-running LFO moving an effect parameter.
#[derive(Clone, Copy)]
struct FxRoute {
    fx: usize,
    param: usize,
    mac: usize,
    /// free LFO source (then `mac` is unused)
    lfo: Option<usize>,
    amount: f64,
    /// scaling macro, if any
    via: Option<usize>,
}

pub struct CompiledPatch {
    pub patch: Patch,
    pub unsupported: Vec<String>,
    arp: Option<CompiledArp>,
    /// pitch (fractional MIDI note) each key plays: the tuning
    key_pitch: [f64; 128],
    /// keys per octave / period of the tuning (arp octaves)
    period_keys: i32,
    /// chord memory offsets ([0] when off)
    chord: [i32; MAX_CHORD],
    chord_len: usize,
    oscs: Vec<CompiledOsc>,
    filters: Vec<CompiledFilter>,
    lfos: Vec<CompiledLfo>,
    routes: Vec<Route>,
    /// which targets have any route (skip work for the rest)
    modded: [bool; N_TGT],
    mono: bool,
    legato: bool,
    glide_tau: f64,
    glide_always: bool,
    /// decay/release multipliers per envelope slot (amp, env1, env2, osc envelopes)
    /// some route changes this envelope's times (amp, env1, env2) / this LFO's rate
    env_time_modded: [bool; 3],
    /// per envelope: the summed amounts of release_velocity -> its release time (applied at key-up)
    relv_env: [f64; 3],
    lfo_rate_modded: [bool; MAX_LFOS],
    any_retrig_rate: bool,
    /// both filters hear the oscillators; outputs blended by filter_mix
    parallel: bool,
    filter_mix: f64,
    env1: Option<Envelope>,
    env2: Option<Envelope>,
    /// effect chain with its buffers (a new patch starts with fresh, silent effects)
    fx: Vec<Fx>,
    fx_routes: Vec<FxRoute>,
    /// live granular oscillators' input buffers
    live: Vec<LiveRing>,
    /// an LFO moves an effect parameter: effects update on the FX_GRID instead of when knobs move
    fx_lfo: bool,
    /// macro knob positions when the preset loads
    pub macro_defaults: [f64; MAX_MACROS],
    /// samples a voice lives after key-up for its release zones (Python: release_tail)
    release_tail: u64,
}

impl CompiledPatch {
    pub fn name(&self) -> &str {
        &self.patch.name
    }

    /// Set the effects' modulated parameters for these macro values.
    fn modulate_fx(&mut self, macros: &[f64; MAX_MACROS], sr: f64) {
        modulate_fx(&mut self.fx, &self.fx_routes, macros, &[0.0; MAX_LFOS], sr);
    }
}

/// Effect parameters moved by LFOs update on this absolute sample grid (Python `FX_GRID`).
const FX_GRID: u64 = 64;

fn modulate_fx(fx: &mut [Fx], routes: &[FxRoute], macros: &[f64; MAX_MACROS], lfo: &[f64; MAX_LFOS], sr: f64) {
    if routes.is_empty() {
        return;
    }
    let mut d = [[0.0f64; N_FX_PARAMS]; 8];
    for r in routes {
        let src = r.lfo.map_or(macros[r.mac], |l| lfo[l]);
        d[r.fx][r.param] += r.amount * src * r.via.map_or(1.0, |v| macros[v]);
    }
    for (i, f) in fx.iter_mut().enumerate() {
        if routes.iter().any(|r| r.fx == i) {
            f.modulate(d[i], sr);
        }
    }
}

fn pitch_headroom(p: &Patch, osc_index: usize, detune_cents: f64) -> f64 {
    let key = format!("osc{}.pitch", osc_index + 1);
    let mods: f64 = p
        .modulation
        .iter()
        .filter(|m| m.target == "pitch" || m.target == key)
        .map(|m| m.amount.abs() * m.headroom_scale())
        .sum();
    let det_key = format!("osc{}.detune", osc_index + 1);
    let det_mods: f64 = p.modulation.iter().filter(|m| m.target == det_key).map(|m| m.amount.abs() * m.headroom_scale()).sum();
    let detune_cents = detune_cents + det_mods;
    // bends within 2 semitones fold their extra harmonics above ~21 kHz (inaudible): no headroom for those
    mods + detune_cents / 200.0 + (p.voice.bend_range - 2.0).max(0.0)
}

fn parse_source(s: &str) -> Option<usize> {
    Some(match s {
        "amp_env" => S_AMP,
        "env1" => S_ENV1,
        "env2" => S_ENV2,
        "velocity" => S_VEL,
        "key" => S_KEY,
        "note_random" => S_RAND,
        "note_random2" => S_RAND2,
        "note_random3" => S_RAND2 + 1,
        "mod_wheel" => S_WHEEL,
        "aftertouch" => S_AT,
        "slide" => S_SLIDE,
        "release_velocity" => S_RELV,
        _ if s.starts_with("macro") => {
            let n: usize = s.strip_prefix("macro")?.parse().ok()?;
            if !(1..=MAX_MACROS).contains(&n) {
                return None;
            }
            S_MACRO + n - 1
        }
        _ => {
            let n: usize = s.strip_prefix("lfo")?.parse().ok()?;
            if !(1..=MAX_LFOS).contains(&n) {
                return None;
            }
            n - 1
        }
    })
}

fn parse_target(t: &str) -> Option<usize> {
    if t == "filter_mix" {
        return Some(T_FILTER_MIX);
    }
    match t {
        "pitch" => return Some(T_PITCH),
        "amp.level" => return Some(T_AMP_LEVEL),
        "amp.pan" => return Some(T_AMP_PAN),
        _ => {}
    }
    let (head, param) = t.split_once('.')?;
    if let Some(n) = head.strip_prefix("osc") {
        let i: usize = n.parse().ok()?;
        if !(1..=MAX_OSCS).contains(&i) {
            return None;
        }
        let k = match param {
            "pitch" => O_PITCH,
            "level" => O_LEVEL,
            "pan" => O_PAN,
            "pulse_width" => O_PW,
            "position" => O_POS,
            "index" => O_INDEX,
            "feedback" => O_FB,
            "fm" => O_XFM,
            "ring" => O_RING,
            "detune" => O_DET,
            "brightness" => O_BRIGHT,
            "decay" => O_DECAY,
            "hardness" => O_HARD,
            "density" => O_DENS,
            "grain" => O_GRAIN,
            "freeze" => O_FREEZE,
            "stiffness" => O_STIFF,
            _ => return None,
        };
        return Some(T_OSC + (i - 1) * OSC_T + k);
    }
    if let Some(n) = head.strip_prefix("filter") {
        let i: usize = n.parse().ok()?;
        if !(1..=MAX_FILTERS).contains(&i) {
            return None;
        }
        let k = match param {
            "cutoff" => 0,
            "resonance" => 1,
            "drive" => 2,
            "vowel" => 3,
            "fm" => 4,
            _ => return None,
        };
        return Some(T_FILTER + (i - 1) * FILT_T + k);
    }
    let env = match head {
        "amp_env" => Some(0),
        "env1" => Some(1),
        "env2" => Some(2),
        _ => None,
    };
    if let Some(e) = env {
        let k = match param {
            "attack" => 0,
            "decay" => 1,
            "release" => 2,
            _ => return None,
        };
        return Some(T_ENVT + e * 3 + k);
    }
    if let (Some(n), "rate") = (head.strip_prefix("lfo"), param) {
        let i: usize = n.parse().ok()?;
        return (1..=MAX_LFOS).contains(&i).then(|| T_LFO_RATE + i - 1);
    }
    None
}

/// Build everything the audio thread needs. Allocates; call off the audio thread.
pub fn compile(patch: Patch, sr: f32) -> CompiledPatch {
    let mut oscs = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for (oi, osc) in patch.oscillators.iter().take(MAX_OSCS).enumerate() {
        let (common, kind, table_spec) = match osc {
            Oscillator::Va { common, wave, pulse_width } => {
                let pw = *pulse_width as f64;
                let (name, positions, pos, pwo) = match wave.as_str() {
                    "pulse" => ("pwm", tables::all_positions(), pw_to_position(pw), Some(pw)),
                    "sine" => ("basic", vec![0.0], 0.0, None),
                    "triangle" => ("basic", vec![1.0 / 3.0], 0.0, None),
                    "square" => ("basic", vec![1.0], 0.0, None),
                    _ => ("basic", vec![2.0 / 3.0], 0.0, None),
                };
                (common, OscKind::Table { position: pos, pw: pwo, modulatable_position: false }, Some((name.to_string(), positions)))
            }
            Oscillator::Wavetable { common, table, position } => (
                common,
                OscKind::Table { position: *position as f64, pw: None, modulatable_position: true },
                Some((table.clone(), tables::all_positions())),
            ),
            Oscillator::Fm { common, carrier_ratio, mod_ratio, mod_fixed_hz, index, feedback } => (
                common,
                OscKind::Fm {
                    carrier_ratio: *carrier_ratio as f64,
                    mod_ratio: *mod_ratio as f64,
                    mod_fixed_hz: *mod_fixed_hz as f64,
                    index: *index as f64,
                    feedback: *feedback as f64,
                },
                None,
            ),
            Oscillator::Physical { common, model, exciter, material, decay_s, brightness, position, hardness, body, body_size, body_mix, breath_noise, bow_noise, stiffness, strings, string_detune_cents, thump, tongue, excitation, tune } => {
                let srf = sr as f64;
                let body: Vec<[f64; 4]> = if *body_mix > 0.0 {
                    body_modes(*body)
                        .iter()
                        .map(|&(f, q, g)| (f / *body_size, q, g))
                        .filter(|&(f, _, _)| f < 0.45 * srf)
                        .map(|(f, q, g)| {
                            let w = TAU * f / srf;
                            let alpha = w.sin() / (2.0 * q);
                            let a0 = 1.0 + alpha;
                            [alpha / a0, -2.0 * w.cos() / a0, (1.0 - alpha) / a0, g]
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let string = *model == PhysModel::String;
                let exciter = match exciter {
                    PhysExciter::Strike => Exciter::Strike,
                    PhysExciter::Bow => Exciter::Bow,
                    PhysExciter::Pluck => Exciter::Pluck,
                    PhysExciter::Friction => Exciter::Friction,
                    PhysExciter::Hammer => Exciter::Hammer,
                    PhysExciter::Reed => Exciter::Reed,
                    PhysExciter::Jet => Exciter::Jet,
                    PhysExciter::Lips => Exciter::Lips,
                };
                let blown = matches!(exciter, Exciter::Reed | Exciter::Jet | Exciter::Lips);
                // per loudness and through the onset: always for tubes, for a bow when its table says so
                let shaped = |t: &Vec<ExcitationKey>| !t.is_empty() && (blown || matches!(exciter, Exciter::Friction) && t.iter().any(|e| e.vel.is_some() || e.onset.is_some()));
                let string = string && !blown;
                let string = string || matches!(exciter, Exciter::Friction | Exciter::Hammer); // strings only (the validator says so)
                let modes = phys_modes(*material);
                let mut gain = match (string, exciter) {
                    (true, Exciter::Pluck) => 3.0,
                    (true, Exciter::Strike) => 2.0,
                    (true, Exciter::Bow) => 6.0,
                    (false, Exciter::Pluck) => 6.0,
                    (false, Exciter::Strike) => 2.5,
                    (false, Exciter::Bow) => 1.5,
                    (_, Exciter::Friction) => FRICTION_GAIN,
                    (_, Exciter::Hammer) => HAMMER_GAIN,
                    (_, Exciter::Reed | Exciter::Jet | Exciter::Lips) => 1.0,
                };
                if !string && !blown {
                    gain /= modes.iter().map(|m| m.1 * m.1).sum::<f64>().sqrt();
                }
                let spec = PhysSpec {
                    string,
                    exciter,
                    modes,
                    decay_s: *decay_s,
                    brightness: *brightness,
                    position: *position,
                    hardness: *hardness,
                    gain,
                    body_mix: if body.is_empty() { 0.0 } else { *body_mix },
                    body,
                    breath_noise: *breath_noise,
                    tongue: *tongue,
                    bow_noise: *bow_noise,
                    stiffness: *stiffness,
                    hk: {
                        let t = tune.unwrap_or_default();
                        HammerConsts {
                            mass: t.mass.unwrap_or(HAMMER_MASS),
                            t: t.t.unwrap_or(HAMMER_T),
                            p: t.p.unwrap_or(HAMMER_P),
                            v: (t.v_lo.unwrap_or(HAMMER_V.0), t.v_hi.unwrap_or(HAMMER_V.1)),
                            coupling: t.coupling.unwrap_or(BRIDGE_COUPLING),
                            w: [STRING_WEIGHT[0], t.w2.unwrap_or(STRING_WEIGHT[1]), t.w3.unwrap_or(STRING_WEIGHT[2])],
                            knock: t.knock.unwrap_or(HAMMER_KNOCK),
                            stiff: (t.stiff_exp.unwrap_or(STIFF_CURVE.0), t.stiff_bass.unwrap_or(STIFF_CURVE.1)),
                            board: t.board.unwrap_or(if *thump > 0.0 { *thump * THUMP_GAIN } else { BOARD_GAIN }),
                            bco: board_coeffs(t.board_ring.unwrap_or(if *thump > 0.0 { THUMP_RING } else { BOARD_RING }), sr as f64),
                        }
                    },
                    strings: (*strings).clamp(1, 3) as usize,
                    det_c: *string_detune_cents,
                    texc: excitation.as_ref().filter(|t| shaped(t)).map(|t| TubeExc::new(t, srf)),
                    exc: match excitation {
                        Some(t) if !t.is_empty() && !shaped(t) => {
                            let taps = if matches!(exciter, Exciter::Friction) { FRICTION_EXC_TAPS } else { EXC_TAPS };
                            (0..128).map(|q| excitation_fir(t, q, srf, taps)).collect()
                        }
                        _ => Vec::new(),
                    },
                };
                (common, OscKind::Phys(spec), None)
            }
            Oscillator::Granular { common, table, sample, source, sample_root, live_input, input_seconds, position, density_hz, grain_ms, jitter, pitch_spread, pitch_snap, position_spread, pan_spread, shape, .. } => {
                let smp = match source {
                    Some(src) => Some(Arc::new(source_recording(src, sr))),
                    None => sample.as_ref().and_then(|id| match samples::load(id) {
                        Ok(d) => Some(d),
                        Err(e) => {
                            missing.push(e); // falls back to the table
                            None
                        }
                    }),
                };
                let tables = if smp.is_some() || *live_input { None } else { Some((table.clone(), tables::all_positions())) };
                (
                common,
                OscKind::Granular(GranSpec {
                    live: live_input.then(|| (*input_seconds * sr as f64 + 0.5).floor() as usize),
                    sample: smp,
                    root: source.as_ref().map_or(*sample_root, |s| s.note as f64),
                    position: *position,
                    density: *density_hz,
                    grain_ms: *grain_ms,
                    jitter: *jitter,
                    pitch_spread: *pitch_spread,
                    snap: *pitch_snap,
                    position_spread: *position_spread,
                    pan_spread: *pan_spread,
                    rise: (0.5 * (1.0 - *shape)).max(0.02),
                }),
                tables,
                )
            }
            Oscillator::Sampler { common, instrument, zones, source } => {
                // load the samples now (never on the audio thread); a missing one drops its zones, with a notice
                let zones: Vec<crate::patch::SampleZoneDef> = match (zones, instrument) {
                    (Some(z), _) => z.clone(),
                    (None, Some(id)) => samples::load_zones(id).unwrap_or_else(|e| {
                        missing.push(match source {
                            Some(_) => format!("{e}: ask your agent to fetch_samples (the preset says where to download the pack)"),
                            None => e,
                        });
                        Vec::new()
                    }),
                    (None, None) => Vec::new(),
                };
                let mut cz = Vec::with_capacity(zones.len());
                for z in &zones {
                    // straight-through zones stream past their head; looping ones are read anywhere: whole
                    let load = if z.loop_mode == "none" { samples::load_stream } else { samples::load };
                    let data = match load(&z.sample) {
                        Ok(d) => d,
                        Err(e) => {
                            if !missing.contains(&e) {
                                missing.push(e);
                            }
                            continue;
                        }
                    };
                    let le = (z.loop_end as usize).min(data.frames);
                    let looping = z.loop_mode != "none" && le > z.loop_start as usize;
                    cz.push(CZone {
                        rate: data.sr / sr as f64,
                        root: z.root,
                        lo_key: z.lo_key,
                        hi_key: z.hi_key,
                        lo_vel: z.lo_vel,
                        hi_vel: z.hi_vel,
                        tune: z.tune_cents / 100.0,
                        gain: db(z.gain_db),
                        pan: z.pan,
                        keytrack: z.keytrack,
                        offset: z.offset as f64,
                        mode: match (looping, z.loop_mode.as_str()) {
                            (false, _) => LOOP_NONE,
                            (true, "sustain") => LOOP_SUSTAIN,
                            _ => LOOP_FORWARD,
                        },
                        ls: if looping { z.loop_start as f64 } else { 0.0 },
                        le: if looping { le as f64 } else { 0.0 },
                        rand_lo: z.rand_lo,
                        rand_hi: z.rand_hi,
                        seq_len: z.seq_length.max(1) as u64,
                        seq_pos: z.seq_position.max(1) as u64,
                        release: z.trigger == "release",
                        gain_db: z.gain_db,
                        rt_decay: z.rt_decay,
                        data,
                    });
                }
                (common, OscKind::Sampler(Arc::new(cz)), None)
            }
            Oscillator::Noise { color, level_db, pan, stereo, amp_env } => {
                let c = match color.as_str() {
                    "pink" => NoiseColor::Pink,
                    "brown" => NoiseColor::Brown,
                    _ => NoiseColor::White,
                };
                oscs.push(CompiledOsc {
                    kind: OscKind::Noise { color: c, stereo: *stereo },
                    level_db: *level_db as f64,
                    pan: *pan as f64,
                    offset: 0.0,
                    fixed_midi: None,
                    unison: 1,
                    ratios: [1.0; MAX_UNISON],
                    detune_cents: 0.0,
                    spreads: [0.0; MAX_UNISON],
                    gains: [pan_gains(*pan as f64); MAX_UNISON],
                    ugain: 1.0,
                    level: db(*level_db as f64),
                    random_phase: false,
                    amp_env: amp_env.clone(),
                    tables: None,
                    audible: true,
                    fm_from: None,
                    fm_amount: 0.0,
                    ring_with: None,
                    ring_amount: 0.0,
                    sync_to: None,
                    is_source: false,
                    plain: true,
                });
                continue;
            }
        };
        let phys = matches!(kind, OscKind::Phys(_) | OscKind::Granular(_) | OscKind::Sampler(_)); // one voice, no phase
        let u = if phys { 1 } else { (common.unison.voices as usize).clamp(1, MAX_UNISON) };
        let mut detunes = [0.0; MAX_UNISON];
        let mut spreads = [0.0; MAX_UNISON];
        for i in 0..u {
            if u > 1 {
                // np.linspace(-x/2, x/2, u) / 100 and np.linspace(-s, s, u)
                let fr = i as f64 / (u - 1) as f64;
                let d = common.unison.detune_cents as f64 / 2.0;
                detunes[i] = (-d + fr * (2.0 * d)) / 100.0;
                let s = common.unison.spread as f64;
                spreads[i] = -s + fr * (2.0 * s);
            }
        }
        let offset = common.semitones as f64 + common.cents as f64 / 100.0;
        let fixed_midi = common.fixed_hz.map(|f| hz_to_midi(f as f64));
        let headroom = pitch_headroom(&patch, oi, common.unison.detune_cents);
        let tables = table_spec.map(|(name, positions)| {
            // a patch's own table by name (wavetable and granular oscillators; VA names are built-ins)
            let custom = match osc {
                Oscillator::Wavetable { .. } | Oscillator::Granular { .. } => {
                    patch.wavetables.iter().find(|t| t.name == name).map(|t| t.spectra()).filter(|s| s.len() >= 2)
                }
                _ => None,
            };
            let build_for = |base_midi: f64| -> NoteTable {
                // Python rounds the base frequency to 3 decimals before building
                let f0 = (midi_to_hz(base_midi) * 1000.0).round() / 1000.0;
                match &custom {
                    Some(s) => tables::build_custom(s, f0, sr as f64, headroom),
                    None => tables::build(&name, &positions, f0, sr as f64, headroom),
                }
            };
            let v: Vec<NoteTable> = match fixed_midi {
                Some(m) => vec![build_for(m + offset)],
                None => (0..128).map(|n| build_for(n as f64 + offset)).collect(),
            };
            Arc::new(v)
        });
        oscs.push(CompiledOsc {
            kind,
            level_db: common.level_db as f64,
            pan: common.pan as f64,
            offset,
            fixed_midi,
            unison: u,
            ratios: std::array::from_fn(|i| 2f64.powf(detunes[i] / 12.0)),
            detune_cents: common.unison.detune_cents as f64,
            spreads,
            gains: std::array::from_fn(|i| {
                let (gl, gr) = pan_gains(common.pan as f64 + spreads[i]);
                let ug = 1.0 / (u as f64).sqrt();
                (gl * ug, gr * ug)
            }),
            ugain: 1.0 / (u as f64).sqrt(),
            level: db(common.level_db as f64),
            random_phase: common.random_phase,
            amp_env: common.amp_env.clone(),
            tables,
            audible: common.audible,
            // sources must be earlier oscillators (the validator says so); anything else is ignored
            fm_from: common.fm_from.filter(|&k| !phys && (1..=oi).contains(&k)).map(|k| k - 1),
            fm_amount: common.fm_amount as f64,
            ring_with: common.ring_with.filter(|&k| (1..=oi).contains(&k)).map(|k| k - 1),
            ring_amount: common.ring_amount as f64,
            sync_to: common.sync_to.filter(|&k| !phys && (1..=oi).contains(&k)).map(|k| k - 1),
            is_source: false,
            plain: true,
        });
    }
    // sync needs a table destination and an unsynced source
    for i in 0..oscs.len() {
        if let Some(k) = oscs[i].sync_to {
            if !matches!(oscs[i].kind, OscKind::Table { .. })
                || oscs[k].sync_to.is_some()
                || matches!(oscs[k].kind, OscKind::Noise { .. } | OscKind::Phys(_) | OscKind::Granular(_) | OscKind::Sampler(_))
            {
                oscs[i].sync_to = None;
            }
        }
        for src in [oscs[i].fm_from, oscs[i].ring_with].into_iter().flatten() {
            if matches!(oscs[src].kind, OscKind::Noise { .. } | OscKind::Granular(_) | OscKind::Sampler(_)) {
                oscs[i].fm_from = oscs[i].fm_from.filter(|&k| k != src);
                oscs[i].ring_with = oscs[i].ring_with.filter(|&k| k != src);
            }
        }
        for src in [oscs[i].fm_from, oscs[i].ring_with, oscs[i].sync_to].into_iter().flatten() {
            oscs[src].is_source = true;
        }
    }


    let filters = patch
        .filters
        .iter()
        .take(MAX_FILTERS)
        .map(|f| CompiledFilter {
            kind: match f.kind.as_str() {
                "highpass" => FilterKind::Highpass,
                "bandpass" => FilterKind::Bandpass,
                "notch" => FilterKind::Notch,
                _ => FilterKind::Lowpass,
            },
            slope24: f.slope_db != 12,
            cutoff_hz: f.cutoff_hz as f64,
            resonance: f.resonance as f64,
            drive: (f.drive_db > 0.0).then(|| db((f.drive_db as f64).min(48.0))),
            drive_db: f.drive_db as f64,
            key_track: f.key_track as f64,
            mode: match f.kind.as_str() {
                "ladder" => FilterMode::Ladder,
                "comb" => FilterMode::Comb,
                "formant" => FilterMode::Formant,
                _ => FilterMode::Biquad,
            },
            vowel: f.vowel as f64,
            fm_from: f
                .fm_from
                .filter(|&k| (1..=patch.oscillators.len().min(MAX_OSCS)).contains(&k) && matches!(f.kind.as_str(), "ladder" | "comb"))
                .map(|k| k - 1),
            fm_amount: f.fm_amount as f64,
        })
        .collect::<Vec<_>>();
    for f in &filters {
        if let Some(k) = f.fm_from {
            oscs[k].is_source = true;
        }
    }
    for o in oscs.iter_mut() {
        o.plain = o.audible && !o.is_source && o.fm_from.is_none() && o.ring_with.is_none() && o.sync_to.is_none();
    }

    let lfos = patch
        .lfos
        .iter()
        .take(MAX_LFOS)
        .map(|l| CompiledLfo {
            shape: match l.shape.as_str() {
                "triangle" => LfoShape::Triangle,
                "saw" => LfoShape::Saw,
                "square" => LfoShape::Square,
                "sample_hold" => LfoShape::SampleHold,
                "smooth_random" => LfoShape::SmoothRandom,
                _ => LfoShape::Sine,
            },
            rate_hz: l.rate_hz as f64,
            sync_beats: l.sync.as_deref().and_then(sync_beats),
            phase: l.phase as f64,
            fade_in_s: l.fade_in_s as f64,
            retrigger: l.retrigger,
        })
        .collect::<Vec<_>>();

    let mut routes = Vec::new();
    let mut fx_routes = Vec::new();
    let mut modded = [false; N_TGT];
    let n_macros = patch.macros.len().min(MAX_MACROS);
    for m in patch.modulation.iter().take(MAX_ROUTES) {
        let Some(src) = parse_source(&m.source) else { continue };
        let defined = |s: usize| {
            !((s < MAX_LFOS && s >= lfos.len()) || ((S_MACRO..S_MACRO + MAX_MACROS).contains(&s) && s - S_MACRO >= n_macros))
        };
        let is_macro = (S_MACRO..S_MACRO + MAX_MACROS).contains(&src);
        let via = match m.via.as_deref() {
            None => S_ONE,
            Some(v) => match parse_source(v) {
                Some(v) if defined(v) => v,
                _ => continue, // undefined (the validator rejects these)
            },
        };
        if !defined(src) {
            continue; // undefined LFO or macro (the validator rejects these)
        }
        if let Some((head, param)) = m.target.split_once('.') {
            if let Some(i) = head.strip_prefix("fx").and_then(|n| n.parse::<usize>().ok()) {
                // effects act on the sum of all voices: macros and free-running LFOs only
                let fxp = patch.fx.get(i.wrapping_sub(1)).and_then(|e| fx_param(e, param));
                let via_mac = (S_MACRO..S_MACRO + MAX_MACROS).contains(&via).then(|| via - S_MACRO);
                let free_lfo = (src < MAX_LFOS && !lfos[src].retrigger).then_some(src);
                if let (Some(fxp), true) = (fxp, (is_macro || free_lfo.is_some()) && i <= 8 && (via == S_ONE || via_mac.is_some())) {
                    let mac = if is_macro { src - S_MACRO } else { 0 };
                    fx_routes.push(FxRoute { fx: i - 1, param: fxp, mac, lfo: free_lfo, amount: m.amount as f64, via: via_mac });
                }
                continue;
            }
        }
        let Some(tgt) = parse_target(&m.target) else { continue };
        let mut curve = [(0.0, 0.0); MAX_CURVE];
        let pts = m.curve.as_deref().unwrap_or(&[]);
        let ncurve = if pts.len() >= 2 { pts.len().min(MAX_CURVE) } else { 0 };
        curve[..ncurve].copy_from_slice(&pts[..ncurve]);
        routes.push(Route { src, tgt, amount: m.amount as f64, via, quantize: m.quantize, curve, ncurve });
        modded[tgt] = true;
    }

    let v = &patch.voice;
    let mut unsupported = patch.unsupported();
    unsupported.append(&mut missing);
    let any_retrig_rate = lfos.iter().enumerate().any(|(i, l)| l.retrigger && modded[T_LFO_RATE + i]);
    let arp = patch.arp.as_ref().map(|a| CompiledArp {
        mode: match a.mode.as_str() {
            "down" => ArpMode::Down,
            "updown" => ArpMode::UpDown,
            "played" => ArpMode::Played,
            "random" => ArpMode::Random,
            "chord" => ArpMode::Chord,
            _ => ArpMode::Up,
        },
        beats: sync_beats(&a.rate).unwrap_or(0.25),
        octaves: a.octaves.clamp(1, 4) as u64,
        gate: a.gate.clamp(0.05, 1.0) as f64,
    });
    let mut chord = [0i32; MAX_CHORD];
    let chord_len = patch.voice.chord.len().clamp(1, MAX_CHORD);
    for (c, &v) in chord.iter_mut().zip(&patch.voice.chord) {
        *c = v;
    }
    let release_tail = oscs
        .iter()
        .filter_map(|o| match &o.kind {
            OscKind::Sampler(zones) => zones.iter().filter(|z| z.release).map(|z| (z.data.frames as f64 / z.rate) as u64 + 64).max(),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let (key_pitch, period_keys) = key_pitches(patch.tuning.as_ref());
    let mut cp = CompiledPatch {
        key_pitch,
        period_keys,
        arp,
        chord,
        chord_len,
        oscs,
        filters,
        lfos,
        routes: routes.clone(),
        modded,
        mono: v.mode != "poly",
        legato: v.mode == "legato",
        glide_tau: if v.mode != "poly" { v.glide_s as f64 / 4.6 } else { 0.0 },
        glide_always: v.glide_mode == "always",
        env_time_modded: std::array::from_fn(|e| modded[T_ENVT + e * 3..T_ENVT + e * 3 + 3].iter().any(|&m| m)),
        relv_env: std::array::from_fn(|e| {
            routes.iter().filter(|r| r.src == S_RELV && r.tgt == T_ENVT + e * 3 + 2).map(|r| r.amount).sum()
        }),
        lfo_rate_modded: std::array::from_fn(|i| modded[T_LFO_RATE + i]),
        any_retrig_rate,
        parallel: patch.filter_routing == "parallel",
        filter_mix: patch.filter_mix as f64,
        env1: patch.envelopes.env1.clone(),
        env2: patch.envelopes.env2.clone(),
        fx: patch.fx.iter().take(8).map(|e| Fx::new(e, sr as f64)).collect(),
        live: patch
            .oscillators
            .iter()
            .enumerate()
            .filter_map(|(oi, o)| match o {
                Oscillator::Granular { live_input: true, input_seconds, freeze, .. } => {
                    Some(LiveRing::new(oi, *freeze, (*input_seconds * sr as f64 + 0.5).floor() as usize, sr as f64))
                }
                _ => None,
            })
            .collect(),
        fx_lfo: fx_routes.iter().any(|r| r.lfo.is_some()),
        fx_routes,
        macro_defaults: std::array::from_fn(|i| patch.macros.get(i).map_or(0.0, |m| m.value as f64)),
        release_tail: release_tail,
        unsupported,
        patch,
    };
    let defaults = cp.macro_defaults;
    cp.modulate_fx(&defaults, sr as f64);
    cp
}

#[inline]
fn pw_to_position(pw: f64) -> f64 {
    ((pw.clamp(0.05, 0.95) - 0.5).abs() / 0.45).clamp(0.0, 1.0)
}

/// RBJ cookbook biquad, normalized: [b0, b1, b2, a1, a2]. Same as Python `_biquad_coeffs`.
fn biquad(kind: FilterKind, fc: f64, q: f64, sr: f64) -> [f64; 5] {
    let w0 = TAU * fc.clamp(10.0, 0.45 * sr) / sr;
    let (sw, cw) = w0.sin_cos();
    let alpha = sw / (2.0 * q);
    let (b0, b1, b2) = match kind {
        FilterKind::Lowpass => ((1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0),
        FilterKind::Highpass => ((1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0),
        FilterKind::Bandpass => (alpha, 0.0, -alpha),
        FilterKind::Notch => (1.0, -2.0 * cw, 1.0),
    };
    let a0 = 1.0 + alpha;
    [b0 / a0, b1 / a0, b2 / a0, (-2.0 * cw) / a0, (1.0 - alpha) / a0]
}

/// The jumps of square, saw and sample & hold LFOs ramp over this long (at most a quarter cycle): a jump in one
/// sample clicks on amp.level, amp.pan and oscillator levels. Python: `LFO_EDGE_S`.
const LFO_EDGE_S: f64 = 0.004;

/// Ramp width of an LFO's jumps, in cycles, at `rate` cycles per second.
#[inline]
fn lfo_edge(rate: f64) -> f64 {
    (LFO_EDGE_S * rate).min(0.25)
}

/// LFO value at phase `ph` (cycles); `e` = `lfo_edge(rate)`. `who` = note ordinal (retriggered) or GLOBAL: keys the
/// random shapes.
#[inline]
fn lfo_value(l: &CompiledLfo, ph: f64, e: f64, seed: i64, li: usize, who: u64) -> f64 {
    match l.shape {
        LfoShape::Sine => (TAU * ph).sin(),
        LfoShape::Triangle => 1.0 - 4.0 * (ph.rem_euclid(1.0) - 0.5).abs(),
        LfoShape::Saw => {
            let f = ph.rem_euclid(1.0);
            if f < e {
                1.0 - 2.0 * (1.0 - e) * f / e
            } else {
                2.0 * f - 1.0
            }
        }
        LfoShape::Square => {
            let f = ph.rem_euclid(1.0);
            if f < e {
                -1.0 + 2.0 * f / e
            } else if f < 0.5 {
                1.0
            } else if f < 0.5 + e {
                1.0 - 2.0 * (f - 0.5) / e
            } else {
                -1.0
            }
        }
        LfoShape::SampleHold | LfoShape::SmoothRandom => {
            let x = ph - l.phase;
            let cyc = x.floor() as i64;
            let v0 = hash_uniform(seed, TAG_LFO + li as u64, who, cyc);
            if l.shape == LfoShape::SampleHold {
                let f = x.rem_euclid(1.0);
                if f < e {
                    let vp = hash_uniform(seed, TAG_LFO + li as u64, who, cyc - 1);
                    vp + (v0 - vp) * f / e
                } else {
                    v0
                }
            } else {
                let m = (1.0 - (PI * x.rem_euclid(1.0)).cos()) / 2.0;
                v0 * (1.0 - m) + hash_uniform(seed, TAG_LFO + li as u64, who, cyc + 1) * m
            }
        }
    }
}

/// Free-running LFOs are the same for every voice: computed once per chunk of this many samples.
const CHUNK: usize = 64;

// ------------------------------------------------------------------ voices

#[derive(Clone, Copy, Default)]
struct Pink {
    b: [f32; 7],
}

impl Pink {
    /// Paul Kellet's refined pink filter.
    #[inline]
    fn next(&mut self, w: f32) -> f32 {
        let b = &mut self.b;
        b[0] = 0.99886 * b[0] + w * 0.0555179;
        b[1] = 0.99332 * b[1] + w * 0.0750759;
        b[2] = 0.96900 * b[2] + w * 0.1538520;
        b[3] = 0.86650 * b[3] + w * 0.3104856;
        b[4] = 0.55000 * b[4] + w * 0.5329522;
        b[5] = -0.7616 * b[5] - w * 0.0168980;
        let out = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * 0.5362;
        b[6] = w * 0.115926;
        out
    }
}

/// One filter of one voice: up to two biquad stages, stereo, direct form II transposed (as scipy's lfilter).
#[derive(Clone, Copy)]
struct FilterState {
    coeffs: [[f64; 5]; 3],
    z: [[[f64; 2]; 2]; 3], // [stage][channel][state]
    /// ladder: the four one-poles' states per channel
    ladder: [[f64; 4]; 2],
}

/// Comb filter output history: [filter][channel], one per voice (kept outside Voice: it's big).
type CombBufs = [[[f32; COMB_BUF]; 2]; MAX_FILTERS];

impl Default for FilterState {
    fn default() -> Self {
        Self { coeffs: [[0.0; 5]; 3], z: [[[0.0; 2]; 2]; 3], ladder: [[0.0; 4]; 2] }
    }
}

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    note: u8,
    vel: f64,
    /// ordinal of the note-on that started the current segment (keys note_random and retriggered LFOs)
    ord: u64,
    note_rand: [f64; 3],
    /// samples since the voice started
    t: u64,
    /// current key-down segment: start, key-up (both voice samples)
    seg_on: u64,
    off: Option<u64>,
    kill_at: Option<u64>,
    age: u64,
    /// pitch in MIDI notes (with glide)
    pitch: f64,
    /// per-note tuning from the host (CLAP / VST3 note expression), semitones
    expr_tune: f64,
    /// MIDI channel (0-15) of the note: on channels 1-15 (MPE member channels) the channel's expression is the note's
    ch: u8,
    /// per-note expressions from the host (poly aftertouch, note expressions): X_PRESS..X_PAN
    nexpr: [Ramp; 5],
    /// release_velocity after key-up (-1 slow .. +1 fast)
    rv: f64,
    /// per envelope: its release-time modulation (octaves) read at key-down; release_velocity joins at key-up
    env_rel_m: [f64; 3],
    /// the host's voice id (CLAP), for polyphonic modulation and voice-end reports
    vid: Option<i32>,
    /// polyphonic modulation: per-voice offsets of the macro knobs (normalized), and whether any arrived
    moff: [Ramp; MAX_MACROS],
    poly: bool,
    target: f64,
    glide_from: f64,
    glide_t0: u64,
    gliding: bool,
    env_start: [f64; N_ENV],
    env_last: [f64; N_ENV],
    env_run: [EnvRun; N_ENV],
    /// envelope time multipliers (attack, decay, release) of amp, env1, env2, read at key-down
    env_scale: [[f64; 3]; 3],
    /// phase of rate-modulated retriggered LFOs
    lfo_ph: [f64; MAX_LFOS],
    /// per oscillator: last (pitch in MIDI, frequency): skips powf while the pitch holds still
    f0_cache: [(f64, f64); MAX_OSCS],
    phase: [[f64; MAX_UNISON]; MAX_OSCS],
    mphase: [[f64; MAX_UNISON]; MAX_OSCS],
    /// hard sync: the previous sample, held back one sample for its polyBLEP correction
    held: [[f64; MAX_UNISON]; MAX_OSCS],
    /// FM feedback: the carrier's last two outputs
    fbk: [[[f64; 2]; MAX_UNISON]; MAX_OSCS],
    pink: [[Pink; 2]; MAX_OSCS],
    brown: [[f32; 2]; MAX_OSCS],
    phys: [PhysState; MAX_OSCS],
    grains: [GranState; MAX_OSCS],
    samp: [SampState; MAX_OSCS],
    rel: [RelState; MAX_OSCS],
    filters: [FilterState; MAX_FILTERS],
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false,
            note: 0,
            vel: 0.0,
            ord: 0,
            note_rand: [0.0; 3],
            t: 0,
            seg_on: 0,
            off: None,
            kill_at: None,
            age: 0,
            pitch: 0.0,
            expr_tune: 0.0,
            ch: 0,
            nexpr: [Ramp::hold(0.0), Ramp::hold(0.0), Ramp::hold(0.0), Ramp::hold(1.0), Ramp::hold(0.0)],
            rv: 0.0,
            env_rel_m: [0.0; 3],
            vid: None,
            moff: [Ramp::default(); MAX_MACROS],
            poly: false,
            target: 0.0,
            glide_from: 0.0,
            glide_t0: 0,
            gliding: false,
            env_start: [0.0; N_ENV],
            env_last: [0.0; N_ENV],
            env_run: [EnvRun::default(); N_ENV],
            env_scale: [[1.0; 3]; 3],
            lfo_ph: [0.0; MAX_LFOS],
            f0_cache: [(f64::NAN, 0.0); MAX_OSCS],
            phase: [[0.0; MAX_UNISON]; MAX_OSCS],
            mphase: [[0.0; MAX_UNISON]; MAX_OSCS],
            held: [[0.0; MAX_UNISON]; MAX_OSCS],
            fbk: [[[0.0; 2]; MAX_UNISON]; MAX_OSCS],
            pink: [[Pink::default(); 2]; MAX_OSCS],
            brown: [[0.0; 2]; MAX_OSCS],
            phys: [PhysState::default(); MAX_OSCS],
            grains: [GranState::default(); MAX_OSCS],
            samp: [SampState::default(); MAX_OSCS],
            rel: [RelState::default(); MAX_OSCS],
            filters: [FilterState::default(); MAX_FILTERS],
        }
    }
}

impl Voice {
    fn alive(&self) -> bool {
        self.active && self.kill_at.is_none_or(|k| self.t < k)
    }

    /// Give back the disk stream slots its sampler zones hold.
    fn let_go_streams(&mut self) {
        for st in self.samp.iter_mut() {
            st.let_go();
        }
        for rs in self.rel.iter_mut() {
            rs.let_go();
        }
    }
}

/// Small deterministic RNG (xorshift64) for phases and noise: no allocation, no locks.
#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    #[inline]
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Approximately Gaussian (sum of 4 uniforms), unit variance.
    #[inline]
    fn gauss(&mut self) -> f32 {
        let s = self.next_f32() + self.next_f32() + self.next_f32() + self.next_f32();
        (s - 2.0) * 1.732_050_8
    }
}

pub struct Synth {
    sr: f32,
    /// offline render: wait for streamed pages instead of playing silence
    offline: bool,
    voices: Vec<Voice>,
    combs: Vec<CombBufs>,
    /// physical strings: a delay line per voice and oscillator (PHYS_BUF samples each)
    strings: Vec<f64>,
    patch: Option<Box<CompiledPatch>>,
    /// absolute sample clock (free-running LFOs, filter update grid)
    clock: u64,
    age_counter: u64,
    note_counter: u64,
    bpm: f64,
    rng: Rng,
    /// mono/legato: held notes (note, velocity, ordinal), newest last
    stack: [(u8, f64, u64); MONO_STACK],
    stack_len: usize,
    /// mono: the voice has played since the patch was loaded (its last pitch is where glides start)
    mono_used: bool,
    /// song position (beats) at a known clock value, while the host transport plays: locks synced LFOs to bars
    transport: Option<(f64, u64)>,
    /// preset switch: the new patch waits while the old one fades out (no click)
    pending: Option<Box<CompiledPatch>>,
    fade_left: usize,
    fade_len: usize,
    retired: [Option<Box<CompiledPatch>>; 2],
    /// phase of rate-modulated free LFOs
    glfo_ph: [f64; MAX_LFOS],
    /// keys physically down, whatever the patch: velocity and press order (0 = up). A preset switch replays them
    /// with the new patch, so a held chord carries over.
    keys_down: [(f64, u64); 128],
    key_counter: u64,
    /// macro knobs: where the host/UI wants them, and the smoothed value the sound follows
    macro_target: [f64; MAX_MACROS],
    macro_cur: [f64; MAX_MACROS],
    /// mod wheel, aftertouch (0..1), pitch bend (-1..1), slide (0..1): target and smoothed
    ctl_target: [f64; 4],
    ctl_cur: [f64; 4],
    /// MPE member channels' expression (pressure, slide, bend in semitones); channel 0 is the whole keyboard's
    /// (ctl_*) and stays at rest here
    chan: [[Ramp; 3]; 16],
    /// channel of the note being started, and the last channel each key was played on (mono returns to held keys)
    cur_ch: u8,
    key_ch: [u8; 128],
    /// the host's voice id of the note being started, and of each key's latest note
    cur_vid: Option<i32>,
    key_vid: [Option<i32>; 128],
    /// each key's last release velocity (-1..1), for releases the sustain pedal delays
    key_rv: [f64; 128],
    /// voices that ended since the last drain: (voice id, channel, key, sample in the block)
    ended: [(i32, u8, u8, u32); MAX_ENDED],
    n_ended: usize,
    /// sustain pedal down, and keys released while it was (they sound until the pedal comes up)
    sustain: bool,
    sustained: [bool; 128],
    /// arpeggiator: keys the pedal holds after they went up (velocity, press order)
    arp_sus: [(f64, u64); 128],
    arp_on: bool,
    arp_next: u64,
    arp_step: u64,
    arp_count: u64,
    /// (clock, note) note-offs of arp notes, in the order they were played
    arp_offs: [(u64, u8); ARP_OFFS],
    arp_noffs: usize,
    dc_b0: f32,
    dc_a1: f32,
    dc_x: [f32; 2],
    dc_y: [f32; 2],
}

impl Synth {
    pub fn new(sr: f32, max_voices: usize) -> Self {
        // 1st-order Butterworth highpass at 5 Hz (bilinear), same as scipy.signal.butter(1, 5, 'highpass')
        let k = (std::f32::consts::PI * 5.0 / sr).tan();
        Self {
            sr,
            offline: false,
            voices: vec![Voice::default(); max_voices.max(1)],
            combs: vec![[[[0.0; COMB_BUF]; 2]; MAX_FILTERS]; max_voices.max(1)],
            strings: vec![0.0; max_voices.max(1) * MAX_OSCS * OSC_BUF],
            patch: None,
            clock: 0,
            age_counter: 0,
            note_counter: 0,
            bpm: 120.0,
            rng: Rng(0x9E37_79B9_7F4A_7C15),
            stack: [(0, 0.0, 0); MONO_STACK],
            stack_len: 0,
            mono_used: false,
            transport: None,
            pending: None,
            fade_left: 0,
            fade_len: ((0.01 * sr) as usize).max(1),
            retired: [None, None],
            glfo_ph: [0.0; MAX_LFOS],
            keys_down: [(0.0, 0); 128],
            key_counter: 0,
            macro_target: [0.0; MAX_MACROS],
            macro_cur: [0.0; MAX_MACROS],
            ctl_target: [0.0; 4],
            ctl_cur: [0.0; 4],
            chan: [[Ramp::default(); 3]; 16],
            cur_ch: 0,
            key_ch: [0; 128],
            cur_vid: None,
            key_vid: [None; 128],
            key_rv: [0.0; 128],
            ended: [(0, 0, 0, 0); MAX_ENDED],
            n_ended: 0,
            sustain: false,
            sustained: [false; 128],
            arp_sus: [(0.0, 0); 128],
            arp_on: false,
            arp_next: 0,
            arp_step: 0,
            arp_count: 0,
            arp_offs: [(0, 0); ARP_OFFS],
            arp_noffs: 0,
            dc_b0: 1.0 / (1.0 + k),
            dc_a1: (k - 1.0) / (k + 1.0),
            dc_x: [0.0; 2],
            dc_y: [0.0; 2],
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Macro knob positions (0..1) from the host or UI; the sound glides there over ~20 ms.
    pub fn set_macros(&mut self, v: [f32; MAX_MACROS]) {
        for (t, x) in self.macro_target.iter_mut().zip(v) {
            if x.is_finite() {
                *t = x.clamp(0.0, 1.0) as f64;
            }
        }
    }

    /// Mod wheel position 0..1 (modulation source `mod_wheel`).
    pub fn set_mod_wheel(&mut self, v: f32) {
        if v.is_finite() {
            self.ctl_target[0] = v.clamp(0.0, 1.0) as f64;
        }
    }

    /// Aftertouch (channel or strongest poly pressure) 0..1 (modulation source `aftertouch`).
    pub fn set_aftertouch(&mut self, v: f32) {
        if v.is_finite() {
            self.ctl_target[1] = v.clamp(0.0, 1.0) as f64;
        }
    }

    /// MPE slide (CC74) for the whole keyboard, 0..1 (modulation source `slide`).
    pub fn set_slide(&mut self, v: f32) {
        if v.is_finite() {
            self.ctl_target[3] = v.clamp(0.0, 1.0) as f64;
        }
    }

    // ---- MPE: channel 0 is the whole keyboard's (an ordinary keyboard, or MPE's master channel); expression on
    // channels 1-15 belongs to the notes playing there. MPE controllers give every note its own channel.

    fn chan_ramp(&mut self, ch: u8, k: usize, target: f64) {
        let len = (EXPR_RAMP_S * self.sr as f64) as u64;
        let now = self.clock;
        let r = &mut self.chan[ch as usize & 15][k];
        *r = Ramp { from: r.at(now), to: target, start: now, len };
    }

    /// Channel pressure (0..1): channel 0 = aftertouch for every note, else the pressure of that channel's notes.
    pub fn channel_pressure(&mut self, ch: u8, v: f32) {
        if !v.is_finite() {
            return;
        }
        if ch == 0 {
            self.set_aftertouch(v)
        } else {
            self.chan_ramp(ch, X_PRESS, v.clamp(0.0, 1.0) as f64)
        }
    }

    /// CC74 (0..1): channel 0 = slide for every note, else the slide of that channel's notes.
    pub fn channel_slide(&mut self, ch: u8, v: f32) {
        if !v.is_finite() {
            return;
        }
        if ch == 0 {
            self.set_slide(v)
        } else {
            self.chan_ramp(ch, X_SLIDE, v.clamp(0.0, 1.0) as f64)
        }
    }

    /// Pitch bend (-1..1): channel 0 = the wheel (voice.bend_range), else that channel's notes
    /// (voice.mpe_bend_range).
    pub fn channel_bend(&mut self, ch: u8, v: f32) {
        if !v.is_finite() {
            return;
        }
        if ch == 0 {
            self.set_pitch_bend(v)
        } else {
            let range = self.patch.as_deref().map_or(48.0, |p| p.patch.voice.mpe_bend_range);
            self.chan_ramp(ch, X_BEND, v.clamp(-1.0, 1.0) as f64 * range)
        }
    }

    /// Offline renders: a channel's expression `k` (0 pressure, 1 slide, 2 bend in semitones) goes from `from` now
    /// to `to` in `len` samples, exactly.
    pub fn ramp_channel(&mut self, ch: u8, k: usize, from: f64, to: f64, len: u64) {
        self.chan[ch as usize & 15][k.min(2)] = Ramp { from, to, start: self.clock, len };
    }

    fn note_ramp(&mut self, note: u8, k: usize, target: f64) {
        let len = (EXPR_RAMP_S * self.sr as f64) as u64;
        let now = self.clock;
        for v in self.voices.iter_mut().filter(|v| v.active && v.note == note) {
            let r = &mut v.nexpr[k];
            *r = Ramp { from: r.at(now), to: target, start: now, len };
        }
    }

    /// Poly aftertouch / the host's pressure expression for one key, 0..1.
    pub fn note_pressure(&mut self, note: u8, v: f32) {
        if v.is_finite() {
            self.note_ramp(note, X_PRESS, v.clamp(0.0, 1.0) as f64)
        }
    }

    /// The host's brightness expression for one key (MPE slide), 0..1.
    pub fn note_slide(&mut self, note: u8, v: f32) {
        if v.is_finite() {
            self.note_ramp(note, X_SLIDE, v.clamp(0.0, 1.0) as f64)
        }
    }

    /// The host's volume expression for one key (gain, 1 = unchanged, up to 4).
    pub fn note_volume(&mut self, note: u8, gain: f32) {
        if gain.is_finite() {
            self.note_ramp(note, X_VOL, gain.clamp(0.0, 4.0) as f64)
        }
    }

    /// The host's pan expression for one key, -1..1.
    pub fn note_pan(&mut self, note: u8, pan: f32) {
        if pan.is_finite() {
            self.note_ramp(note, X_PAN, pan.clamp(-1.0, 1.0) as f64)
        }
    }

    /// Pitch-bend wheel -1..1 (bends all oscillators by voice.bend_range semitones).
    pub fn set_pitch_bend(&mut self, v: f32) {
        if v.is_finite() {
            self.ctl_target[2] = v.clamp(-1.0, 1.0) as f64;
        }
    }

    /// Jump the controllers to these positions without gliding (offline renders).
    pub fn set_controllers_now(&mut self, c: Controllers) {
        self.ctl_target = [
            c.mod_wheel.clamp(0.0, 1.0) as f64,
            c.aftertouch.clamp(0.0, 1.0) as f64,
            c.pitch_bend.clamp(-1.0, 1.0) as f64,
            c.slide.clamp(0.0, 1.0) as f64,
        ];
        self.ctl_cur = self.ctl_target;
    }

    /// Sustain pedal: while down, released keys keep sounding until it comes up.
    pub fn set_sustain(&mut self, down: bool) {
        if self.sustain == down {
            return;
        }
        self.sustain = down;
        if !down {
            for k in 0..128u8 {
                if std::mem::take(&mut self.sustained[k as usize]) {
                    self.release_key(k);
                }
            }
            self.arp_sus = [(0.0, 0); 128];
            if !self.arp_pool_any() {
                self.arp_on = false;
            }
        }
    }

    /// Song tempo for synced LFOs.
    pub fn set_tempo(&mut self, bpm: f64) {
        if bpm.is_finite() && bpm > 0.0 {
            self.bpm = bpm;
        }
    }

    /// Load a new patch (no allocation). If the current one is sounding it fades out over 10 ms first, then the
    /// new one takes over with fresh voices and effects, replaying the keys still held (hold a chord and click
    /// through presets).
    /// Returns a patch the caller must drop off the audio thread; patches replaced later come out of
    /// `take_retired`.
    pub fn set_patch(&mut self, p: Box<CompiledPatch>) -> Option<Box<CompiledPatch>> {
        let sounding = self.patch.as_ref().is_some_and(|c| !c.fx.is_empty()) || self.voices.iter().any(|v| v.active);
        if !sounding {
            if let Some(old) = self.pending.take() {
                self.retire(old);
            }
            let old = self.swap_now(p);
            self.replay_held();
            return old;
        }
        if self.pending.is_none() {
            self.fade_left = self.fade_len;
        }
        self.pending.replace(p) // a patch that was still waiting was never heard: drop it
    }

    fn swap_now(&mut self, p: Box<CompiledPatch>) -> Option<Box<CompiledPatch>> {
        for i in 0..self.voices.len() {
            let v = &mut self.voices[i];
            let (was, vid, ch, n) = (v.active, v.vid, v.ch, v.note);
            v.active = false;
            v.let_go_streams();
            if was {
                self.push_ended(vid, ch, n, 0); // held keys come back with the same id: take_ended skips those
            }
        }
        self.stack_len = 0;
        self.mono_used = false;
        self.note_counter = 0;
        self.arp_on = false;
        self.arp_noffs = 0;
        self.arp_count = 0;
        // a new preset starts at its own knob positions (its effects were compiled for them)
        self.macro_target = p.macro_defaults;
        self.macro_cur = p.macro_defaults;
        for (ph, l) in self.glfo_ph.iter_mut().zip(&p.lfos) {
            *ph = l.phase + l.rate_hz * self.clock as f64 / self.sr as f64;
        }
        self.patch.replace(p)
    }

    fn retire(&mut self, p: Box<CompiledPatch>) {
        match self.retired.iter_mut().find(|r| r.is_none()) {
            Some(slot) => *slot = Some(p),
            None => std::mem::forget(p), // never free on the audio thread (the caller drains every buffer)
        }
    }

    /// Finish a pending preset switch: at the end of the fade, or right away when a new note arrives.
    fn finish_pending(&mut self) {
        if let Some(p) = self.pending.take() {
            if let Some(old) = self.swap_now(p) {
                self.retire(old);
            }
            self.replay_held();
        }
    }

    /// Start the keys still held on the (new) patch, in the order they were pressed (mono ends on the newest).
    fn replay_held(&mut self) {
        let mut held = [(0u64, 0u8); 128];
        let mut n = 0;
        for (k, &(vel, order)) in self.keys_down.iter().enumerate() {
            if vel > 0.0 {
                held[n] = (order, k as u8);
                n += 1;
            }
        }
        if self.patch.as_deref().is_some_and(|p| p.arp.is_some()) {
            self.arp_restart();
            return;
        }
        held[..n].sort_unstable();
        for &(_, k) in &held[..n] {
            self.cur_ch = self.key_ch[k as usize];
            self.cur_vid = self.key_vid[k as usize];
            self.start_key(k, self.keys_down[k as usize].0);
        }
        self.cur_ch = 0;
        self.cur_vid = None;
    }

    /// Delay the loaded patch adds (distortion oversampling: OS_LATENCY samples per distortion effect).
    pub fn latency_samples(&self) -> u32 {
        self.patch.as_deref().map_or(0, |p| {
            p.patch.fx.iter().filter(|e| matches!(e, crate::patch::Effect::Distortion { .. })).count() as u32
                * crate::fx::OS_LATENCY as u32
        })
    }

    /// Patches replaced during `process`, to drop off the audio thread.
    pub fn take_retired(&mut self) -> Option<Box<CompiledPatch>> {
        self.retired.iter_mut().find_map(|r| r.take())
    }

    /// Host song position in beats at the start of the next `process` call, or None when stopped.
    /// While playing, tempo-synced free-running LFOs follow the bars instead of the plugin's own clock.
    pub fn set_transport(&mut self, beats: Option<f64>) {
        self.transport = beats.filter(|b| b.is_finite()).map(|b| (b, self.clock));
    }

    pub fn patch(&self) -> Option<&CompiledPatch> {
        self.patch.as_deref()
    }

    /// A voice starting now at `pitch`.
    fn fresh_voice(&mut self, note: u8, vel: f64, ord: u64) -> Voice {
        let p = self.patch.as_deref().unwrap();
        self.age_counter += 1;
        let mut v = Voice {
            active: true,
            note,
            vel,
            ord,
            note_rand: std::array::from_fn(|j| hash_uniform(p.patch.seed, TAG_NOTE_RANDOM, ord, j as i64)),
            age: self.age_counter,
            pitch: p.key_pitch[note as usize & 127],
            target: p.key_pitch[note as usize & 127],
            ch: self.cur_ch,
            vid: self.cur_vid,
            ..Voice::default()
        };
        for (oi, osc) in p.oscs.iter().enumerate() {
            for u in 0..osc.unison {
                let ph0 = if osc.random_phase { self.rng.next_f32() as f64 } else { 0.0 };
                if let OscKind::Fm { carrier_ratio, .. } = osc.kind {
                    v.phase[oi][u] = (ph0 * carrier_ratio).fract();
                } else {
                    v.phase[oi][u] = ph0;
                }
            }
        }
        v
    }

    pub fn note_on(&mut self, note: u8, vel: f32) {
        self.note_on_ch(note, vel, 0);
    }

    /// A key on MIDI channel `ch` (0-15): on 1-15 the note follows that channel's expression (MPE).
    pub fn note_on_ch(&mut self, note: u8, vel: f32, ch: u8) {
        self.note_on_vid(note, vel, ch, None);
    }

    /// As `note_on_ch`, with the host's voice id (CLAP): polyphonic modulation addresses the note's voices by it.
    pub fn note_on_vid(&mut self, note: u8, vel: f32, ch: u8, vid: Option<i32>) {
        self.cur_ch = ch & 15;
        self.cur_vid = vid;
        self.key_on(note, vel);
        self.cur_ch = 0;
        self.cur_vid = None;
    }

    /// Polyphonic modulation (CLAP): macro `m` (0-3) of the voices with this id sits `offset` (normalized) off the
    /// knob.
    pub fn poly_modulate(&mut self, vid: i32, m: usize, offset: f32) {
        if m >= MAX_MACROS || !offset.is_finite() {
            return;
        }
        let len = (EXPR_RAMP_S * self.sr as f64) as u64;
        let now = self.clock;
        for v in self.voices.iter_mut().filter(|v| v.active && v.vid == Some(vid)) {
            let r = &mut v.moff[m];
            *r = Ramp { from: r.at(now), to: offset.clamp(-1.0, 1.0) as f64, start: now, len };
            v.poly = true;
        }
    }

    fn push_ended(&mut self, vid: Option<i32>, ch: u8, note: u8, t: u32) {
        if let (Some(id), true) = (vid, self.n_ended < MAX_ENDED) {
            self.ended[self.n_ended] = (id, ch, note, t);
            self.n_ended += 1;
        }
    }

    /// Voices that ended since the last call (stolen, finished, cut), once per host voice id and only when no
    /// voice with that id still sounds: f(voice id, channel, key, sample in the last processed block).
    pub fn take_ended(&mut self, mut f: impl FnMut(i32, u8, u8, u32)) {
        for i in 0..self.n_ended {
            let (id, ch, note, t) = self.ended[i];
            let dup = self.ended[..i].iter().any(|e| e.0 == id);
            if !dup && !self.voices.iter().any(|v| v.active && v.vid == Some(id)) {
                f(id, ch, note, t);
            }
        }
        self.n_ended = 0;
    }

    fn key_on(&mut self, note: u8, vel: f32) {
        self.finish_pending();
        let vel = vel as f64;
        if let Some(s) = self.sustained.get_mut(note as usize) {
            // re-struck while the pedal held it: release the old one first, so the key ends up with one voice
            if std::mem::take(s) {
                self.release_key(note);
            }
        }
        let arp = self.patch.as_deref().is_some_and(|p| p.arp.is_some());
        let was_empty = arp && !self.arp_pool_any();
        if let Some(k) = self.keys_down.get_mut(note as usize) {
            self.key_counter += 1;
            *k = (vel.max(1e-9), self.key_counter);
        }
        if arp {
            if let Some(s) = self.arp_sus.get_mut(note as usize) {
                *s = (0.0, 0);
            }
            if was_empty {
                self.arp_restart();
            }
            return;
        }
        self.start_key(note, vel);
    }

    /// A key starts its note, or its chord-memory notes.
    fn start_key(&mut self, note: u8, vel: f64) {
        let Some(p) = self.patch.as_deref() else { return };
        let (chord, len) = (p.chord, p.chord_len);
        for &iv in &chord[..len] {
            let k = note as i32 + iv;
            if (0..128).contains(&k) {
                self.start_note(k as u8, vel);
            }
        }
    }

    fn release_key(&mut self, note: u8) {
        let Some(p) = self.patch.as_deref() else { return };
        let (chord, len) = (p.chord, p.chord_len);
        for &iv in &chord[..len] {
            let k = note as i32 + iv;
            if (0..128).contains(&k) {
                self.release_note(k as u8, self.key_rv[note as usize]);
            }
        }
    }

    // ---- arpeggiator (see Python `arp_events`)

    fn arp_pool(&self, k: usize) -> (f64, u64) {
        if self.keys_down[k].0 > 0.0 {
            self.keys_down[k]
        } else {
            self.arp_sus[k]
        }
    }

    fn arp_pool_any(&self) -> bool {
        (0..128).any(|k| self.arp_pool(k).0 > 0.0)
    }

    /// The first key of a run: a step right away, the clock counts from here.
    fn arp_restart(&mut self) {
        self.arp_on = self.arp_pool_any();
        self.arp_next = self.clock;
        self.arp_step = 0;
    }

    /// Fire the arp's note-offs and step that are due at the current sample (offs first).
    fn arp_due(&mut self) {
        let now = self.clock;
        let mut i = 0;
        while i < self.arp_noffs {
            if self.arp_offs[i].0 <= now {
                let k = self.arp_offs[i].1;
                self.arp_offs.copy_within(i + 1..self.arp_noffs, i);
                self.arp_noffs -= 1;
                self.release_note(k, 0.0);
            } else {
                i += 1;
            }
        }
        let Some(a) = self.patch.as_deref().and_then(|p| p.arp) else { return };
        if self.arp_on && self.arp_next <= now {
            let l = (a.beats * 60.0 / self.bpm * self.sr as f64 + 0.5).floor().max(1.0) as u64;
            self.arp_fire(a, l);
            self.arp_next = now + l;
        }
    }

    /// The next sample at which the arp has something to do.
    fn arp_next_event(&self) -> Option<u64> {
        let off = self.arp_offs[..self.arp_noffs].iter().map(|o| o.0).min();
        let step = self.arp_on.then_some(self.arp_next);
        match (off, step) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn arp_fire(&mut self, a: CompiledArp, l: u64) {
        let Some(p) = self.patch.as_deref() else { return };
        let (chord, clen, seed, pk) = (p.chord, p.chord_len, p.patch.seed, p.period_keys);
        // held keys in press order, expanded by chord memory, each pitch once
        let mut keys = [(0u64, 0u8, 0.0f64); 128];
        let mut nk = 0;
        for k in 0..128 {
            let (v, o) = self.arp_pool(k);
            if v > 0.0 {
                keys[nk] = (o, k as u8, v);
                nk += 1;
            }
        }
        keys[..nk].sort_unstable_by_key(|x| x.0);
        let mut base = [(0u8, 0.0f64); 128];
        let mut nb = 0;
        let mut seen = [false; 128];
        for &(_, k, v) in &keys[..nk] {
            for &iv in &chord[..clen] {
                let m = k as i32 + iv;
                if (0..128).contains(&m) && !seen[m as usize] {
                    seen[m as usize] = true;
                    base[nb] = (m as u8, v);
                    nb += 1;
                }
            }
        }
        if nb == 0 {
            self.arp_on = false;
            return;
        }
        if a.mode != ArpMode::Played {
            base[..nb].sort_unstable_by_key(|x| x.0);
        }
        let gate = (a.gate * l as f64 + 0.5).floor().max(1.0) as u64;
        let step = self.arp_step;
        let count = self.arp_count;
        self.arp_step += 1;
        self.arp_count += 1;
        if a.mode == ArpMode::Chord {
            let o = pk * (step % a.octaves) as i32;
            for &(m, v) in &base[..nb] {
                if m as i32 + o <= 127 {
                    self.arp_play((m as i32 + o) as u8, v, gate);
                }
            }
            return;
        }
        let mut exp = [(0u8, 0.0f64); 512];
        let mut n = 0;
        for o in 0..a.octaves as i32 {
            for &(m, v) in &base[..nb] {
                if m as i32 + pk * o <= 127 {
                    exp[n] = ((m as i32 + pk * o) as u8, v);
                    n += 1;
                }
            }
        }
        let n64 = n as u64;
        let i = match a.mode {
            ArpMode::Down => (n64 - 1 - step % n64) as usize,
            ArpMode::UpDown if n == 1 => 0,
            ArpMode::UpDown => {
                let c = 2 * n64 - 2;
                let idx = step % c;
                (if idx < n64 { idx } else { c - idx }) as usize
            }
            ArpMode::Random => {
                let u = hash_uniform(seed, TAG_ARP, 0, count as i64);
                (((u + 1.0) / 2.0 * n as f64) as usize).min(n - 1)
            }
            _ => (step % n64) as usize,
        };
        self.arp_play(exp[i].0, exp[i].1, gate);
    }

    fn arp_play(&mut self, note: u8, vel: f64, gate: u64) {
        self.start_note(note, vel);
        if self.arp_noffs < ARP_OFFS {
            self.arp_offs[self.arp_noffs] = (self.clock + gate, note);
            self.arp_noffs += 1;
        } else {
            self.release_note(note, 0.0);
        }
    }

    fn start_note(&mut self, note: u8, vel: f64) {
        let Some(p) = self.patch.as_deref() else { return };
        let ord = self.note_counter;
        self.note_counter += 1;
        self.key_ch[note as usize & 127] = self.cur_ch;
        self.key_vid[note as usize & 127] = self.cur_vid;
        if p.mono {
            self.mono_on(note, vel, ord);
            return;
        }
        // free voice, else steal the oldest
        let idx = match self.voices.iter().position(|v| !v.active) {
            Some(i) => i,
            None => (0..self.voices.len()).min_by_key(|&i| self.voices[i].age).unwrap_or(0),
        };
        let old = &self.voices[idx];
        if old.active {
            let (vid, ch, n) = (old.vid, old.ch, old.note);
            self.push_ended(vid, ch, n, 0);
        }
        self.voices[idx].let_go_streams();
        self.voices[idx] = self.fresh_voice(note, vel, ord);
    }

    /// Per-note tuning from the host (CLAP / VST3 note expressions, MIDI 2.0 per-note pitch): `semitones` off the
    /// key's pitch, for the voices playing that key.
    pub fn set_note_tuning(&mut self, note: u8, semitones: f32) {
        for v in self.voices.iter_mut().filter(|v| v.active && v.note == note) {
            v.expr_tune = semitones as f64;
        }
    }

    pub fn note_off(&mut self, note: u8) {
        self.note_off_vel(note, 0.5);
    }

    /// Key-up with its release velocity (0..1; 0.5 = normal): source release_velocity = (vel - 0.5) x 2.
    pub fn note_off_vel(&mut self, note: u8, vel: f32) {
        let Some(kd) = self.keys_down.get_mut(note as usize).map(std::mem::take) else { return };
        let rv = if vel.is_finite() { (vel.clamp(0.0, 1.0) as f64 - 0.5) * 2.0 } else { 0.0 };
        self.key_rv[note as usize] = rv;
        if self.patch.as_deref().is_some_and(|p| p.arp.is_some()) {
            // the arpeggiator plays its own notes: the host's voice for this key ends here
            let (vid, ch) = (self.key_vid[note as usize], self.key_ch[note as usize]);
            self.push_ended(vid, ch, note, 0);
            if self.sustain && kd.0 > 0.0 {
                self.arp_sus[note as usize] = kd;
            } else if !self.arp_pool_any() {
                self.arp_on = false;
            }
            return;
        }
        if self.sustain {
            if let Some(s) = self.sustained.get_mut(note as usize) {
                *s = true;
                return;
            }
        }
        self.release_key(note);
    }

    fn release_note(&mut self, note: u8, rv: f64) {
        let Some(p) = self.patch.as_deref() else { return };
        if p.mono {
            self.mono_off(note, rv);
            return;
        }
        let tail = self.tail();
        for v in self.voices.iter_mut() {
            if v.active && v.note == note && v.off.is_none() {
                let off = v.t.max(v.seg_on + 1);
                v.off = Some(off);
                v.kill_at = Some(off + tail);
                v.rv = rv;
            }
        }
    }

    pub fn all_notes_off(&mut self) {
        for i in 0..self.voices.len() {
            let v = &mut self.voices[i];
            let (was, vid, ch, n) = (v.active, v.vid, v.ch, v.note);
            v.active = false;
            v.let_go_streams();
            if was {
                self.push_ended(vid, ch, n, 0);
            }
        }
        self.stack_len = 0;
        self.sustain = false;
        self.sustained = [false; 128];
        self.keys_down = [(0.0, 0); 128];
        self.arp_sus = [(0.0, 0); 128];
        self.arp_on = false;
        self.arp_noffs = 0;
    }

    fn tail(&self) -> u64 {
        let p = self.patch.as_deref().unwrap();
        ((2.0 * p.patch.envelopes.amp.release_s * self.sr as f64) as u64 + 64).max(p.release_tail)
    }

    // ---- mono / legato (see Python `_mono_plans`)

    fn mono_on(&mut self, note: u8, vel: f64, ord: u64) {
        let p = self.patch.as_deref().unwrap();
        let (legato, glide_always, glide) = (p.legato, p.glide_always, p.glide_tau > 0.0);
        let held = self.stack_len > 0;
        if self.stack_len == MONO_STACK {
            self.stack.copy_within(1.., 0);
            self.stack_len -= 1;
        }
        self.stack[self.stack_len] = (note, vel, ord);
        self.stack_len += 1;
        if !self.voices[0].alive() {
            let from = self.mono_used.then_some(self.voices[0].pitch);
            let mut v = self.fresh_voice(note, vel, ord);
            if let (true, true, Some(f)) = (glide, glide_always, from) {
                v.glide_from = f;
                v.glide_t0 = 0;
                v.gliding = true;
            }
            self.voices[0].let_go_streams();
            self.voices[0] = v;
            self.mono_used = true;
        } else if held {
            self.mono_change(note, vel, ord, !legato, glide);
        } else {
            self.mono_change(note, vel, ord, true, glide && glide_always);
        }
    }

    fn mono_off(&mut self, note: u8, rv: f64) {
        let Some(idx) = (0..self.stack_len).rev().find(|&k| self.stack[k].0 == note) else { return };
        let was_top = idx == self.stack_len - 1;
        self.stack.copy_within(idx + 1..self.stack_len, idx);
        self.stack_len -= 1;
        if !was_top || !self.voices[0].alive() {
            return;
        }
        if self.stack_len > 0 {
            let (n, vel, ord) = self.stack[self.stack_len - 1];
            let p = self.patch.as_deref().unwrap();
            let (legato, glide) = (p.legato, p.glide_tau > 0.0);
            self.mono_change(n, vel, ord, !legato, glide);
        } else {
            let tail = self.tail();
            let v = &mut self.voices[0];
            let off = v.t.max(v.seg_on + 1);
            v.off = Some(off);
            v.kill_at = Some(off + tail);
            v.rv = rv;
        }
    }

    /// Move the mono voice to `note`: retrigger the envelopes (from their current level) or not, glide or jump.
    fn mono_change(&mut self, note: u8, vel: f64, ord: u64, retrig: bool, glide: bool) {
        let p = self.patch.as_deref().unwrap();
        let (seed, kp) = (p.patch.seed, p.key_pitch[note as usize & 127]);
        let v = &mut self.voices[0];
        if retrig {
            v.env_start = v.env_last;
            v.env_run = [EnvRun::default(); N_ENV];
            v.seg_on = v.t;
            v.vel = vel;
            v.ord = ord;
            v.note_rand = std::array::from_fn(|j| hash_uniform(seed, TAG_NOTE_RANDOM, ord, j as i64));
        }
        v.off = None;
        v.kill_at = None;
        v.note = note;
        v.ch = self.key_ch[note as usize & 127];
        let vid = self.key_vid[note as usize & 127];
        if v.vid != vid {
            // the host's old voice no longer sounds here; its modulation goes with it
            if let (Some(id), true) = (v.vid, self.n_ended < MAX_ENDED) {
                self.ended[self.n_ended] = (id, v.ch, v.note, 0);
                self.n_ended += 1;
            }
            v.vid = vid;
            v.moff = [Ramp::default(); MAX_MACROS];
            v.poly = false;
        }
        v.target = kp;
        if glide {
            v.glide_from = v.pitch; // where the voice was on the previous sample
            v.glide_t0 = v.t;
            v.gliding = true;
        } else {
            v.gliding = false;
            v.pitch = kp;
        }
    }

    /// Render `out_l.len()` samples, overwriting the buffers.
    pub fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        self.process_keyed(out_l, out_r, &[]);
    }

    /// As `process`, with the sidechain input's peak per sample (`key`, same length, or empty = silent).
    pub fn process_keyed(&mut self, out_l: &mut [f32], out_r: &mut [f32], key: &[f32]) {
        self.process_io(out_l, out_r, key, [&[], &[]]);
    }

    /// As `process_keyed`, with the Sidechain input's audio (`inp`, left and right, same length, or empty =
    /// silent) for live granular oscillators.
    pub fn process_io(&mut self, out_l: &mut [f32], out_r: &mut [f32], key: &[f32], inp: [&[f32]; 2]) {
        // split the buffer where the arpeggiator plays or ends a note
        let n = out_l.len();
        let mut pos = 0;
        while pos < n {
            self.arp_due();
            let end = match self.arp_next_event() {
                Some(t) => (pos + t.saturating_sub(self.clock).max(1) as usize).min(n),
                None => n,
            };
            let ip = [key_part(inp[0], pos, end), key_part(inp[1], pos, end)];
            self.process_span(&mut out_l[pos..end], &mut out_r[pos..end], key_part(key, pos, end), ip);
            pos = end;
        }
    }

    fn process_span(&mut self, out_l: &mut [f32], out_r: &mut [f32], key: &[f32], inp: [&[f32]; 2]) {
        if self.pending.is_none() {
            return self.render_block(out_l, out_r, key, inp);
        }
        // fading out the old patch before a preset switch
        let n = out_l.len();
        let m = self.fade_left.min(n);
        let ip = [key_part(inp[0], 0, m), key_part(inp[1], 0, m)];
        self.render_block(&mut out_l[..m], &mut out_r[..m], key_part(key, 0, m), ip); // applies the fade (before the DC blocker)
        self.fade_left -= m;
        if self.fade_left == 0 {
            self.finish_pending();
            if m < n {
                let ip = [key_part(inp[0], m, n), key_part(inp[1], m, n)];
                self.render_block(&mut out_l[m..], &mut out_r[m..], key_part(key, m, n), ip);
            }
        }
    }

    fn render_block(&mut self, out_l: &mut [f32], out_r: &mut [f32], key: &[f32], inp: [&[f32]; 2]) {
        out_l.fill(0.0);
        out_r.fill(0.0);
        let n = out_l.len();
        // the effects run inside the chunk loop below, while `p` is borrowed: take them out of the patch meanwhile
        // (std::mem::take leaves an empty Vec: no allocation)
        let (mut fx, mut live) = match self.patch.as_deref_mut() {
            Some(p) => (std::mem::take(&mut p.fx), std::mem::take(&mut p.live)),
            None => (Vec::new(), Vec::new()),
        };
        let Some(p) = self.patch.as_deref() else {
            self.clock += n as u64;
            return;
        };
        let sr = self.sr as f64;
        let wait = self.offline;
        let bpm = self.bpm;
        let mtarget = self.macro_target;
        let mut mcur = self.macro_cur;
        let ctarget = self.ctl_target;
        let mut ccur = self.ctl_cur;
        let bend_range = p.patch.voice.bend_range as f64;
        let amp_env = &p.patch.envelopes.amp;
        let vel_exp = 2.0 * p.patch.master.velocity_sensitivity as f64;
        let seed = p.patch.seed;
        let lfo_rates: [f64; MAX_LFOS] = std::array::from_fn(|i| {
            p.lfos.get(i).map_or(0.0, |l| match l.sync_beats {
                Some(b) => 1.0 / (b * 60.0 / self.bpm),
                None => l.rate_hz,
            })
        });
        let lfo_edges: [f64; MAX_LFOS] = std::array::from_fn(|i| lfo_edge(lfo_rates[i]));
        let mut rng = self.rng;
        let clock = self.clock;
        let beats_per_sample = self.bpm / 60.0 / sr;
        let transport = self.transport;
        let mut glfo = [[0.0f64; CHUNK]; MAX_LFOS];
        let mut gph = self.glfo_ph;

        for c0 in (0..n).step_by(CHUNK) {
        let c1 = (c0 + CHUNK).min(n);
        // macro knobs glide toward their targets, one step per chunk
        let k = 1.0 - (-((c1 - c0) as f64) / (MACRO_SMOOTH_S * sr)).exp();
        let mut moved = false;
        for (c, t) in mcur.iter_mut().zip(mtarget) {
            if *c != t {
                *c = if (t - *c).abs() < 1e-5 { t } else { *c + (t - *c) * k };
                moved = true;
            }
        }
        if moved && !p.fx_lfo {
            modulate_fx(&mut fx, &p.fx_routes, &mcur, &[0.0; MAX_LFOS], sr);
        }
        for (j, (c, t)) in ccur.iter_mut().zip(ctarget).enumerate() {
            if *c != t {
                let tau = if j == 2 { BEND_SMOOTH_S } else { MACRO_SMOOTH_S };
                let kk = 1.0 - (-((c1 - c0) as f64) / (tau * sr)).exp();
                *c = if (t - *c).abs() < 1e-5 { t } else { *c + (t - *c) * kk };
            }
        }
        let bend = ccur[2] * bend_range;
        for (li, l) in p.lfos.iter().enumerate() {
            if l.retrigger {
                continue;
            }
            if p.lfo_rate_modded[li] {
                // knobs / wheel set this LFO's speed: integrate its phase (no song lock)
                let mut gs = [0.0f64; N_SRC + 1];
                gs[S_ONE] = 1.0;
                gs[S_MACRO..S_MACRO + MAX_MACROS].copy_from_slice(&mcur);
                gs[S_WHEEL] = ccur[0];
                gs[S_AT] = ccur[1];
                gs[S_SLIDE] = ccur[3];
                let m: f64 = p.routes.iter().filter(|r| r.tgt == T_LFO_RATE + li).map(|r| r.value(&gs)).sum();
                let inc = lfo_rates[li] * 2f64.powf(m.clamp(-8.0, 8.0)) / sr;
                for i in c0..c1 {
                    glfo[li][i - c0] = lfo_value(l, gph[li], lfo_edges[li], seed, li, GLOBAL);
                    gph[li] += inc;
                }
                continue;
            }
            for i in c0..c1 {
                let abs = clock + i as u64;
                let ph = match (l.sync_beats, transport) {
                    // locked to the song position while the host plays
                    (Some(b), Some((b0, c0_))) => l.phase + (b0 + (abs - c0_) as f64 * beats_per_sample) / b,
                    _ => l.phase + lfo_rates[li] * abs as f64 / sr,
                };
                glfo[li][i - c0] = lfo_value(l, ph, lfo_edges[li], seed, li, GLOBAL);
            }
        }
        // live input: freeze (macros and the mod wheel), then record this chunk before the voices read it
        for ring in live.iter_mut() {
            let mut gs = [0.0f64; N_SRC + 1];
            gs[S_ONE] = 1.0;
            gs[S_MACRO..S_MACRO + MAX_MACROS].copy_from_slice(&mcur);
            gs[S_WHEEL] = ccur[0];
            let t = T_OSC + ring.oi * OSC_T + O_FREEZE;
            let m: f64 = p.routes.iter().filter(|r| r.tgt == t).map(|r| r.value(&gs)).sum();
            ring.frozen = ring.freeze + m >= 0.5;
            ring.w0 = ring.w;
            if !ring.frozen {
                let len = ring.ch[0].len() as u64;
                for i in c0..c1 {
                    let slot = (ring.w % len) as usize;
                    ring.ch[0][slot] = inp[0].get(i).copied().unwrap_or(0.0);
                    ring.ch[1][slot] = inp[1].get(i).copied().unwrap_or(0.0);
                    ring.w += 1;
                }
            }
        }
        let chan = self.chan;
        let mut ended = self.ended;
        let mut n_ended = self.n_ended;
        let voice_bufs = self.voices.iter_mut().zip(self.combs.iter_mut()).zip(self.strings.chunks_mut(MAX_OSCS * OSC_BUF));
        for ((v, combs), strings) in voice_bufs.filter(|((v, _), _)| v.active) {
            let vel_gain = v.vel.max(1e-6).powf(vel_exp);
            let mut tg = [0.0f64; N_TGT];
            for i in c0..c1 {
                if let Some(k) = v.kill_at {
                    if v.t >= k {
                        v.active = false;
                        v.let_go_streams();
                        if let (Some(id), true) = (v.vid, n_ended < MAX_ENDED) {
                            ended[n_ended] = (id, v.ch, v.note, i as u32);
                            n_ended += 1;
                        }
                        break;
                    }
                }
                let abs = clock + i as u64;

                // pitch (glide: exponential approach, ~99% in glide_s)
                if v.gliding {
                    let k = (v.t - v.glide_t0) as f64 / sr;
                    if k > 40.0 * p.glide_tau {
                        v.gliding = false;
                        v.pitch = v.target;
                    } else {
                        v.pitch = v.target + (v.glide_from - v.target) * (-k / p.glide_tau).exp();
                    }
                }
                let pitch = v.pitch + v.expr_tune;

                // envelopes, relative to the current key-down segment
                let trel = v.t - v.seg_on;
                let offrel = v.off.map(|o| o - v.seg_on);
                let mut src = [0.0f64; N_SRC + 1];
                src[S_ONE] = 1.0;
                src[S_VEL] = v.vel;
                src[S_KEY] = (pitch - 60.0) / 12.0;
                src[S_RAND] = v.note_rand[0];
                src[S_RAND2] = v.note_rand[1];
                src[S_RAND2 + 1] = v.note_rand[2];
                src[S_MACRO..S_MACRO + MAX_MACROS].copy_from_slice(&mcur);
                if v.poly {
                    // polyphonic modulation: this voice's knobs sit off the shared ones
                    for (m, r) in v.moff.iter().enumerate() {
                        src[S_MACRO + m] = (mcur[m] + r.at(abs)).clamp(0.0, 1.0);
                    }
                }
                src[S_RELV] = if offrel.is_some_and(|o| trel >= o) { v.rv } else { 0.0 };
                src[S_WHEEL] = ccur[0];
                // per-note expression (MPE channel, host note expression) or the whole keyboard's, whichever is higher
                let cx = &chan[v.ch as usize & 15];
                src[S_AT] = ccur[1].max(cx[X_PRESS].at(abs).max(v.nexpr[X_PRESS].at(abs)));
                src[S_SLIDE] = ccur[3].max(cx[X_SLIDE].at(abs).max(v.nexpr[X_SLIDE].at(abs)));
                let bend = bend + cx[X_BEND].at(abs) + v.nexpr[X_BEND].at(abs);
                for (li, l) in p.lfos.iter().enumerate() {
                    let w = if l.retrigger {
                        if p.lfo_rate_modded[li] {
                            if trel == 0 {
                                v.lfo_ph[li] = l.phase;
                            }
                            lfo_value(l, v.lfo_ph[li], lfo_edges[li], seed, li, v.ord)
                        } else {
                            lfo_value(l, l.phase + lfo_rates[li] * trel as f64 / sr, lfo_edges[li], seed, li, v.ord)
                        }
                    } else {
                        glfo[li][i - c0]
                    };
                    let fade = if l.fade_in_s > 0.0 { (trel as f64 / sr / l.fade_in_s).clamp(0.0, 1.0) } else { 1.0 };
                    src[li] = w * fade;
                }
                // envelope times follow modulation read at key-down (envelopes can't be sources here)
                if trel == 0 && p.env_time_modded.iter().any(|&m| m) {
                    let mut m = [0.0f64; 9];
                    for r in p.routes.iter().filter(|r| (T_ENVT..T_ENVT + 9).contains(&r.tgt)) {
                        m[r.tgt - T_ENVT] += r.value(&src);
                    }
                    v.env_scale = std::array::from_fn(|e| std::array::from_fn(|j| 2f64.powf(m[e * 3 + j].clamp(-8.0, 8.0))));
                    v.env_rel_m = [m[2], m[5], m[8]];
                }
                // key-up: release_velocity joins the release times
                if offrel == Some(trel) && p.relv_env.iter().any(|&a| a != 0.0) {
                    for e in 0..3 {
                        v.env_scale[e][2] = 2f64.powf((v.env_rel_m[e] + p.relv_env[e] * v.rv).clamp(-8.0, 8.0));
                    }
                }
                let a = env_next(amp_env, v.env_scale[0], &mut v.env_run[E_AMP], trel, offrel, v.env_start[E_AMP], v.env_last[E_AMP], sr);
                v.env_last[E_AMP] = a;
                src[S_AMP] = a;
                if let Some(e) = &p.env1 {
                    let x = env_next(e, v.env_scale[1], &mut v.env_run[1], trel, offrel, v.env_start[1], v.env_last[1], sr);
                    v.env_last[1] = x;
                    src[S_ENV1] = x;
                }
                if let Some(e) = &p.env2 {
                    let x = env_next(e, v.env_scale[2], &mut v.env_run[2], trel, offrel, v.env_start[2], v.env_last[2], sr);
                    v.env_last[2] = x;
                    src[S_ENV2] = x;
                }

                // mod matrix (summed in list order, as Python). Targets no route writes stay 0.
                for r in &p.routes {
                    tg[r.tgt] = 0.0;
                }
                for r in &p.routes {
                    tg[r.tgt] += r.value(&src);
                }
                for (li, l) in p.lfos.iter().enumerate().filter(|_| p.any_retrig_rate) {
                    if l.retrigger && p.lfo_rate_modded[li] {
                        v.lfo_ph[li] += lfo_rates[li] * 2f64.powf(tg[T_LFO_RATE + li].clamp(-8.0, 8.0)) / sr;
                    }
                }

                // oscillators
                let (mut l, mut r) = (0.0f64, 0.0f64);
                // release samples: added after the filters and envelopes
                let (mut post_l, mut post_r) = (0.0f64, 0.0f64);
                // per oscillator, first unison voice: waveform x own envelope (cross FM, ring mod), and where in
                // this sample it began a cycle (hard sync)
                let mut osig = [0.0f64; MAX_OSCS];
                let mut ocyc = [f64::NAN; MAX_OSCS];
                for (oi, osc) in p.oscs.iter().enumerate() {
                    let to = T_OSC + oi * OSC_T;
                    let mut level = if p.modded[to + O_LEVEL] { db(osc.level_db + tg[to + O_LEVEL]) } else { osc.level };
                    let pan_modded = p.modded[to + O_PAN];
                    let mut oenv = 1.0;
                    if let Some(e) = &osc.amp_env {
                        let k = E_OSC + oi;
                        let x = env_next(e, [1.0; 3], &mut v.env_run[k], trel, offrel, v.env_start[k], v.env_last[k], sr);
                        v.env_last[E_OSC + oi] = x;
                        level *= x;
                        oenv = x;
                    }
                    // unison detune, per sample when modulated (as np.linspace would place the copies)
                    let ratios = if osc.unison > 1 && p.modded[to + O_DET] {
                        let d = (osc.detune_cents + tg[to + O_DET]).clamp(0.0, 100.0) / 2.0;
                        let un = osc.unison;
                        std::array::from_fn(|i| {
                            if i < un {
                                let fr = i as f64 / (un - 1) as f64;
                                2f64.powf((-d + fr * (2.0 * d)) / 100.0 / 12.0)
                            } else {
                                1.0
                            }
                        })
                    } else {
                        osc.ratios
                    };
                    let xph = match osc.fm_from {
                        Some(k) => (osc.fm_amount + tg[to + O_XFM]).clamp(0.0, 40.0) * osig[k],
                        None => 0.0,
                    };
                    let ring = osc.ring_with.map(|k| {
                        let ra = (osc.ring_amount + tg[to + O_RING]).clamp(0.0, 1.0);
                        1.0 - ra + ra * osig[k]
                    });
                    let pan = osc.pan + tg[to + O_PAN];
                    match &osc.kind {
                        OscKind::Noise { color, stereo } => {
                            let mut ns = [0.0f32; 2];
                            for ch in 0..(if *stereo { 2 } else { 1 }) {
                                let w = rng.gauss();
                                ns[ch] = match color {
                                    NoiseColor::White => w * 0.3,
                                    NoiseColor::Pink => v.pink[oi][ch].next(w) * 0.3 / 3.0,
                                    NoiseColor::Brown => {
                                        let b = &mut v.brown[oi][ch];
                                        *b = (*b + w * 0.02) * 0.998;
                                        *b * 0.3 / 0.32
                                    }
                                };
                            }
                            if !*stereo {
                                ns[1] = ns[0];
                            }
                            let (gl, gr) = if pan_modded { pan_gains(pan) } else { osc.gains[0] };
                            l += ns[0] as f64 * level * gl;
                            r += ns[1] as f64 * level * gr;
                        }
                        OscKind::Table { position, pw, modulatable_position } => {
                            let base = osc.fixed_midi.unwrap_or(pitch) + osc.offset;
                            let pm = tg[T_PITCH] + bend + tg[to + O_PITCH];
                            let t = osc.tables.as_ref().unwrap();
                            let table = if osc.fixed_midi.is_some() {
                                &t[0]
                            } else {
                                &t[((pitch - 1e-6).ceil().clamp(0.0, 127.0)) as usize]
                            };
                            let pos = match pw {
                                Some(w) => pw_to_position(w + tg[to + O_PW]),
                                None if *modulatable_position => (position + tg[to + O_POS]).clamp(0.0, 1.0),
                                None => *position,
                            };
                            let key = base + pm;
                            let f0 = if key == v.f0_cache[oi].0 {
                                v.f0_cache[oi].1
                            } else {
                                let f = midi_to_hz(key);
                                v.f0_cache[oi] = (key, f);
                                f
                            };
                            if osc.plain {
                                // no interactions: the original tight loop
                                for u in 0..osc.unison {
                                    let f = if u == 0 && osc.unison == 1 { f0 } else { f0 * ratios[u] };
                                    let ph = &mut v.phase[oi][u];
                                    *ph = (*ph + f / sr).fract();
                                    let s = tables::lookup(table, *ph, pos as f32) as f64 * level;
                                    let (gl, gr) = if pan_modded {
                                        let (gl, gr) = pan_gains(pan + osc.spreads[u]);
                                        (gl * osc.ugain, gr * osc.ugain)
                                    } else {
                                        osc.gains[u]
                                    };
                                    l += s * gl;
                                    r += s * gr;
                                }
                                continue;
                            }
                            let xoff = xph / TAU;
                            let w = |x: f64| tables::lookup(table, x.rem_euclid(1.0), pos as f32) as f64;
                            for u in 0..osc.unison {
                                let f = if u == 0 && osc.unison == 1 { f0 } else { f0 * ratios[u] };
                                let inc = f / sr;
                                let old = v.phase[oi][u];
                                let mut ph = (old + inc).fract();
                                let mut s = if let Some(k) = osc.sync_to {
                                    // restart where the source began a cycle; polyBLEP over this and the held sample
                                    let t = ocyc[k];
                                    let held = &mut v.held[oi][u];
                                    let cur = if t.is_nan() {
                                        w(ph + xoff)
                                    } else {
                                        let pa = (ph - t * inc).rem_euclid(1.0);
                                        let skip = 1.0 / table.harmonics as f64;
                                        ph = (skip + t * inc).fract();
                                        let j = w(skip + xoff) - w(pa + xoff);
                                        *held += j / 2.0 * (t * t);
                                        w(ph + xoff) - j / 2.0 * ((1.0 - t) * (1.0 - t))
                                    };
                                    std::mem::replace(held, cur)
                                } else if osc.fm_from.is_some() {
                                    w(ph + xoff)
                                } else {
                                    tables::lookup(table, ph, pos as f32) as f64
                                };
                                v.phase[oi][u] = ph;
                                if let Some(g) = ring {
                                    s *= g;
                                }
                                if u == 0 && osc.is_source {
                                    osig[oi] = s * oenv;
                                    if osc.sync_to.is_none() && ph < old {
                                        ocyc[oi] = ph / inc;
                                    }
                                }
                                if !osc.audible {
                                    continue;
                                }
                                let s = s * level;
                                let (gl, gr) = if pan_modded {
                                    let (gl, gr) = pan_gains(pan + osc.spreads[u]);
                                    (gl * osc.ugain, gr * osc.ugain)
                                } else {
                                    osc.gains[u]
                                };
                                l += s * gl;
                                r += s * gr;
                            }
                        }
                        OscKind::Sampler(zones) => {
                            // recorded samples (Python: sampler_wave, same arithmetic)
                            let st = &mut v.samp[oi];
                            if trel == 0 {
                                // key-down: the zones this key, velocity, random number and round-robin step pick
                                let u = (hash_uniform(seed, TAG_SAMPLER + oi as u64, v.ord, 0) + 1.0) / 2.0;
                                let key = v.note as i64;
                                st.let_go();
                                for (zi, z) in zones.iter().enumerate() {
                                    if !z.release
                                        && z.lo_key <= key
                                        && key <= z.hi_key
                                        && z.lo_vel <= v.vel
                                        && v.vel <= z.hi_vel
                                        && z.rand_lo <= u
                                        && u < z.rand_hi
                                        && v.ord % z.seq_len + 1 == z.seq_pos
                                    {
                                        st.z[st.n] = zi;
                                        st.pos[st.n] = z.offset;
                                        st.looping[st.n] = z.mode != LOOP_NONE;
                                        st.live[st.n] = true;
                                        st.slot[st.n] = z.data.stream.and_then(|si| stream::pool().claim(si.key, z.offset as usize, si.resident));
                                        st.n += 1;
                                        if st.n == MAX_LAYERS {
                                            break;
                                        }
                                    }
                                }
                            }
                            let note = osc.fixed_midi.unwrap_or(pitch);
                            let pm = tg[T_PITCH] + bend + tg[to + O_PITCH];
                            let released = offrel == Some(trel);
                            if released && zones.iter().any(|z| z.release) {
                                // key-up: the release zones, replacing any still playing from an earlier key-up
                                let rs = &mut v.rel[oi];
                                let u = (hash_uniform(seed, TAG_SAMPLER + oi as u64, v.ord, 1) + 1.0) / 2.0;
                                let key = v.note as i64;
                                let held = trel as f64 / sr;
                                rs.let_go();
                                for (zi, z) in zones.iter().enumerate() {
                                    if z.release
                                        && z.lo_key <= key
                                        && key <= z.hi_key
                                        && z.lo_vel <= v.vel
                                        && v.vel <= z.hi_vel
                                        && z.rand_lo <= u
                                        && u < z.rand_hi
                                        && v.ord % z.seq_len + 1 == z.seq_pos
                                    {
                                        let ex = (note - z.root) * z.keytrack + z.tune + osc.offset;
                                        let g = db(z.gain_db - z.rt_decay * held) * db(osc.level_db) * vel_gain;
                                        let (gl, gr) = pan_gains(osc.pan + z.pan);
                                        rs.z[rs.n] = zi;
                                        rs.pos[rs.n] = z.offset;
                                        rs.slot[rs.n] = z.data.stream.and_then(|si| stream::pool().claim(si.key, z.offset as usize, si.resident));
                                        rs.inc[rs.n] = 2f64.powf(ex / 12.0) * z.rate;
                                        (rs.gl[rs.n], rs.gr[rs.n]) = (g * gl, g * gr);
                                        rs.n += 1;
                                        if rs.n == MAX_LAYERS {
                                            break;
                                        }
                                    }
                                }
                            }
                            let rs = &mut v.rel[oi];
                            for j in 0..rs.n {
                                let z = &zones[rs.z[j]];
                                let m = rs.pos[j];
                                if m >= z.data.frames as f64 {
                                    if let Some(h) = rs.slot[j].take() {
                                        stream::pool().release(h);
                                    }
                                    continue;
                                }
                                let d = &z.data;
                                let h = rs.slot[j];
                                if let (Some(h), Some(si)) = (h, d.stream) {
                                    stream::pool().touch(h, m as usize, si.resident);
                                }
                                let yl = d.read(0, m, h, wait);
                                let yr = if d.ch.len() > 1 { d.read(1, m, h, wait) } else { yl };
                                post_l += yl * rs.gl[j];
                                post_r += yr * rs.gr[j];
                                rs.pos[j] += rs.inc[j];
                            }
                            for j in 0..st.n {
                                if !st.live[j] {
                                    continue;
                                }
                                let z = &zones[st.z[j]];
                                if released && z.mode == LOOP_SUSTAIN && st.looping[j] {
                                    // key-up: the loop lets go; play on from where it was
                                    st.pos[j] = z.wrap(st.pos[j]);
                                    st.looping[j] = false;
                                }
                                let m = if st.looping[j] { z.wrap(st.pos[j]) } else { st.pos[j] };
                                let d = &z.data;
                                if m >= d.frames as f64 {
                                    st.live[j] = false;
                                    if let Some(h) = st.slot[j].take() {
                                        stream::pool().release(h);
                                    }
                                    continue;
                                }
                                let h = st.slot[j];
                                if let (Some(h), Some(si)) = (h, d.stream) {
                                    stream::pool().touch(h, m as usize, si.resident);
                                }
                                let mut y = [0.0f64; 2];
                                for (c, yc) in y.iter_mut().enumerate().take(d.ch.len()) {
                                    *yc = d.read(c, m, h, wait);
                                }
                                if d.ch.len() == 1 {
                                    y[1] = y[0];
                                }
                                let ex = (note - z.root) * z.keytrack + z.tune + osc.offset + pm;
                                st.pos[j] += 2f64.powf(ex / 12.0) * z.rate;
                                let (gl, gr) = pan_gains(pan + z.pan);
                                l += y[0] * z.gain * gl * level;
                                r += y[1] * z.gain * gr * level;
                            }
                        }
                        OscKind::Granular(gs) => {
                            // a grain cloud (Python: granular_wave)
                            let t = osc.tables.as_deref().map_or(&[][..], |v| &v[..]);
                            let st = &mut v.grains[oi];
                            let vt = v.t;
                            let held = v.off.is_none_or(|o| vt < o);
                            if held && vt >= st.next {
                                let tag = TAG_GRAIN + oi as u64;
                                let u: [f64; 6] = std::array::from_fn(|j| hash_uniform(seed, tag, v.ord, (8 * st.count + j as u64) as i64));
                                st.count += 1;
                                let d = (gs.density * 2f64.powf(tg[to + O_DENS].clamp(-10.0, 10.0))).clamp(0.5, 2000.0);
                                st.next = vt + ((sr / d * (1.0 + gs.jitter * u[0]) + 0.5).floor().max(1.0) as u64);
                                let len = ((gs.grain_ms / 1000.0 * 2f64.powf(tg[to + O_GRAIN].clamp(-10.0, 10.0)) * sr + 0.5).floor())
                                    .max(16.0)
                                    .min(sr.round()) as u64;
                                if let Some(slot) = st.grains.iter_mut().find(|g| g.k >= g.len) {
                                    let so = grain_snap(gs.pitch_spread * u[1], gs.snap);
                                    let key = pitch + osc.offset + tg[T_PITCH] + bend + tg[to + O_PITCH] + so;
                                    let f = midi_to_hz(key);
                                    let tk = (pitch + so - 1e-6).ceil().clamp(0.0, 127.0) as usize;
                                    let pos = (gs.position + tg[to + O_POS]).clamp(0.0, 1.0);
                                    let gpos = (pos + gs.position_spread * u[2]).clamp(0.0, 1.0);
                                    let (gl, gr) = pan_gains(osc.pan + tg[to + O_PAN] + gs.pan_spread * u[3]);
                                    let gain = GRAIN_GAIN / (d * len as f64 / sr).max(1.0).min(MAX_GRAINS as f64).sqrt();
                                    *slot = Grain { ph0: (u[4] + 1.0) / 2.0, inc: f / sr, k: 0, len, gain, pos: gpos as f32, gl, gr, tk, ..Default::default() };
                                    if let (Some(cap), Some(ring)) = (gs.live, live.iter().find(|r| r.oi == oi)) {
                                        // the live input: D frames back from the newest, clear of the write head
                                        let inc = 2f64.powf((key - gs.root) / 12.0);
                                        let l = len as f64;
                                        let dmin = if ring.frozen { inc * l + 4.0 } else { ((inc - 1.0) * l + 4.0).max(4.0) };
                                        let dd = (gpos * cap as f64).max(dmin).min(cap as f64);
                                        slot.sp0 = ring.w_at(i - c0) as f64 - dd;
                                        slot.sinc = inc;
                                    } else if let Some(sd) = &gs.sample {
                                        // a sample: read from gpos of its length, at the note's pitch over its root
                                        slot.sp0 = gpos * (sd.frames as f64 - 1.0);
                                        slot.sinc = 2f64.powf((key - gs.root) / 12.0) * (sd.sr / sr);
                                    } else {
                                        // as tables::lookup computes them, once per grain
                                        let frames = t[tk].frames;
                                        let p = slot.pos.clamp(0.0, 1.0) * (frames - 1) as f32;
                                        let f0 = (p as usize).min(frames - 2);
                                        (slot.ph, slot.fo, slot.ff) = (slot.ph0, f0 * tables::TABLE_LEN, p - f0 as f32);
                                    }
                                    let seg = if 0.5 / (len as f64) < gs.rise { 0 } else { 1 };
                                    slot.window_segment(gs.rise, seg);
                                }
                            }
                            let rise = gs.rise;
                            for g in st.grains.iter_mut().filter(|g| g.k < g.len) {
                                // the window, by a rotating phasor (Python evaluates the cosine; same to ~1e-12)
                                if g.seg == 0 && (g.k as f64 + 0.5) / g.len as f64 >= rise {
                                    g.window_segment(rise, 1);
                                }
                                let w = if g.seg == 0 { 0.5 - 0.5 * g.wc } else { 0.5 + 0.5 * g.wc };
                                (g.wc, g.ws) = (g.wc * g.rc - g.ws * g.rs, g.ws * g.rc + g.wc * g.rs);
                                if let (Some(_), Some(ring)) = (gs.live, live.iter().find(|r| r.oi == oi)) {
                                    let mp = g.sp0 + g.sinc * g.k as f64;
                                    let wt = ring.w_at(i - c0);
                                    l += ring.read(0, mp, wt) * w * g.gain * g.gl * level;
                                    r += ring.read(1, mp, wt) * w * g.gain * g.gr * level;
                                    g.k += 1;
                                    continue;
                                }
                                if let Some(sd) = &gs.sample {
                                    let mp = g.sp0 + g.sinc * g.k as f64;
                                    let vl = read_sample(&sd.ch[0], mp) * w * g.gain;
                                    let vr = if sd.ch.len() > 1 { read_sample(&sd.ch[1], mp) * w * g.gain } else { vl };
                                    l += vl * g.gl * level;
                                    r += vr * g.gr * level;
                                    g.k += 1;
                                    continue;
                                }
                                // the table, read like tables::lookup with the grain's frames precomputed; the phase runs
                                // by addition (Python multiplies; same to ~1e-12)
                                const TL: usize = tables::TABLE_LEN;
                                let x = g.ph * TL as f64;
                                let i0 = (x as usize) & (TL - 1);
                                let fr = (x - x.floor()) as f32;
                                let i1 = (i0 + 1) & (TL - 1);
                                let d = &t[g.tk].data[g.fo..g.fo + 2 * TL];
                                let va = d[i0] * (1.0 - fr) + d[i1] * fr;
                                let vb = d[TL + i0] * (1.0 - fr) + d[TL + i1] * fr;
                                let s = (va * (1.0 - g.ff) + vb * g.ff) as f64 * w * g.gain;
                                g.ph += g.inc;
                                if g.ph >= 1.0 {
                                    g.ph -= 1.0;
                                }
                                l += s * level * g.gl;
                                r += s * level * g.gr;
                                g.k += 1;
                            }
                        }
                        OscKind::Phys(ps) => {
                            let base = osc.fixed_midi.unwrap_or(pitch) + osc.offset;
                            let key = base + tg[T_PITCH] + bend + tg[to + O_PITCH];
                            let f0 = if key == v.f0_cache[oi].0 {
                                v.f0_cache[oi].1
                            } else {
                                let f = midi_to_hz(key);
                                v.f0_cache[oi] = (key, f);
                                f
                            };
                            let br = (ps.brightness + tg[to + O_BRIGHT]).clamp(0.0, 1.0);
                            let dm = 2f64.powf(tg[to + O_DECAY].clamp(-8.0, 8.0));
                            let pos = (ps.position + tg[to + O_POS]).clamp(0.0, 1.0);
                            let hd = (ps.hardness + tg[to + O_HARD]).clamp(0.0, 1.0);
                            let st = &mut v.phys[oi];
                            if v.t == v.seg_on {
                                // stiffness is read at key-down (Python: physical_wave seg_st)
                                let sf = (ps.stiffness + tg[to + O_STIFF]).clamp(0.0, 1.0);
                                if sf != st.stf {
                                    st.stf = sf;
                                    st.key[0] = f64::NAN; // re-solve at the next grid point
                                }
                                // so is the strings' detune (Python: physical_wave seg_det)
                                let dc = (ps.det_c + tg[to + O_DET]).clamp(0.0, DETUNE_MAX);
                                if dc != st.det {
                                    st.det = dc;
                                    let s = ps.strings;
                                    st.ratios = std::array::from_fn(|j| {
                                        let d = if s == 1 || j >= s { 0.0 } else { dc * (2.0 * j as f64 / (s - 1) as f64 - 1.0) / 2.0 };
                                        2f64.powf(d / 1200.0)
                                    });
                                    st.key[0] = f64::NAN;
                                }
                            }
                            let friction = ps.exciter == Exciter::Friction;
                            let hammer = ps.exciter == Exciter::Hammer;
                            let blown = matches!(ps.exciter, Exciter::Reed | Exciter::Jet | Exciter::Lips);
                            // excitation: a burst at each key-down; a bow lasts until key-up or the next key-down
                            if v.t == v.seg_on && !friction && !blown && !hammer {
                                for b in st.bursts.iter_mut().filter(|b| b.bow) {
                                    b.on = false;
                                }
                                let slot = if !st.bursts[0].on { 0 } else if !st.bursts[1].on { 1 } else if st.bursts[0].k >= st.bursts[1].k { 0 } else { 1 };
                                st.bursts[slot] = Burst::new(ps, f0, pos, hd, v.ord, sr);
                            }
                            if v.off.is_some_and(|o| v.t >= o) {
                                for b in st.bursts.iter_mut().filter(|b| b.bow) {
                                    b.on = false;
                                }
                            }
                            let mut exc = 0.0;
                            for b in st.bursts.iter_mut().filter(|b| b.on) {
                                exc += b.next(seed, TAG_PHYS + oi as u64);
                            }
                            let mut s;
                            if blown {
                                // a blown tube (Python: tube_wave); the jet's delay is the upper half of the line
                                const HALF: u64 = PHYS_BUF as u64 / 2;
                                const MASK: u64 = PHYS_BUF as u64 - 1;
                                let buf = &mut strings[oi * OSC_BUF..oi * OSC_BUF + PHYS_BUF];
                                if v.t == 0 {
                                    buf.fill(0.0);
                                }
                                let tb = &mut st.tb;
                                let ex = ps.exciter;
                                let h = hd;
                                let dcr = (-TAU * TUBE_DC_HZ / sr).exp();
                                let i = v.t;
                                if i % PHYS_GRID == 0 && st.key != [f0, br, 0.0, pos] {
                                    st.key = [f0, br, 0.0, pos];
                                    let f = f0;
                                    let w = TAU * f / sr;
                                    tb.a = match ex {
                                        Exciter::Reed => (-TAU * 1200.0 * 2f64.powf(2.5 * br) / sr).exp(),
                                        Exciter::Jet => (-TAU * 470.0 * 2f64.powf(3.32 * br) / sr).exp(),
                                        _ => (-TAU * 4000.0 / sr).exp(),
                                    };
                                    let (pull, k0, k1) = if ex == Exciter::Jet {
                                        (0.0 + JET_PULL[0] * 1.0 + JET_PULL[1] * pos + JET_PULL[2] * (pos * pos), JET_OFFSET.0, JET_OFFSET.1)
                                    } else {
                                        (0.0, 0.0, 0.0)
                                    };
                                    let bore = match ex {
                                        Exciter::Reed => sr / (2.0 * f),
                                        Exciter::Jet => 1.5 * sr / f,
                                        _ => (LIPS_BORE.0 + LIPS_BORE.1 * (f / 261.63).log2()) * sr / f,
                                    } * 2f64.powf(pull / 1200.0);
                                    let pd = phase_delay_onepole(tb.a, w) + k0 * sr / 48000.0 + k1 * bore;
                                    match ex {
                                        Exciter::Reed => {
                                            (tb.n, tb.c) = frac_delay((bore - pd).min(PHYS_BUF as f64 - 4.0));
                                            tb.slope = -0.5 + 0.24 * pos;
                                        }
                                        Exciter::Jet => {
                                            tb.jl = ((((0.25 + 0.15 * pos) * 1.5 * sr / f) + 0.5).floor().max(2.0) as u64).min(2047);
                                            (tb.n, tb.c) = frac_delay((bore - pd - phase_delay_dcblock(dcr, w)).min(HALF as f64 - 4.0));
                                        }
                                        _ => {
                                            (tb.n, tb.c) = frac_delay((bore - pd - phase_delay_dcblock(dcr, w)).min(PHYS_BUF as f64 - 4.0));
                                            let lr = (-PI * LIP_BW / sr).exp();
                                            (tb.la1, tb.la2) = (-2.0 * lr * w.cos(), lr * lr);
                                            tb.lk = LIP_K * (0.75 + 1.25 * pos);
                                            tb.lb0 = 0.5 - 0.5 * tb.la2;
                                            tb.kt = 1.0 - (-TAU * 700.0 * 2f64.powf(4.0 * br) / sr).exp();
                                        }
                                    }
                                }
                                // breath: pressure slews to the target while the key is held, with lowpassed air noise
                                let held = v.off.is_none_or(|o| i < o);
                                let (target, noise) = match ex {
                                    Exciter::Reed => (0.5 + 0.36 * pos + 0.2 * (h - 0.5), ps.breath_noise * 0.2),
                                    Exciter::Jet => (0.9 + 0.4 * h, ps.breath_noise * 0.15),
                                    _ => (0.6 + 0.8 * h, ps.breath_noise * 0.1),
                                };
                                if i == v.seg_on {
                                    tb.breath = tb.breath.max(ps.tongue * target);
                                }
                                tb.breath += (if held { target } else { 0.0 } - tb.breath) * (1.0 - (-1.0 / (TUBE_T * sr)).exp());
                                let ka = 1.0 - (-TAU * TUBE_AIR_HZ / sr).exp();
                                tb.air1 += (hash_uniform(seed, TAG_PHYS + oi as u64, v.ord, i as i64) - tb.air1) * ka;
                                tb.air2 += (tb.air1 - tb.air2) * ka;
                                let p = tb.breath * (1.0 + noise * 2.0 * tb.air2);
                                let bmask = if ex == Exciter::Jet { HALF - 1 } else { MASK };
                                let n = tb.n;
                                let x0 = if i >= n { buf[((i - n) & bmask) as usize] } else { 0.0 };
                                let x1 = if i > n { buf[((i - n - 1) & bmask) as usize] } else { 0.0 };
                                tb.ap = tb.c * x0 + x1 - tb.c * tb.ap;
                                tb.lp = (1.0 - tb.a) * tb.ap + tb.a * tb.lp;
                                let new;
                                match ex {
                                    Exciter::Reed => {
                                        let diff = -0.95 * tb.lp - p;
                                        new = p + diff * (0.7 + tb.slope * diff).max(-1.0).min(1.0);
                                        let q = new + REED_EVEN * new * new;
                                        tb.oy = q - tb.ox + dcr * tb.oy; // the square term's DC goes
                                        tb.ox = q;
                                        s = tb.oy;
                                    }
                                    Exciter::Jet => {
                                        let t = -tb.lp;
                                        tb.dc_y = t - tb.dc_x + dcr * tb.dc_y;
                                        tb.dc_x = t;
                                        let jet = &mut buf[HALF as usize..];
                                        jet[(i & 2047) as usize] = p - 0.5 * tb.dc_y;
                                        let jl = tb.jl;
                                        let jx = if i >= jl { jet[((i - jl) & 2047) as usize] } else { 0.0 };
                                        new = (jx * (jx * jx - 1.0)).max(-1.0).min(1.0) + 0.5 * tb.dc_y;
                                        s = 0.3 * new;
                                    }
                                    _ => {
                                        let mouth = 0.3 * p;
                                        let bore_p = 0.85 * tb.lp;
                                        let d = mouth - bore_p;
                                        let y = tb.lb0 * (d - tb.x2) - tb.la1 * tb.l1 - tb.la2 * tb.l2;
                                        (tb.x2, tb.x1) = (tb.x1, d);
                                        (tb.l2, tb.l1) = (tb.l1, y);
                                        let g = (LIP_REST + tb.lk * y).max(0.0).min(1.0);
                                        let g = g * g;
                                        let vv = g * mouth + (1.0 - g) * bore_p;
                                        tb.dc_y = vv - tb.dc_x + dcr * tb.dc_y;
                                        tb.dc_x = vv;
                                        new = tb.dc_y;
                                        let kb = 1.0 / (1.0 + TAU * BELL_HZ / sr);
                                        tb.oy = kb * (tb.oy + new - tb.ox); // the bell: a one-pole highpass
                                        tb.ox = new;
                                        tb.tone += (LIPS_GAIN * (tb.oy + BELL_DRY * new) - tb.tone) * tb.kt;
                                        tb.tone2 += (tb.tone - tb.tone2) * tb.kt;
                                        s = tb.tone2;
                                    }
                                }
                                buf[(i & bmask) as usize] = new;
                                if let Some(te) = &ps.texc {
                                    let mem = &mut strings[oi * OSC_BUF + PHYS_BUF..(oi + 1) * OSC_BUF];
                                    s = te.run(s, mem, &mut st.ew, &mut st.eq, &mut st.evel, &mut st.ej, (i, v.seg_on), f0, v.vel, sr);
                                }
                            } else if hammer {
                                // hammered strings, each split at the hammer (Python: hammer_string)
                                const HALF: u64 = PHYS_BUF as u64 / 2;
                                const HMASK: u64 = HALF - 1;
                                let ns = ps.strings;
                                let bufs = &mut strings[oi * OSC_BUF..(oi + 1) * OSC_BUF];
                                if v.t == 0 {
                                    bufs.fill(0.0);
                                }
                                let i = v.t;
                                if i % PHYS_GRID == 0 && st.key != [f0, br, dm, pos] {
                                    st.key = [f0, br, dm, pos];
                                    let q = (192.0 * (f0 / 440.0).log2() + 0.5).floor() as i64;
                                    if q != st.sq || st.stf != st.sstf {
                                        st.sq = q;
                                        st.sstf = st.stf;
                                        (st.sa, st.sm) = stiff_coeff(440.0 * 2f64.powf(q as f64 / 192.0), st.stf, sr, ps.hk.stiff);
                                    }
                                    let beta = pos.clamp(0.02, 0.5);
                                    for j in 0..ns {
                                        let f = f0 * st.ratios[j];
                                        let extra = if st.sa != 0.0 { st.sm as f64 * ap1_delay(st.sa, TAU * f / sr) } else { 0.0 };
                                        let (n, c, b, p) = string_coeffs(f, ps.decay_s * dm, br, extra, sr);
                                        let h = &mut st.hs[j];
                                        (h.c, h.b, h.p) = (c, b, p);
                                        // the stiffness stages are spread along the string: the hammer-to-bridge part
                                        // holds its share of them, so the strike position counts their delay
                                        let nbf = if st.sa != 0.0 {
                                            h.mb = (beta * st.sm as f64 + 0.5).floor() as usize;
                                            beta * (n as f64 + extra) - h.mb as f64 * ap1_delay(st.sa, TAU * f / sr)
                                        } else {
                                            h.mb = st.sm;
                                            n as f64 * beta
                                        };
                                        h.nb = ((nbf + 0.5).floor().max(1.0) as u64).min(HMASK);
                                        h.nn = (n as u64).saturating_sub(h.nb).max(1).min(HMASK);
                                    }
                                }
                                if v.t == v.seg_on {
                                    let rel = f0 / 261.63;
                                    let hk = &ps.hk;
                                    let m = hk.mass * rel.sqrt() * sr / f0;
                                    let t = hk.t * rel.powf(-0.4);
                                    let v0 = hk.v.0 * (hk.v.1 / hk.v.0).powf(hd);
                                    let k_lin = m * (PI / (t * sr)).powi(2);
                                    let kk = k_lin * (m / k_lin).sqrt().powf(1.0 - hk.p) / ns as f64;
                                    let ys: f64 = st.hs[..ns].iter().map(|h| h.ys).sum();
                                    st.hm = HammerState { xh: ys / ns as f64, vh: v0, m, kk, gain: ps.gain / v0, active: true };
                                    if !ps.exc.is_empty() {
                                        st.eq = (69.0 + 12.0 * (f0 / 440.0).log2() + 0.5).floor().clamp(0.0, 127.0) as usize;
                                    }
                                }
                                // each string's wave at the bridge end (stiffness in that path)
                                let mut ybr = [0.0; 3];
                                for j in 0..ns {
                                    let h = &mut st.hs[j];
                                    let bb = &bufs[j * PHYS_BUF + HALF as usize..(j + 1) * PHYS_BUF];
                                    let x0 = if i >= h.nb { bb[((i - h.nb) & HMASK) as usize] } else { 0.0 };
                                    let x1 = if i > h.nb { bb[((i - h.nb - 1) & HMASK) as usize] } else { 0.0 };
                                    h.ap = h.c * x0 + x1 - h.c * h.ap;
                                    h.lp = h.b * h.ap + h.p * h.lp;
                                    let mut y = h.lp;
                                    if st.sa != 0.0 {
                                        for mm in 0..h.mb {
                                            let o = st.sa * y + h.sx[mm] - st.sa * h.sy[mm];
                                            h.sx[mm] = y;
                                            h.sy[mm] = o;
                                            y = o;
                                        }
                                    }
                                    ybr[j] = y;
                                }
                                let mean = ybr[..ns].iter().sum::<f64>() / ns as f64;
                                let cpl = if ns > 1 { ps.hk.coupling } else { 0.0 };
                                let hp = ps.hk.p;
                                let mut ftot = 0.0;
                                let hm = st.hm;
                                let mut fj = [0.0; 3];
                                if hm.active {
                                    for j in 0..ns {
                                        let comp = hm.xh - st.hs[j].ys;
                                        if comp > 0.0 {
                                            fj[j] = hm.kk * comp.powf(hp);
                                            ftot += fj[j];
                                        }
                                    }
                                }
                                let mut fin = fj; // into the strings' waves (the contact feels its own blow, fj)
                                if !ps.exc.is_empty() {
                                    if ftot > 0.0 {
                                        st.eleft = ps.exc[st.eq].len();
                                    }
                                    if st.eleft > 0 {
                                        let eh = &ps.exc[st.eq];
                                        let et = eh.len();
                                        let ring = &mut bufs[3 * PHYS_BUF..3 * PHYS_BUF + 2 * et];
                                        ring[st.ew] = ftot;
                                        ring[st.ew + et] = ftot;
                                        let win = &ring[st.ew + 1..st.ew + et + 1];
                                        let fe = eh.iter().zip(win).map(|(a, b)| a * b).sum::<f64>() / ns as f64;
                                        st.ew = (st.ew + 1) % et;
                                        st.eleft -= 1;
                                        fin = [fe; 3];
                                    }
                                }
                                for j in 0..ns {
                                    let h = &mut st.hs[j];
                                    let (neck, bridge_buf) = bufs[j * PHYS_BUF..(j + 1) * PHYS_BUF].split_at_mut(HALF as usize);
                                    let bridge = -(ybr[j] - cpl * mean);
                                    let mut nut = if i >= h.nn { -neck[((i - h.nn) & HMASK) as usize] } else { 0.0 };
                                    if st.sa != 0.0 {
                                        for mm in 0..st.sm - h.mb {
                                            let o = st.sa * nut + h.nx[mm] - st.sa * h.ny[mm];
                                            h.nx[mm] = nut;
                                            h.ny[mm] = o;
                                            nut = o;
                                        }
                                    }
                                    let f = fin[j] / 2.0;
                                    h.ys += bridge + nut + fj[j];
                                    neck[(i & HMASK) as usize] = bridge + f;
                                    bridge_buf[(i & HMASK) as usize] = nut + f;
                                }
                                if st.hm.active {
                                    st.hm.vh -= ftot / st.hm.m;
                                    st.hm.xh += st.hm.vh;
                                }
                                let w = ps.hk.w;
                                let wn = 1.0 / w[..ns].iter().map(|w| w * w).sum::<f64>().sqrt();
                                let sum: f64 = (0..ns).map(|j| w[j] * st.hs[j].lp).sum();
                                let mut board = 0.0;
                                if ps.hk.board != 0.0 {
                                    for (mi, c) in ps.hk.bco.iter().enumerate() {
                                        let yb = c[0] * st.by1[mi] - c[1] * st.by2[mi] + c[2] * ftot;
                                        st.by2[mi] = st.by1[mi];
                                        st.by1[mi] = yb;
                                        board += yb;
                                    }
                                }
                                s = (sum * wn + ps.hk.knock * ftot + ps.hk.board * board) * st.hm.gain;
                            } else if friction {
                                // a bowed string, split at the bow (Python: friction_string)
                                const HALF: u64 = PHYS_BUF as u64 / 2;
                                const HMASK: u64 = HALF - 1;
                                let buf = &mut strings[oi * OSC_BUF..oi * OSC_BUF + PHYS_BUF];
                                if v.t == 0 {
                                    buf.fill(0.0);
                                }
                                if v.t == v.seg_on && !ps.exc.is_empty() {
                                    st.eq = (69.0 + 12.0 * (f0 / 440.0).log2() + 0.5).floor().clamp(0.0, 127.0) as usize;
                                }
                                let held = v.off.is_none_or(|o| v.t < o);
                                let mut added = 0.0;
                                if v.t == v.seg_on && ps.tongue * v.vel * FRICTION_V > st.bow_v {
                                    added = ps.tongue * v.vel * FRICTION_V - st.bow_v;
                                    st.bow_v = ps.tongue * v.vel * FRICTION_V;
                                }
                                st.bow_v += (if held { FRICTION_V } else { 0.0 } - st.bow_v) * (1.0 - (-1.0 / (FRICTION_T * sr)).exp());
                                let speed = if held || st.bow_v > 1e-4 {
                                    if ps.bow_noise > 0.0 {
                                        st.bow_v * (1.0 + ps.bow_noise * hash_uniform(seed, TAG_PHYS + oi as u64, v.ord, v.t as i64))
                                    } else {
                                        st.bow_v
                                    }
                                } else {
                                    -1.0 // the bow is lifted
                                };
                                if v.t % PHYS_GRID == 0 && st.key != [f0, br, dm, pos] {
                                    st.key = [f0, br, dm, pos];
                                    let (n, c, b, p) = string_coeffs(f0, ps.decay_s * dm, br, 0.0, sr);
                                    (st.c, st.b, st.p) = (c, b, p);
                                    let beta = pos.clamp(0.02, 0.5);
                                    st.nb = ((n as f64 * beta + 0.5).floor() as u64).max(1).min(HMASK);
                                    st.nn = (n as u64).saturating_sub(st.nb).max(1).min(HMASK);
                                }
                                let i = v.t;
                                let (nb, nn) = (st.nb, st.nn);
                                let (neck, bridge_buf) = buf.split_at_mut(HALF as usize);
                                if added > 0.0 {
                                    // a share of the steady motion is already on the string: a sawtooth of height speed / 2 beta
                                    let n2 = nb + nn;
                                    let h = added * n2 as f64 / (2 * nb) as f64;
                                    for a in 1..=n2 {
                                        let j = (i.wrapping_sub(a) & HMASK) as usize;
                                        neck[j] += h * (2.0 * (a % n2) as f64 / n2 as f64 - 1.0);
                                        bridge_buf[j] -= h * (2.0 * ((a + n2 - nb) % n2) as f64 / n2 as f64 - 1.0);
                                    }
                                }
                                // (before the first samples arrive the line is empty, or holds that start)
                                let x0 = bridge_buf[(i.wrapping_sub(nb) & HMASK) as usize];
                                let x1 = bridge_buf[(i.wrapping_sub(nb + 1) & HMASK) as usize];
                                st.ap = st.c * x0 + x1 - st.c * st.ap;
                                st.lp = st.b * st.ap + st.p * st.lp;
                                let bridge = -st.lp;
                                let nut = -neck[(i.wrapping_sub(nn) & HMASK) as usize];
                                let new = if speed < 0.0 {
                                    0.0
                                } else {
                                    let slope = 5.0 - 4.0 * hd; // bow pressure
                                    let dv = speed - (bridge + nut);
                                    dv * ((dv * slope).abs() + 0.75).powi(-4).min(1.0)
                                };
                                neck[(i & HMASK) as usize] = bridge + new;
                                bridge_buf[(i & HMASK) as usize] = nut + new;
                                s = st.lp * ps.gain;
                                if let Some(te) = &ps.texc {
                                    let mem = &mut strings[oi * OSC_BUF + PHYS_BUF..(oi + 1) * OSC_BUF];
                                    s = te.run(s, mem, &mut st.ew, &mut st.eq, &mut st.evel, &mut st.ej, (i, v.seg_on), f0, v.vel, sr);
                                } else if !ps.exc.is_empty() {
                                    // the key's excitation filter on the string's sound (Python: friction_excite)
                                    let eh = &ps.exc[st.eq];
                                    let et = eh.len();
                                    let ring = &mut strings[oi * OSC_BUF + 3 * PHYS_BUF..oi * OSC_BUF + 3 * PHYS_BUF + 2 * et];
                                    if v.t == 0 {
                                        ring.fill(0.0);
                                        st.ew = 0;
                                    }
                                    ring[st.ew] = s;
                                    ring[st.ew + et] = s;
                                    s = eh.iter().zip(&ring[st.ew + 1..st.ew + et + 1]).map(|(a, b)| a * b).sum::<f64>();
                                    st.ew = (st.ew + 1) % et;
                                }
                            } else if ps.string {
                                const MASK: u64 = PHYS_BUF as u64 - 1;
                                let buf = &mut strings[oi * OSC_BUF..oi * OSC_BUF + PHYS_BUF];
                                if v.t == 0 {
                                    buf.fill(0.0); // a new voice starts with a still string
                                }
                                if v.t % PHYS_GRID == 0 && (st.key[0] != f0 || st.key[1] != br || st.key[2] != dm) {
                                    st.key = [f0, br, dm, 0.0];
                                    let q = (192.0 * (f0 / 440.0).log2() + 0.5).floor() as i64;
                                    if q != st.sq || st.stf != st.sstf {
                                        // solved on a 1/16-semitone grid: vibrato doesn't re-solve it
                                        st.sq = q;
                                        st.sstf = st.stf;
                                        (st.sa, st.sm) = stiff_coeff(440.0 * 2f64.powf(q as f64 / 192.0), st.stf, sr, STIFF_CURVE);
                                    }
                                    let extra = if st.sa != 0.0 { st.sm as f64 * ap1_delay(st.sa, TAU * f0 / sr) } else { 0.0 };
                                    (st.n, st.c, st.b, st.p) = string_coeffs(f0, ps.decay_s * dm, br, extra, sr);
                                }
                                let i = v.t;
                                let n = st.n as u64;
                                let x0 = if i >= n { buf[((i - n) & MASK) as usize] } else { 0.0 };
                                let x1 = if i > n { buf[((i - n - 1) & MASK) as usize] } else { 0.0 };
                                st.ap = st.c * x0 + x1 - st.c * st.ap;
                                st.lp = st.b * st.ap + st.p * st.lp;
                                let mut y = st.lp;
                                if st.sa != 0.0 {
                                    let sa = st.sa;
                                    for m in 0..st.sm {
                                        let o = sa * y + st.sx[m] - sa * st.sy[m];
                                        (st.sx[m], st.sy[m]) = (y, o);
                                        y = o;
                                    }
                                }
                                s = exc + y;
                                buf[(i & MASK) as usize] = s;
                            } else {
                                if v.t % PHYS_GRID == 0 && st.key != [f0, br, dm, pos] {
                                    st.key = [f0, br, dm, pos];
                                    for (mi, &(ratio, amp, mult)) in ps.modes.iter().enumerate().take(MAX_MODES) {
                                        let f = f0 * ratio;
                                        st.co[mi] = if f >= 0.45 * sr {
                                            [0.0; 3]
                                        } else {
                                            let w = TAU * f / sr;
                                            let ring = ps.decay_s * dm * mult / ratio.powf(2.0 * (1.0 - br));
                                            let rr = 10f64.powf(-3.0 / (ring * sr));
                                            let weight = 0.25 + 0.75 * (PI * (mi + 1) as f64 * pos).sin().abs();
                                            [2.0 * rr * w.cos(), rr * rr, amp * weight * w.sin()]
                                        };
                                    }
                                }
                                s = 0.0;
                                for mi in 0..ps.modes.len().min(MAX_MODES) {
                                    let [c1, c2, gk] = st.co[mi];
                                    let y = c1 * st.y1[mi] - c2 * st.y2[mi] + gk * exc;
                                    st.y2[mi] = st.y1[mi];
                                    st.y1[mi] = y;
                                    s += y;
                                }
                            }
                            if !ps.body.is_empty() {
                                let mut y = 0.0;
                                for (k, &[b0, a1, a2, g]) in ps.body.iter().enumerate().take(MAX_BODY) {
                                    let z = &mut st.bz[k];
                                    let o = b0 * s + z[0];
                                    z[0] = -a1 * o + z[1];
                                    z[1] = -b0 * s - a2 * o;
                                    y += g * o;
                                }
                                s = (1.0 - ps.body_mix) * s + ps.body_mix * BODY_GAIN * y;
                            }
                            if let Some(g) = ring {
                                s *= g;
                            }
                            if osc.is_source {
                                osig[oi] = s * oenv;
                            }
                            if osc.audible {
                                let (gl, gr) = if pan_modded { pan_gains(pan) } else { osc.gains[0] };
                                l += s * level * gl;
                                r += s * level * gr;
                            }
                        }
                        OscKind::Fm { carrier_ratio, mod_ratio, mod_fixed_hz, index, feedback } => {
                            let base = osc.fixed_midi.unwrap_or(pitch) + osc.offset;
                            let pm = tg[T_PITCH] + bend + tg[to + O_PITCH];
                            let idx = (index + tg[to + O_INDEX]).clamp(0.0, 40.0);
                            let key = base + pm;
                            let f0 = if key == v.f0_cache[oi].0 {
                                v.f0_cache[oi].1
                            } else {
                                let f = midi_to_hz(key);
                                v.f0_cache[oi] = (key, f);
                                f
                            };
                            let fbk_k = (feedback + tg[to + O_FB]).clamp(0.0, 1.0) * (FM_FEEDBACK_SCALE * 0.5);
                            for u in 0..osc.unison {
                                let f = if u == 0 && osc.unison == 1 { f0 } else { f0 * ratios[u] };
                                let inc = f * carrier_ratio / sr;
                                let old = v.phase[oi][u];
                                let ph = (old + inc).fract();
                                v.phase[oi][u] = ph;
                                let mp = &mut v.mphase[oi][u];
                                *mp = (*mp + (f * mod_ratio + mod_fixed_hz) / sr).fract();
                                let arg = (TAU * ph) + idx * (TAU * *mp).sin() + xph;
                                let fb = &mut v.fbk[oi][u];
                                let mut s = (arg + fbk_k * (fb[0] + fb[1])).sin();
                                fb[1] = fb[0];
                                fb[0] = s;
                                if let Some(g) = ring {
                                    s *= g;
                                }
                                if u == 0 && osc.is_source {
                                    osig[oi] = s * oenv;
                                    if ph < old {
                                        ocyc[oi] = ph / inc;
                                    }
                                }
                                if !osc.audible {
                                    continue;
                                }
                                let s = s * level;
                                let (gl, gr) = if pan_modded {
                                    let (gl, gr) = pan_gains(pan + osc.spreads[u]);
                                    (gl * osc.ugain, gr * osc.ugain)
                                } else {
                                    osc.gains[u]
                                };
                                l += s * gl;
                                r += s * gr;
                            }
                        }
                    }
                }

                // filters (in series, or in parallel blended by filter_mix). Biquad coefficients follow modulation
                // at the voice start and every 64 absolute samples; ladder and comb filters every sample.
                let update = v.t == 0 || abs % FILTER_BLOCK == 0;
                let dry = [l, r];
                let mut outs = [[0.0f64; 2]; MAX_FILTERS];
                for (fi, f) in p.filters.iter().enumerate() {
                    let st = &mut v.filters[fi];
                    let tf = T_FILTER + fi * FILT_T;
                    let res = (f.resonance + tg[tf + 1]).clamp(0.0, 1.0);
                    let per_sample = matches!(f.mode, FilterMode::Ladder | FilterMode::Comb);
                    let mut cutoff = 0.0;
                    if update || per_sample {
                        cutoff = f.cutoff_hz * 2f64.powf(f.key_track * src[S_KEY] + tg[tf]);
                        if let Some(k) = f.fm_from {
                            cutoff *= 2f64.powf((f.fm_amount + tg[tf + 4]).clamp(0.0, 16.0) * osig[k]);
                        }
                        let lo = if f.mode == FilterMode::Comb { COMB_MIN_HZ } else { 20.0 };
                        cutoff = cutoff.clamp(lo, 20000.0);
                    }
                    if update {
                        match f.mode {
                            FilterMode::Biquad => {
                                if f.slope24 {
                                    st.coeffs[0] = biquad(f.kind, cutoff, 0.541, sr);
                                    st.coeffs[1] = biquad(f.kind, cutoff, 1.307 + res * res * 22.0, sr);
                                } else {
                                    st.coeffs[0] = biquad(f.kind, cutoff, 0.707 + res * res * 24.0, sr);
                                }
                            }
                            FilterMode::Formant => {
                                let vw = (f.vowel + tg[tf + 3]).clamp(0.0, 1.0) * 4.0;
                                let vi = (vw.floor() as usize).min(3);
                                let fr = vw - vi as f64;
                                let shift = cutoff / FORMANT_REF_HZ;
                                let q = 4.0 + 16.0 * res;
                                for k in 0..3 {
                                    let fk = VOWELS[vi][k] * (1.0 - fr) + VOWELS[vi + 1][k] * fr;
                                    st.coeffs[k] = biquad(FilterKind::Bandpass, fk * shift, q, sr);
                                }
                            }
                            _ => {}
                        }
                    }
                    let mut x = if p.parallel { dry } else { [l, r] };
                    let drive = if p.modded[tf + 2] {
                        let d = (f.drive_db + tg[tf + 2]).clamp(0.0, 48.0);
                        (d > 0.0).then(|| db(d))
                    } else {
                        f.drive
                    };
                    if let Some(g) = drive {
                        let norm = g.tanh();
                        x = [(g * x[0]).tanh() / norm, (g * x[1]).tanh() / norm];
                    }
                    let biq = |c: [f64; 5], z: &mut [f64; 2], xc: f64| {
                        let y = c[0] * xc + z[0];
                        z[0] = c[1] * xc - c[3] * y + z[1];
                        z[1] = c[2] * xc - c[4] * y;
                        y
                    };
                    match f.mode {
                        FilterMode::Biquad => {
                            for stage in 0..(if f.slope24 { 2 } else { 1 }) {
                                let c = st.coeffs[stage];
                                for (ch, xc) in x.iter_mut().enumerate() {
                                    *xc = biq(c, &mut st.z[stage][ch], *xc);
                                }
                            }
                        }
                        FilterMode::Formant => {
                            for (ch, xc) in x.iter_mut().enumerate() {
                                let mut y = 0.0;
                                for k in 0..3 {
                                    y += FORMANT_GAINS[k] * biq(st.coeffs[k], &mut st.z[k][ch], *xc);
                                }
                                *xc = y;
                            }
                        }
                        FilterMode::Ladder => {
                            let g = (std::f64::consts::PI * cutoff.min(0.45 * sr) / sr).tan();
                            let gg = g / (1.0 + g);
                            let k = LADDER_MAX_K * res;
                            let b = 1.0 - gg;
                            for (ch, xc) in x.iter_mut().enumerate() {
                                let s4 = &mut st.ladder[ch];
                                let sum = gg * gg * gg * b * s4[0] + gg * gg * b * s4[1] + gg * b * s4[2] + b * s4[3];
                                let mut y = ((*xc * (1.0 + LADDER_COMP * k) - k * sum) / (1.0 + k * gg * gg * gg * gg)).tanh();
                                for s in s4.iter_mut() {
                                    let vv = (y - *s) * gg;
                                    y = vv + *s;
                                    *s = y + vv;
                                }
                                *xc = y;
                            }
                        }
                        FilterMode::Comb => {
                            let dl = (sr / cutoff).min(COMB_MAX_DELAY);
                            let fb = 0.95 * res;
                            let pos = v.t as f64 - dl;
                            let j = pos.floor();
                            let fr = pos - j;
                            let w = (v.t % COMB_BUF as u64) as usize;
                            if v.t == 0 {
                                combs[fi] = [[0.0; COMB_BUF]; 2]; // a new voice starts with silence
                            }
                            for (ch, xc) in x.iter_mut().enumerate() {
                                let buf = &mut combs[fi][ch];
                                let read = |jj: f64| if jj >= 0.0 { buf[(jj as u64 % COMB_BUF as u64) as usize] as f64 } else { 0.0 };
                                let y = *xc + fb * (read(j) * (1.0 - fr) + read(j + 1.0) * fr);
                                buf[w] = y as f32;
                                *xc = y * (1.0 - fb * fb).sqrt();
                            }
                        }
                    }
                    outs[fi] = x;
                    l = x[0];
                    r = x[1];
                }
                if p.parallel && p.filters.len() == 2 {
                    let m = (p.filter_mix + tg[T_FILTER_MIX]).clamp(0.0, 1.0);
                    l = outs[0][0] * (1.0 - m) + outs[1][0] * m;
                    r = outs[0][1] * (1.0 - m) + outs[1][1] * m;
                }

                // amp: envelope, velocity, amp mods
                let mut amp = a * vel_gain * v.nexpr[X_VOL].at(abs);
                if p.modded[T_AMP_LEVEL] {
                    amp *= db(tg[T_AMP_LEVEL]);
                }
                let xpan = v.nexpr[X_PAN].at(abs);
                let (gl, gr) = if p.modded[T_AMP_PAN] || xpan != 0.0 { pan_gains(tg[T_AMP_PAN] + xpan) } else { (1.0, 1.0) };
                out_l[i] += (l * amp * gl + post_l) as f32;
                out_r[i] += (r * amp * gr + post_r) as f32;
                v.t += 1;
            }
        }
        self.ended = ended;
        self.n_ended = n_ended;
        // effects in list order, on the sum of all voices
        if !fx.is_empty() {
            for i in c0..c1 {
                if p.fx_lfo && (clock + i as u64) % FX_GRID == 0 {
                    let lv: [f64; MAX_LFOS] = std::array::from_fn(|li| glfo[li][i - c0]);
                    modulate_fx(&mut fx, &p.fx_routes, &mcur, &lv, sr);
                }
                let mut x = [out_l[i] as f64, out_r[i] as f64];
                let k = key.get(i).map_or(0.0, |v| *v as f64);
                for f in fx.iter_mut() {
                    x = f.process(x, clock + i as u64, sr, bpm, k);
                }
                out_l[i] = x[0] as f32;
                out_r[i] = x[1] as f32;
            }
        }
        }
        self.rng = rng;
        self.glfo_ph = gph;
        self.macro_cur = mcur;
        self.ctl_cur = ccur;
        if let Some(p) = self.patch.as_deref_mut() {
            p.fx = fx;
            p.live = live;
        }

        self.clock += n as u64;

        // preset switch in progress: fade the old patch out here, before the DC blocker (fading after it would
        // leave the blocker's slow 5 Hz settling as a thump)
        if self.pending.is_some() {
            for i in 0..n {
                let g = self.fade_left.saturating_sub(i) as f32 / self.fade_len as f32;
                out_l[i] *= g;
                out_r[i] *= g;
            }
        }

        // master: DC blocker, width, level
        let p = self.patch.as_deref().unwrap();
        let m = &p.patch.master;
        let gain = db(m.level_db as f64) as f32;
        let w = m.width;
        for i in 0..n {
            let mut s = [out_l[i], out_r[i]];
            for ch in 0..2 {
                let y = self.dc_b0 * (s[ch] - self.dc_x[ch]) - self.dc_a1 * self.dc_y[ch];
                self.dc_x[ch] = s[ch];
                self.dc_y[ch] = y;
                s[ch] = y;
            }
            if w != 1.0 {
                let mid = (s[0] + s[1]) * 0.5;
                let side = (s[0] - s[1]) * 0.5 * w as f32;
                s = [mid + side, mid - side];
            }
            out_l[i] = s[0] * gain;
            out_r[i] = s[1] * gain;
        }
    }
}

// ------------------------------------------------------------------ offline render

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Note {
    pub note: serde_json::Value,
    #[serde(default)]
    pub start: f64,
    #[serde(default = "one")]
    pub dur: f64,
    #[serde(default = "vel")]
    pub vel: f32,
    /// key-up velocity (0.5 = normal)
    #[serde(default = "half")]
    pub release_vel: f32,
    /// MPE curves: [[seconds from the note's start, value], ...] (pressure 0..1, slide 0..1, bend semitones)
    #[serde(default)]
    pub pressure: Option<Vec<(f64, f64)>>,
    #[serde(default)]
    pub slide: Option<Vec<(f64, f64)>>,
    #[serde(default)]
    pub bend: Option<Vec<(f64, f64)>>,
}
fn one() -> f64 {
    1.0
}
fn half() -> f32 {
    0.5
}
fn vel() -> f32 {
    0.8
}

pub fn note_number(v: &serde_json::Value) -> Option<u8> {
    match v {
        serde_json::Value::Number(n) => n.as_u64().filter(|&x| x < 128).map(|x| x as u8),
        serde_json::Value::String(s) => {
            let s = s.trim();
            let mut chars = s.chars();
            let letter = chars.next()?.to_ascii_uppercase();
            let base = match letter {
                'C' => 0,
                'D' => 2,
                'E' => 4,
                'F' => 5,
                'G' => 7,
                'A' => 9,
                'B' => 11,
                _ => return None,
            };
            let rest: String = chars.collect();
            let (acc, oct) = if let Some(r) = rest.strip_prefix('#') {
                (1, r)
            } else if let Some(r) = rest.strip_prefix('b') {
                (-1, r)
            } else {
                (0, rest.as_str())
            };
            let o: i32 = oct.parse().ok()?;
            let m = 12 * (o + 1) + base + acc;
            (0..128).contains(&m).then_some(m as u8)
        }
        _ => None,
    }
}

/// Offline render with the real-time engine (for golden tests against the Python reference).
/// Events are fed exactly like Python's `note_events`: notes in start order, note-offs first at equal samples.
/// Offline stand-in for the Sidechain input (Python: live_input): the first live granular oscillator's
/// input_preview, played from the first note's start; empty without one.
/// A granular source patch played once (note for hold_s, recorded for seconds) and scaled to peak 1, as a sample
/// at the engine rate (Python: engine.source_recording). Runs inside compile(), off the audio thread.
fn source_recording(src: &crate::patch::GrainSource, sr: f32) -> SampleData {
    let note = Note {
        note: serde_json::Value::from(src.note),
        start: 0.0,
        dur: src.hold_s,
        vel: src.vel,
        release_vel: 0.5,
        pressure: None,
        slide: None,
        bend: None,
    };
    let (mut l, mut r) = render(src.patch.clone(), &[note], sr, src.seconds, Controllers::default(), 120.0);
    let pk = l.iter().chain(r.iter()).fold(0.0f32, |m, v| m.max(v.abs()));
    if pk > 0.0 {
        let g = (1.0 / pk as f64) as f32;
        l.iter_mut().chain(r.iter_mut()).for_each(|v| *v *= g);
    }
    let frames = l.len();
    SampleData { ch: vec![l, r], frames, sr: sr as f64, stream: None }
}

fn preview_input(patch: &Patch, notes: &[Note], total: usize, sr: f64) -> [Vec<f32>; 2] {
    let prev = patch.oscillators.iter().find_map(|o| match o {
        Oscillator::Granular { live_input: true, input_preview: Some(id), .. } => Some(id.clone()),
        _ => None,
    });
    let Some(Ok(sd)) = prev.map(|id| samples::load(&id)) else { return [Vec::new(), Vec::new()] };
    let n0 = notes.iter().map(|n| (n.start * sr) as usize).min().unwrap_or(0);
    let mut out = [vec![0.0f32; total], vec![0.0f32; total]];
    let rate = sd.sr / sr;
    for (c, o) in out.iter_mut().enumerate() {
        let ch = &sd.ch[c.min(sd.ch.len() - 1)];
        for j in 0..total.saturating_sub(n0) {
            let m = j as f64 * rate;
            if m >= sd.frames as f64 {
                break;
            }
            o[n0 + j] = read_sample(ch, m) as f32;
        }
    }
    out
}

pub fn render(patch: Patch, notes: &[Note], sr: f32, seconds: f64, controllers: Controllers, tempo_bpm: f64) -> (Vec<f32>, Vec<f32>) {
    let total = (seconds * sr as f64) as usize;
    let mut sorted: Vec<&Note> = notes.iter().collect();
    sorted.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal));
    // (sample, order: 0 off / 1 expression / 2 on, event)
    enum Ev {
        On(u8, f32, u8),
        Off(u8, f32),
        Ramp(u8, usize, f64, f64, u64),
    }
    let mut events: Vec<(usize, u8, Ev)> = Vec::new();
    // notes with MPE curves get their own channel (1-15 in turn), like an MPE controller's notes
    let mut next_ch = 0u8;
    for n in sorted {
        let Some(k) = note_number(&n.note) else { continue };
        let s = (n.start * sr as f64) as usize;
        let gate = ((n.dur * sr as f64) as usize).max(1);
        let curves = [&n.pressure, &n.slide, &n.bend];
        let ch = if curves.iter().any(|c| c.as_ref().is_some_and(|c| !c.is_empty())) {
            next_ch = next_ch % 15 + 1;
            next_ch
        } else {
            0
        };
        if ch > 0 {
            for (kind, c) in curves.iter().enumerate() {
                let pts: Vec<(usize, f64)> = c
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|&(t, v)| (s + (t * sr as f64 + 0.5).floor() as usize, v))
                    .collect();
                // held at the first value until its time, straight lines between points, held after the last
                let v0 = pts.first().map_or(0.0, |p| p.1);
                events.push((s, 1, Ev::Ramp(ch, kind, v0, v0, 0)));
                for w in pts.windows(2) {
                    events.push((w[0].0, 1, Ev::Ramp(ch, kind, w[0].1, w[1].1, (w[1].0 - w[0].0) as u64)));
                }
            }
        }
        events.push((s, 2, Ev::On(k, n.vel, ch)));
        events.push((s + gate, 0, Ev::Off(k, n.release_vel)));
    }
    events.sort_by_key(|e| (e.0, e.1)); // offs, then expression, then ons at the same sample (stable)
    let kick = controllers.sidechain_kick.map(|b| ghost_kick(total, b * 60.0 / tempo_bpm, sr as f64));
    let key: Vec<f32> = kick.as_ref().map_or(Vec::new(), |k| k.iter().map(|v| v.abs()).collect());
    let inp = preview_input(&patch, notes, total, sr as f64);
    let mut synth = Synth::new(sr, 64);
    synth.offline = true;
    synth.set_tempo(tempo_bpm);
    synth.set_patch(Box::new(compile(patch, sr)));
    synth.set_controllers_now(controllers);
    let (mut l, mut r) = (vec![0.0f32; total], vec![0.0f32; total]);
    let mut pos = 0;
    let mut ev = events.into_iter().peekable();
    while pos < total {
        while let Some((s, _, _)) = ev.peek() {
            if *s > pos {
                break;
            }
            match ev.next().unwrap().2 {
                Ev::On(k, v, ch) => synth.note_on_ch(k, v, ch),
                Ev::Off(k, rv) => synth.note_off_vel(k, rv),
                Ev::Ramp(ch, kind, from, to, len) => synth.ramp_channel(ch, kind, from, to, len),
            }
        }
        let next = ev.peek().map(|e| e.0).unwrap_or(total).min(total);
        let end = next.max(pos + 1).min(total);
        let ip = [key_part(&inp[0], pos, end), key_part(&inp[1], pos, end)];
        synth.process_io(&mut l[pos..end], &mut r[pos..end], key_part(&key, pos, end), ip);
        pos = end;
    }
    if let (Some(k), true) = (&kick, controllers.kick_audible) {
        for i in 0..total {
            l[i] = (l[i] as f64 + 0.5 * k[i] as f64) as f32;
            r[i] = (r[i] as f64 + 0.5 * k[i] as f64) as f32;
        }
    }
    (l, r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::Envelope;

    #[test]
    fn hash_matches_python() {
        // values printed by mcpsynth.rand.hash_uniform
        assert_eq!(hash_uniform(0, 1, 0, 0), 0.6386765272029058);
        let g = [0.94382856, 0.96593457, -0.59104478];
        for (b, want) in g.iter().enumerate() {
            assert!((hash_uniform(-5, 17, u64::MAX, b as i64) - want).abs() < 1e-8);
        }
    }

    fn synth_with(json: &str) -> Synth {
        let mut s = Synth::new(48000.0, 8);
        s.set_patch(Box::new(compile(Patch::from_json(json).unwrap(), 48000.0)));
        s
    }

    #[test]
    fn envelope_recurrence_matches_closed_form() {
        let e = Envelope { attack_s: 0.01, decay_s: 0.2, sustain: 0.4, release_s: 0.3, ..Default::default() };
        let sr = 48000.0;
        let (start, off) = (0.25, 9000u64);
        let closed = |t: u64| -> f64 {
            let ads = |t: u64| {
                let ts = t as f64 / sr;
                let ta = e.attack_s as f64 * (1.0 - start);
                let s = e.sustain as f64;
                if ts < ta {
                    start + (1.0 - start) * ts / ta
                } else {
                    s + (1.0 - s) * (-(ts - ta) / (e.decay_s as f64 / 4.6)).exp()
                }
            };
            if t >= off { ads(off - 1) * (-((t - off) as f64 / sr) / (e.release_s as f64 / 4.6)).exp() } else { ads(t) }
        };
        let mut run = EnvRun::default();
        let mut last = start;
        for t in 0..40000u64 {
            let v = env_next(&e, [1.0; 3], &mut run, t, Some(off), start, last, sr);
            assert!((v - closed(t)).abs() < 1e-12, "t={t}: {v} vs {}", closed(t));
            last = v;
        }
    }

    #[test]
    fn live_input_grains_follow_the_input_and_freeze_holds_it() {
        // a 440 Hz sine into the input for 1 s, then silence: unfrozen grains go quiet once the buffer has
        // emptied; with the freeze knob up before the input stops, they keep playing the captured sine
        let patch = r#"{"oscillators": [{"type": "granular", "live_input": true, "input_seconds": 0.5,
                         "position": 0.2, "position_spread": 0, "density_hz": 50, "grain_ms": 40}],
                         "macros": [{"name": "Freeze", "value": 0}],
                         "modulation": [{"source": "macro1", "target": "osc1.freeze", "amount": 1}],
                         "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0}}}"#;
        let run = |freeze_at_ms: Option<usize>| {
            let mut s = synth_with(patch);
            s.note_on(69, 0.8);
            let (mut l, mut r) = (vec![0.0f32; 480], vec![0.0f32; 480]);
            let mut late = 0.0f32;
            for blk in 0..300 {
                // 10 ms blocks: 3 s
                if freeze_at_ms == Some(blk * 10) {
                    s.set_macros([1.0, 0.0, 0.0, 0.0]);
                }
                let inp: Vec<f32> = (0..480)
                    .map(|i| {
                        let t = (blk * 480 + i) as f32 / 48000.0;
                        if t < 1.0 { 0.5 * (TAU as f32 * 440.0 * t).sin() } else { 0.0 }
                    })
                    .collect();
                s.process_io(&mut l, &mut r, &[], [&inp, &inp]);
                if blk >= 250 {
                    late = late.max(l.iter().fold(0.0f32, |m, v| m.max(v.abs())));
                }
            }
            late
        };
        let free = run(None);
        let frozen = run(Some(800));
        assert!(free < 1e-3, "unfrozen grains should fall silent: {free}");
        assert!(frozen > 0.05, "frozen grains should keep sounding: {frozen}");
    }

    #[test]
    fn streamed_sample_plays_in_real_time_like_the_offline_render() {
        // a 3 s sample (streamed past its 0.25 s head) played at host pace matches the offline render, which waits
        // for every page: the disk thread kept up
        let dir = std::env::temp_dir().join(format!("mcpsynth-stream-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let id = "5e1f0000000000000000000000000001";
        let frames = 3 * 44100;
        let mut wav = Vec::new();
        let data_len = (frames * 4) as u32;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        for v in [1u16, 2] {
            wav.extend_from_slice(&v.to_le_bytes());
        }
        wav.extend_from_slice(&44100u32.to_le_bytes());
        wav.extend_from_slice(&(44100u32 * 4).to_le_bytes());
        for v in [4u16, 16] {
            wav.extend_from_slice(&v.to_le_bytes());
        }
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..frames {
            let t = i as f64 / 44100.0;
            let l = (0.4 * (TAU * 220.0 * t).sin() * 32767.0) as i16;
            let r = (0.3 * (TAU * 331.0 * t).sin() * 32767.0) as i16;
            wav.extend_from_slice(&l.to_le_bytes());
            wav.extend_from_slice(&r.to_le_bytes());
        }
        std::fs::write(dir.join(format!("{id}.wav")), &wav).unwrap();
        std::env::set_var("MCPSYNTH_SAMPLE_DIR", &dir);
        let json = format!(
            r#"{{"oscillators": [{{"type": "sampler", "zones": [{{"sample": "{id}", "root": 57}}]}}],
                 "envelopes": {{"amp": {{"attack_s": 0.001, "sustain": 1.0, "release_s": 0.05}}}}}}"#
        );
        let patch = Patch::from_json(&json).unwrap();
        let n = 48000 + 48000 / 2;
        let notes: Vec<Note> = serde_json::from_str(r#"[{"note": 60, "start": 0.0, "dur": 1.4, "vel": 0.8}]"#).unwrap();
        let (want, _) = render(patch.clone(), &notes, 48000.0, n as f64 / 48000.0, Controllers::default(), 120.0);
        let under0 = stream::pool().underruns.load(std::sync::atomic::Ordering::Relaxed);
        let mut s = Synth::new(48000.0, 8);
        s.set_patch(Box::new(compile(patch, 48000.0)));
        s.note_on(60, 0.8);
        let (mut l, mut r) = (vec![0.0f32; n], vec![0.0f32; n]);
        let off = (1.4 * 48000.0) as usize;
        for b in (0..n).step_by(480) {
            let e = (b + 480).min(n);
            if (b..e).contains(&off) {
                s.process(&mut l[b..off], &mut r[b..off]);
                s.note_off(60);
                s.process(&mut l[off..e], &mut r[off..e]);
            } else {
                s.process(&mut l[b..e], &mut r[b..e]);
            }
            std::thread::sleep(std::time::Duration::from_millis(10)); // a host's pace
        }
        let under = stream::pool().underruns.load(std::sync::atomic::Ordering::Relaxed) - under0;
        let diff = want.iter().zip(&l).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert_eq!(under, 0, "pages arrived late");
        assert!(want.iter().fold(0.0f32, |m, v| m.max(v.abs())) > 0.05);
        assert!(diff < 1e-6, "real-time and offline differ by {diff}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preset_switch_fades_instead_of_clicking() {
        let saw = r#"{"oscillators": [{"type": "va", "wave": "saw", "random_phase": false}],
                      "envelopes": {"amp": {"attack_s": 0.0, "sustain": 1.0}}, "master": {"level_db": 0}}"#;
        let mut s = synth_with(saw);
        s.note_on(45, 1.0);
        let (mut l, mut r) = (vec![0.0f32; 4800], vec![0.0f32; 4800]);
        s.process(&mut l, &mut r);
        let loud = l.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(s.set_patch(Box::new(compile(Patch::from_json(saw).unwrap(), 48000.0))).is_none(), "should wait");
        let (mut l2, mut r2) = (vec![0.0f32; 2000], vec![0.0f32; 2000]);
        // split like a host would, across the fade
        s.process(&mut l2[..300], &mut r2[..300]);
        s.process(&mut l2[300..], &mut r2[300..]);
        let fade = s.fade_len;
        // the old sound fades: the last 10% of the fade is far quieter than before; afterwards silence (new patch, no notes)
        let tail = l2[fade * 9 / 10..fade].iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(tail < loud * 0.15, "fade end {tail} vs {loud}");
        // the held key replays on the new patch right after the fade
        let after = l2[fade + 50..].iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(after > 0.5 * loud, "held note should carry over to the new patch: {after} vs {loud}");
        assert!(s.take_retired().is_some(), "old patch handed back for dropping");
        assert!(s.take_retired().is_none());
        // released keys don't: switch again after letting go and the new patch stays silent
        s.note_off(45);
        s.set_patch(Box::new(compile(Patch::from_json(saw).unwrap(), 48000.0)));
        let (mut l3, mut r3) = (vec![0.0f32; 48000], vec![0.0f32; 48000]);
        s.process(&mut l3, &mut r3);
        let rest = l3[40000..].iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(rest < 3e-3 * loud, "released note replayed: {rest} vs {loud}");
    }

    #[test]
    fn synced_lfo_follows_song_position() {
        // square LFO, one cycle per beat, pans hard right for the first half of each beat, then hard left
        let json = r#"{"oscillators": [{"type": "va", "wave": "saw", "random_phase": false}],
                       "envelopes": {"amp": {"attack_s": 0.0, "sustain": 1.0}},
                       "lfos": [{"shape": "square", "sync": "1/4"}],
                       "modulation": [{"source": "lfo1", "target": "amp.pan", "amount": 1}]}"#;
        let side = |beats: f64| -> (f32, f32) {
            let mut s = synth_with(json);
            s.set_tempo(120.0);
            for _ in 0..7 {
                // run the clock so the plugin's own LFO phase is somewhere arbitrary
                let (mut l, mut r) = (vec![0.0f32; 1000], vec![0.0f32; 1000]);
                s.process(&mut l, &mut r);
            }
            s.note_on(57, 1.0);
            s.set_transport(Some(beats));
            let (mut l, mut r) = (vec![0.0f32; 2000], vec![0.0f32; 2000]); // 2000 samples = 0.083 beat
            s.process(&mut l, &mut r);
            let e = |x: &[f32]| x[200..].iter().map(|v| v * v).sum::<f32>();
            (e(&l), e(&r))
        };
        let (l, r) = side(16.0); // start of a beat: right
        assert!(r > 1000.0 * l, "expected right: l={l} r={r}");
        let (l, r) = side(16.5); // middle of a beat: left
        assert!(l > 1000.0 * r, "expected left: l={l} r={r}");
    }

    #[test]
    fn macro_knob_glides() {
        // macro1 turns the level down 24 dB; turning the knob from 0 to 1 must glide (~20 ms), not jump
        let json = r#"{"oscillators": [{"type": "va", "wave": "sine", "random_phase": false}],
                       "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0}},
                       "macros": [{"name": "Down", "value": 0}],
                       "modulation": [{"source": "macro1", "target": "amp.level", "amount": -24}]}"#;
        let mut s = synth_with(json);
        s.note_on(69, 1.0);
        let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        let (mut l, mut r) = (vec![0.0f32; 4800], vec![0.0f32; 4800]);
        s.process(&mut l, &mut r);
        let before = rms(&l[2400..]);
        s.set_macros([1.0, 0.0, 0.0, 0.0]);
        let (mut l, mut r) = (vec![0.0f32; 9600], vec![0.0f32; 9600]);
        s.process(&mut l, &mut r);
        let early = rms(&l[0..240]); // first 5 ms: still mostly loud
        let after = rms(&l[7200..]); // after 150 ms: settled
        assert!(early > before * 0.5, "jumped: {early} vs {before}");
        let db = 20.0 * (after / before).log10();
        assert!((db + 24.0).abs() < 0.2, "settled at {db} dB");
    }

    #[test]
    fn macro_moves_effects() {
        // macro1 opens the reverb mix from 0: with the knob at 0 the tail after note-off is silent, at 1 it rings
        let json = |v: f32| format!(r#"{{"oscillators": [{{"type": "va", "wave": "saw", "random_phase": false}}],
                       "envelopes": {{"amp": {{"attack_s": 0.001, "release_s": 0.01}}}},
                       "macros": [{{"name": "Space", "value": {v}}}],
                       "fx": [{{"type": "reverb", "decay_s": 3, "mix": 0}}],
                       "modulation": [{{"source": "macro1", "target": "fx1.mix", "amount": 0.8}}]}}"#);
        let tail = |v: f32| {
            let mut s = synth_with(&json(v));
            s.note_on(57, 1.0);
            let (mut l, mut r) = (vec![0.0f32; 4800], vec![0.0f32; 4800]);
            s.process(&mut l, &mut r);
            s.note_off(57);
            let (mut l, mut r) = (vec![0.0f32; 24000], vec![0.0f32; 24000]);
            s.process(&mut l, &mut r);
            l[4800..].iter().map(|x| x * x).sum::<f32>()
        };
        assert!(tail(0.0) < 1e-6, "dry patch should have no tail");
        assert!(tail(1.0) > 1.0, "macro should open the reverb");
    }

    #[test]
    fn sustain_pedal_holds_released_keys() {
        let json = r#"{"oscillators": [{"type": "va", "wave": "saw", "random_phase": false}],
                       "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 0.05}}}"#;
        let mut s = synth_with(json);
        let block = |s: &mut Synth| {
            let (mut l, mut r) = (vec![0.0f32; 9600], vec![0.0f32; 9600]);
            s.process(&mut l, &mut r);
            l[4800..].iter().map(|x| x * x).sum::<f32>()
        };
        s.set_sustain(true);
        s.note_on(57, 1.0);
        block(&mut s);
        s.note_off(57);
        assert!(block(&mut s) > 1.0, "pedal down: the released key keeps sounding");
        s.set_sustain(false);
        assert!(block(&mut s) < 1e-6, "pedal up: it releases");
        // re-striking a held key while the pedal is down doesn't stack voices
        s.set_sustain(true);
        s.note_on(57, 1.0);
        s.note_off(57);
        s.note_on(57, 1.0);
        block(&mut s);
        assert_eq!(s.voices.iter().filter(|v| v.active && v.off.is_none()).count(), 1);
    }

    #[test]
    fn arp_follows_pedal_and_preset_switch() {
        let json = r#"{"oscillators": [{"type": "va", "wave": "saw"}],
                       "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 0.01}},
                       "arp": {"mode": "up", "rate": "1/16", "gate": 0.5}}"#;
        let mut s = synth_with(json);
        // 1/16 at 120 bpm = 6000 samples; count the arp notes started in a block
        let block = |s: &mut Synth, n: usize| {
            let before = s.note_counter;
            let (mut l, mut r) = (vec![0.0f32; n], vec![0.0f32; n]);
            s.process(&mut l, &mut r);
            s.note_counter - before
        };
        s.note_on(60, 1.0);
        s.note_on(64, 1.0);
        assert_eq!(block(&mut s, 24000), 4, "4 steps in a beat, from the key-down");
        s.set_sustain(true);
        s.note_off(60);
        s.note_off(64);
        assert_eq!(block(&mut s, 24000), 4, "the pedal keeps the arp running");
        s.set_sustain(false);
        assert_eq!(block(&mut s, 24000), 0, "pedal up: it stops");
        assert!(s.voices.iter().all(|v| !v.active || v.off.is_some()), "and its last note ends");
        // a held key carries over to a new arp preset and restarts the run there
        s.note_on(62, 1.0);
        block(&mut s, 3000);
        s.set_patch(Box::new(compile(Patch::from_json(json).unwrap(), 48000.0)));
        let (mut l, mut r) = (vec![0.0f32; 24000], vec![0.0f32; 24000]);
        s.process(&mut l, &mut r);
        assert_eq!(s.note_counter, 4, "the new preset counts its notes from 0");
    }

    #[test]
    fn host_note_tuning_retunes_one_key() {
        let json = r#"{"oscillators": [{"type": "va", "wave": "sine"}], "envelopes": {"amp": {"sustain": 1.0}}}"#;
        let mut s = synth_with(json);
        s.note_on(69, 1.0);
        s.note_on(72, 1.0);
        s.set_note_tuning(69, -0.5);
        let (mut l, mut r) = (vec![0.0f32; 4800], vec![0.0f32; 4800]);
        s.process(&mut l, &mut r);
        let pitch = |s: &Synth, k: u8| s.voices.iter().find(|v| v.active && v.note == k).map(|v| v.pitch + v.expr_tune);
        assert_eq!(pitch(&s, 69), Some(68.5), "a quarter tone down");
        assert_eq!(pitch(&s, 72), Some(72.0), "the other key untouched");
    }

    #[test]
    fn latency_counts_distortions() {
        let clean = synth_with(r#"{"oscillators": [{"type": "va"}], "fx": [{"type": "reverb"}]}"#);
        assert_eq!(clean.latency_samples(), 0);
        let two = synth_with(r#"{"oscillators": [{"type": "va"}], "fx": [{"type": "distortion"}, {"type": "distortion", "mode": "fold"}]}"#);
        assert_eq!(two.latency_samples(), 64);
    }

    #[test]
    fn tuning_root_takes_note_names() {
        let named = synth_with(r#"{"oscillators": [{"type": "va"}], "tuning": {"edo": 5, "root": "D4"}}"#);
        let numbered = synth_with(r#"{"oscillators": [{"type": "va"}], "tuning": {"edo": 5, "root": 62}}"#);
        let kp = |s: &Synth| s.patch.as_deref().unwrap().key_pitch;
        assert_eq!(kp(&named), kp(&numbered));
        assert_eq!(kp(&named)[63], 64.4);
    }

    #[test]
    fn pitch_bend_bends_by_range() {
        // a sine bent fully up with a 12-semitone range plays an octave higher: twice the zero crossings
        let json = r#"{"oscillators": [{"type": "va", "wave": "sine", "random_phase": false}],
                       "voice": {"bend_range": 12}, "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0}}}"#;
        let crossings = |bend: f32| {
            let mut s = synth_with(json);
            s.set_controllers_now(Controllers { pitch_bend: bend, ..Default::default() });
            s.note_on(57, 1.0);
            let (mut l, mut r) = (vec![0.0f32; 48000], vec![0.0f32; 48000]);
            s.process(&mut l, &mut r);
            l[4800..].windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count() as f64
        };
        let ratio = crossings(1.0) / crossings(0.0);
        assert!((ratio - 2.0).abs() < 0.01, "ratio {ratio}");
        let ratio = crossings(-0.5) / crossings(0.0);
        assert!((ratio - 2f64.powf(-0.5)).abs() < 0.01, "ratio {ratio}");
    }

    #[test]
    fn mpe_channels_scope_expression() {
        // two sines: A3 on channel 0 (the whole keyboard's), E4 on member channel 3. A bend on channel 3 moves only
        // E4, by voice.mpe_bend_range; one on channel 0 (the wheel) moves both.
        let json = r#"{"oscillators": [{"type": "va", "wave": "sine", "random_phase": false}],
                       "voice": {"bend_range": 12, "mpe_bend_range": 24},
                       "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0}}}"#;
        let peak_hz = |x: &[f32], lo: f64, hi: f64| -> f64 {
            // strongest frequency between lo and hi (1 Hz steps, Goertzel-style DFT over 0.5 s)
            let n = x.len();
            let mut best = (0.0, lo);
            let mut f = lo;
            while f <= hi {
                let w = TAU * f / 48000.0;
                let (mut re, mut im) = (0.0, 0.0);
                for (i, v) in x.iter().enumerate() {
                    re += *v as f64 * (w * i as f64).cos();
                    im += *v as f64 * (w * i as f64).sin();
                }
                let m = (re * re + im * im) / (n * n) as f64;
                if m > best.0 {
                    best = (m, f);
                }
                f += 1.0;
            }
            best.1
        };
        let run = |ch3_bend: f32, wheel: f32| {
            let mut s = synth_with(json);
            s.channel_bend(3, ch3_bend); // MPE controllers set a channel's bend before its note
            s.note_on_ch(57, 1.0, 0);
            s.note_on_ch(64, 1.0, 3);
            s.channel_bend(0, wheel);
            let (mut l, mut r) = (vec![0.0f32; 48000], vec![0.0f32; 48000]);
            s.process(&mut l, &mut r);
            let x = &l[24000..];
            (peak_hz(x, 150.0, 260.0), peak_hz(x, 300.0, 700.0))
        };
        let (a, e) = run(0.0, 0.0);
        assert!((a - 220.0).abs() < 2.0 && (e - 329.6).abs() < 2.0, "{a} {e}");
        let (a, e) = run(0.5, 0.0); // channel 3 up 12 of its 24 semitones
        assert!((a - 220.0).abs() < 2.0 && (e - 659.3).abs() < 3.0, "{a} {e}");
        let (a, e) = run(0.0, -1.0 / 12.0); // the wheel down a semitone moves both
        assert!((a - 207.7).abs() < 2.0 && (e - 311.1).abs() < 2.0, "{a} {e}");
    }

    #[test]
    fn mpe_pressure_is_per_note() {
        // pressure on channel 2 swells only the note on channel 2; poly aftertouch only its key
        let json = r#"{"oscillators": [{"type": "va", "wave": "sine", "random_phase": false}],
                       "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0}},
                       "modulation": [{"source": "aftertouch", "target": "amp.level", "amount": -40}]}"#;
        let level = |f: &dyn Fn(&mut Synth)| {
            let mut s = synth_with(json);
            s.note_on_ch(60, 1.0, 2);
            s.note_on_ch(72, 1.0, 5);
            f(&mut s);
            let (mut l, mut r) = (vec![0.0f32; 9600], vec![0.0f32; 9600]);
            s.process(&mut l, &mut r);
            (l[4800..].iter().map(|v| (v * v) as f64).sum::<f64>() / 4800.0).sqrt()
        };
        let both = level(&|_| {});
        let ch2 = level(&|s| s.channel_pressure(2, 1.0));
        let key72 = level(&|s| s.note_pressure(72, 1.0));
        let all = level(&|s| s.channel_pressure(0, 1.0));
        // one of two equal sines at -40 dB leaves about half the RMS (1/sqrt 2)
        assert!((ch2 / both - 0.7071).abs() < 0.02, "{}", ch2 / both);
        assert!((key72 / both - 0.7071).abs() < 0.02, "{}", key72 / both);
        assert!(all / both < 0.02, "{}", all / both);
    }

    #[test]
    fn poly_modulation_moves_one_voice() {
        // macro1 -> amp.level -40 dB; the host turns macro1 up on voice 7 only: that note goes quiet, the other stays
        let json = r#"{"oscillators": [{"type": "va", "wave": "sine", "random_phase": false}],
                       "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 0.01}},
                       "macros": [{"name": "Duck", "value": 0}],
                       "modulation": [{"source": "macro1", "target": "amp.level", "amount": -40}]}"#;
        let rms = |poly: bool| {
            let mut s = synth_with(json);
            s.note_on_vid(60, 1.0, 0, Some(7));
            s.note_on_vid(72, 1.0, 0, Some(8));
            if poly {
                s.poly_modulate(7, 0, 1.0);
            }
            let (mut l, mut r) = (vec![0.0f32; 9600], vec![0.0f32; 9600]);
            s.process(&mut l, &mut r);
            (l[4800..].iter().map(|v| (v * v) as f64).sum::<f64>() / 4800.0).sqrt()
        };
        let ratio = rms(true) / rms(false);
        assert!((ratio - 0.7071).abs() < 0.02, "{ratio}");
    }

    #[test]
    fn ended_voices_are_reported_once() {
        let json = r#"{"oscillators": [{"type": "va", "wave": "sine"}], "voice": {"chord": [0, 7]},
                       "envelopes": {"amp": {"attack_s": 0.001, "release_s": 0.01}}}"#;
        let mut s = synth_with(json);
        s.note_on_vid(60, 1.0, 0, Some(3));
        s.note_on_vid(64, 1.0, 0, None);
        let (mut l, mut r) = (vec![0.0f32; 4800], vec![0.0f32; 4800]);
        s.process(&mut l, &mut r);
        let mut got = Vec::new();
        s.take_ended(|id, _, n, _| got.push((id, n)));
        assert!(got.is_empty());
        s.note_off(60);
        s.note_off(64);
        s.process(&mut l, &mut r);
        s.take_ended(|id, _, n, _| got.push((id, n)));
        // both chord voices of id 3 ended; reported once; the id-less note not at all
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].0, 3);
    }

    #[test]
    fn targets_parse() {
        assert_eq!(parse_target("osc2.position"), Some(T_OSC + OSC_T + O_POS));
        assert_eq!(parse_target("filter2.resonance"), Some(T_FILTER + FILT_T + 1));
        assert_eq!(parse_target("osc5.level"), None);
        assert_eq!(parse_source("lfo4"), Some(3));
        assert_eq!(sync_beats("1/8d"), Some(0.75));
    }
}
