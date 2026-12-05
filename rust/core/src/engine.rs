//! Real-time synth engine, ported from `mcpsynth/engine.py` (the reference; golden tests compare the two).
//!
//! `compile()` does everything that allocates (wavetables per MIDI note, parsed modulation routes) and must run
//! off the audio thread. `Synth` then renders with no allocation: voices are preallocated and the compiled patch
//! is swapped in as a whole.
//!
//! Per voice and sample: pitch (with glide) -> envelopes -> modulation sources -> mod matrix -> oscillators
//! -> filters (coefficients updated every 64 samples on an absolute grid) -> amp envelope, velocity, amp mods.

use crate::fx::Fx;
use crate::patch::{Envelope, Oscillator, Patch};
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
const N_SRC: usize = 10;

// modulation targets
const T_PITCH: usize = 0;
const T_AMP_LEVEL: usize = 1;
const T_AMP_PAN: usize = 2;
const T_OSC: usize = 3; // + osc * 6 + one of the O_* below
const O_PITCH: usize = 0;
const O_LEVEL: usize = 1;
const O_PAN: usize = 2;
const O_PW: usize = 3;
const O_POS: usize = 4;
const O_INDEX: usize = 5;
const T_FILTER: usize = T_OSC + MAX_OSCS * 6; // + filter * 2 + (0 cutoff | 1 resonance)
const N_TGT: usize = T_FILTER + MAX_FILTERS * 2;

// envelopes per voice: amp, env1, env2, then each oscillator's own
const E_AMP: usize = 0;
const E_OSC: usize = 3;
const N_ENV: usize = E_OSC + MAX_OSCS;

// randomness tags shared with mcpsynth/rand.py
const TAG_NOTE_RANDOM: u64 = 1;
const TAG_LFO: u64 = 16;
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

/// ADSR value `t` samples after key-down, for a segment that started from `start` level.
/// Matches Python `envelope_segments` for one segment.
#[inline]
fn ads(e: &Envelope, t: u64, start: f64, sr: f64) -> f64 {
    let ts = t as f64 / sr;
    let ta = e.attack_s as f64 * (1.0 - start);
    let tau_d = e.decay_s as f64 / 4.6;
    let s = e.sustain as f64;
    if ta > 0.0 && ts < ta {
        start + (1.0 - start) * ts / ta
    } else {
        s + (1.0 - s) * (-(ts - ta.max(0.0)) / tau_d).exp()
    }
}

/// `t` and `off` are relative to the segment's key-down.
#[inline]
fn env_value(e: &Envelope, t: u64, off: Option<u64>, start: f64, sr: f64) -> f64 {
    match off {
        Some(o) if t >= o => {
            let level = if o > 0 { ads(e, o - 1, start, sr) } else { start };
            level * (-((t - o) as f64 / sr) / (e.release_s as f64 / 4.6)).exp()
        }
        _ => ads(e, t, start, sr),
    }
}

// ------------------------------------------------------------------ compiled patch

enum OscKind {
    /// `pw`: Some(pulse width) for va pulse (position follows pulse-width modulation)
    Table { position: f64, pw: Option<f64>, modulatable_position: bool },
    Fm { carrier_ratio: f64, mod_ratio: f64, mod_fixed_hz: f64, index: f64 },
    Noise { color: NoiseColor, stereo: bool },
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
    spreads: [f64; MAX_UNISON],
    /// pan gains per unison voice (incl. 1/sqrt(unison)) when the pan isn't modulated
    gains: [(f64, f64); MAX_UNISON],
    ugain: f64,
    level: f64,
    random_phase: bool,
    amp_env: Option<Envelope>,
    /// per MIDI note (or a single entry for fixed pitch)
    tables: Option<NoteTables>,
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
    key_track: f64,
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
}

pub struct CompiledPatch {
    pub patch: Patch,
    pub unsupported: Vec<String>,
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
    env1: Option<Envelope>,
    env2: Option<Envelope>,
    /// effect chain with its buffers (a new patch starts with fresh, silent effects)
    fx: Vec<Fx>,
}

impl CompiledPatch {
    pub fn name(&self) -> &str {
        &self.patch.name
    }
}

fn pitch_headroom(p: &Patch, osc_index: usize, detune_cents: f32) -> f64 {
    let key = format!("osc{}.pitch", osc_index + 1);
    let mods: f32 = p.modulation.iter().filter(|m| m.target == "pitch" || m.target == key).map(|m| m.amount.abs()).sum();
    (mods + detune_cents / 200.0) as f64
}

fn parse_source(s: &str) -> Option<usize> {
    Some(match s {
        "amp_env" => S_AMP,
        "env1" => S_ENV1,
        "env2" => S_ENV2,
        "velocity" => S_VEL,
        "key" => S_KEY,
        "note_random" => S_RAND,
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
            _ => return None,
        };
        return Some(T_OSC + (i - 1) * 6 + k);
    }
    if let Some(n) = head.strip_prefix("filter") {
        let i: usize = n.parse().ok()?;
        if !(1..=MAX_FILTERS).contains(&i) {
            return None;
        }
        let k = match param {
            "cutoff" => 0,
            "resonance" => 1,
            _ => return None,
        };
        return Some(T_FILTER + (i - 1) * 2 + k);
    }
    None
}

/// Build everything the audio thread needs. Allocates; call off the audio thread.
pub fn compile(patch: Patch, sr: f32) -> CompiledPatch {
    let mut oscs = Vec::new();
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
            Oscillator::Fm { common, carrier_ratio, mod_ratio, mod_fixed_hz, index } => (
                common,
                OscKind::Fm {
                    carrier_ratio: *carrier_ratio as f64,
                    mod_ratio: *mod_ratio as f64,
                    mod_fixed_hz: *mod_fixed_hz as f64,
                    index: *index as f64,
                },
                None,
            ),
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
                    spreads: [0.0; MAX_UNISON],
                    gains: [pan_gains(*pan as f64); MAX_UNISON],
                    ugain: 1.0,
                    level: db(*level_db as f64),
                    random_phase: false,
                    amp_env: amp_env.clone(),
                    tables: None,
                });
                continue;
            }
        };
        let u = (common.unison.voices as usize).clamp(1, MAX_UNISON);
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
            let build_for = |base_midi: f64| -> NoteTable {
                // Python rounds the base frequency to 3 decimals before building
                let f0 = (midi_to_hz(base_midi) * 1000.0).round() / 1000.0;
                tables::build(&name, &positions, f0, sr as f64, headroom)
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
        });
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
            drive: (f.drive_db > 0.0).then(|| db(f.drive_db as f64)),
            key_track: f.key_track as f64,
        })
        .collect();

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
    let mut modded = [false; N_TGT];
    for m in patch.modulation.iter().take(MAX_ROUTES) {
        let (Some(src), Some(tgt)) = (parse_source(&m.source), parse_target(&m.target)) else { continue };
        if src < MAX_LFOS && src >= lfos.len() {
            continue; // undefined LFO (the validator rejects these)
        }
        routes.push(Route { src, tgt, amount: m.amount as f64 });
        modded[tgt] = true;
    }

    let v = &patch.voice;
    let unsupported = patch.unsupported();
    CompiledPatch {
        oscs,
        filters,
        lfos,
        routes,
        modded,
        mono: v.mode != "poly",
        legato: v.mode == "legato",
        glide_tau: if v.mode != "poly" { v.glide_s as f64 / 4.6 } else { 0.0 },
        glide_always: v.glide_mode == "always",
        env1: patch.envelopes.env1.clone(),
        env2: patch.envelopes.env2.clone(),
        fx: patch.fx.iter().map(|e| Fx::new(e, sr as f64)).collect(),
        unsupported,
        patch,
    }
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
#[derive(Clone, Copy, Default)]
struct FilterState {
    coeffs: [[f64; 5]; 2],
    z: [[[f64; 2]; 2]; 2], // [stage][channel][state]
}

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    note: u8,
    vel: f64,
    /// ordinal of the note-on that started the current segment (keys note_random and retriggered LFOs)
    ord: u64,
    note_rand: f64,
    /// samples since the voice started
    t: u64,
    /// current key-down segment: start, key-up (both voice samples)
    seg_on: u64,
    off: Option<u64>,
    kill_at: Option<u64>,
    age: u64,
    /// pitch in MIDI notes (with glide)
    pitch: f64,
    target: f64,
    glide_from: f64,
    glide_t0: u64,
    gliding: bool,
    env_start: [f64; N_ENV],
    env_last: [f64; N_ENV],
    phase: [[f64; MAX_UNISON]; MAX_OSCS],
    mphase: [[f64; MAX_UNISON]; MAX_OSCS],
    pink: [[Pink; 2]; MAX_OSCS],
    brown: [[f32; 2]; MAX_OSCS],
    filters: [FilterState; MAX_FILTERS],
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false,
            note: 0,
            vel: 0.0,
            ord: 0,
            note_rand: 0.0,
            t: 0,
            seg_on: 0,
            off: None,
            kill_at: None,
            age: 0,
            pitch: 0.0,
            target: 0.0,
            glide_from: 0.0,
            glide_t0: 0,
            gliding: false,
            env_start: [0.0; N_ENV],
            env_last: [0.0; N_ENV],
            phase: [[0.0; MAX_UNISON]; MAX_OSCS],
            mphase: [[0.0; MAX_UNISON]; MAX_OSCS],
            pink: [[Pink::default(); 2]; MAX_OSCS],
            brown: [[0.0; 2]; MAX_OSCS],
            filters: [FilterState::default(); MAX_FILTERS],
        }
    }
}

impl Voice {
    fn alive(&self) -> bool {
        self.active && self.kill_at.is_none_or(|k| self.t < k)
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
    voices: Vec<Voice>,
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
            voices: vec![Voice::default(); max_voices.max(1)],
            patch: None,
            clock: 0,
            age_counter: 0,
            note_counter: 0,
            bpm: 120.0,
            rng: Rng(0x9E37_79B9_7F4A_7C15),
            stack: [(0, 0.0, 0); MONO_STACK],
            stack_len: 0,
            mono_used: false,
            dc_b0: 1.0 / (1.0 + k),
            dc_a1: (k - 1.0) / (k + 1.0),
            dc_x: [0.0; 2],
            dc_y: [0.0; 2],
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Song tempo for synced LFOs.
    pub fn set_tempo(&mut self, bpm: f64) {
        if bpm.is_finite() && bpm > 0.0 {
            self.bpm = bpm;
        }
    }

    /// Swap in a new patch (no allocation). Returns the old one so the caller can drop it off-thread.
    /// Sounding notes are cut: a new preset should be heard on its own.
    pub fn set_patch(&mut self, p: Box<CompiledPatch>) -> Option<Box<CompiledPatch>> {
        for v in self.voices.iter_mut() {
            v.active = false;
        }
        self.stack_len = 0;
        self.mono_used = false;
        self.note_counter = 0;
        self.patch.replace(p)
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
            note_rand: hash_uniform(p.patch.seed, TAG_NOTE_RANDOM, ord, 0),
            age: self.age_counter,
            pitch: note as f64,
            target: note as f64,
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
        let Some(p) = self.patch.as_deref() else { return };
        let ord = self.note_counter;
        self.note_counter += 1;
        let vel = vel as f64;
        if p.mono {
            self.mono_on(note, vel, ord);
            return;
        }
        // free voice, else steal the oldest
        let idx = match self.voices.iter().position(|v| !v.active) {
            Some(i) => i,
            None => (0..self.voices.len()).min_by_key(|&i| self.voices[i].age).unwrap_or(0),
        };
        self.voices[idx] = self.fresh_voice(note, vel, ord);
    }

    pub fn note_off(&mut self, note: u8) {
        let Some(p) = self.patch.as_deref() else { return };
        if p.mono {
            self.mono_off(note);
            return;
        }
        let tail = self.tail();
        for v in self.voices.iter_mut() {
            if v.active && v.note == note && v.off.is_none() {
                let off = v.t.max(v.seg_on + 1);
                v.off = Some(off);
                v.kill_at = Some(off + tail);
            }
        }
    }

    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.active = false;
        }
        self.stack_len = 0;
    }

    fn tail(&self) -> u64 {
        let p = self.patch.as_deref().unwrap();
        (2.0 * p.patch.envelopes.amp.release_s * self.sr) as u64 + 64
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
            self.voices[0] = v;
            self.mono_used = true;
        } else if held {
            self.mono_change(note, vel, ord, !legato, glide);
        } else {
            self.mono_change(note, vel, ord, true, glide && glide_always);
        }
    }

    fn mono_off(&mut self, note: u8) {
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
        }
    }

    /// Move the mono voice to `note`: retrigger the envelopes (from their current level) or not, glide or jump.
    fn mono_change(&mut self, note: u8, vel: f64, ord: u64, retrig: bool, glide: bool) {
        let seed = self.patch.as_deref().unwrap().patch.seed;
        let v = &mut self.voices[0];
        if retrig {
            v.env_start = v.env_last;
            v.seg_on = v.t;
            v.vel = vel;
            v.ord = ord;
            v.note_rand = hash_uniform(seed, TAG_NOTE_RANDOM, ord, 0);
        }
        v.off = None;
        v.kill_at = None;
        v.note = note;
        v.target = note as f64;
        if glide {
            v.glide_from = v.pitch; // where the voice was on the previous sample
            v.glide_t0 = v.t;
            v.gliding = true;
        } else {
            v.gliding = false;
            v.pitch = note as f64;
        }
    }

    /// Render `out_l.len()` samples, overwriting the buffers.
    pub fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        out_l.fill(0.0);
        out_r.fill(0.0);
        let n = out_l.len();
        let Some(p) = self.patch.as_deref() else {
            self.clock += n as u64;
            return;
        };
        let sr = self.sr as f64;
        let amp_env = &p.patch.envelopes.amp;
        let vel_exp = 2.0 * p.patch.master.velocity_sensitivity as f64;
        let seed = p.patch.seed;
        let lfo_rates: [f64; MAX_LFOS] = std::array::from_fn(|i| {
            p.lfos.get(i).map_or(0.0, |l| match l.sync_beats {
                Some(b) => 1.0 / (b * 60.0 / self.bpm),
                None => l.rate_hz,
            })
        });
        let mut rng = self.rng;
        let clock = self.clock;

        for v in self.voices.iter_mut().filter(|v| v.active) {
            for i in 0..n {
                if let Some(k) = v.kill_at {
                    if v.t >= k {
                        v.active = false;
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
                let pitch = v.pitch;

                // envelopes, relative to the current key-down segment
                let trel = v.t - v.seg_on;
                let offrel = v.off.map(|o| o - v.seg_on);
                let mut src = [0.0f64; N_SRC];
                let a = env_value(amp_env, trel, offrel, v.env_start[E_AMP], sr);
                v.env_last[E_AMP] = a;
                src[S_AMP] = a;
                if let Some(e) = &p.env1 {
                    let x = env_value(e, trel, offrel, v.env_start[1], sr);
                    v.env_last[1] = x;
                    src[S_ENV1] = x;
                }
                if let Some(e) = &p.env2 {
                    let x = env_value(e, trel, offrel, v.env_start[2], sr);
                    v.env_last[2] = x;
                    src[S_ENV2] = x;
                }
                src[S_VEL] = v.vel;
                src[S_KEY] = (pitch - 60.0) / 12.0;
                src[S_RAND] = v.note_rand;
                for (li, l) in p.lfos.iter().enumerate() {
                    let (k, who) = if l.retrigger { (trel, v.ord) } else { (abs, GLOBAL) };
                    let rate = lfo_rates[li];
                    let ph = l.phase + rate * k as f64 / sr;
                    let w = match l.shape {
                        LfoShape::Sine => (TAU * ph).sin(),
                        LfoShape::Triangle => 1.0 - 4.0 * (ph.rem_euclid(1.0) - 0.5).abs(),
                        LfoShape::Saw => 2.0 * ph.rem_euclid(1.0) - 1.0,
                        LfoShape::Square => {
                            if ph.rem_euclid(1.0) < 0.5 {
                                1.0
                            } else {
                                -1.0
                            }
                        }
                        LfoShape::SampleHold | LfoShape::SmoothRandom => {
                            let x = ph - l.phase;
                            let cyc = x.floor() as i64;
                            let v0 = hash_uniform(seed, TAG_LFO + li as u64, who, cyc);
                            if l.shape == LfoShape::SampleHold {
                                v0
                            } else {
                                let m = (1.0 - (PI * x.rem_euclid(1.0)).cos()) / 2.0;
                                v0 * (1.0 - m) + hash_uniform(seed, TAG_LFO + li as u64, who, cyc + 1) * m
                            }
                        }
                    };
                    let fade = if l.fade_in_s > 0.0 { (trel as f64 / sr / l.fade_in_s).clamp(0.0, 1.0) } else { 1.0 };
                    src[li] = w * fade;
                }

                // mod matrix (summed in list order, as Python)
                let mut tg = [0.0f64; N_TGT];
                for r in &p.routes {
                    tg[r.tgt] += r.amount * src[r.src];
                }

                // oscillators
                let (mut l, mut r) = (0.0f64, 0.0f64);
                for (oi, osc) in p.oscs.iter().enumerate() {
                    let to = T_OSC + oi * 6;
                    let mut level = if p.modded[to + O_LEVEL] { db(osc.level_db + tg[to + O_LEVEL]) } else { osc.level };
                    let pan_modded = p.modded[to + O_PAN];
                    if let Some(e) = &osc.amp_env {
                        let x = env_value(e, trel, offrel, v.env_start[E_OSC + oi], sr);
                        v.env_last[E_OSC + oi] = x;
                        level *= x;
                    }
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
                            let pm = tg[T_PITCH] + tg[to + O_PITCH];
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
                            let f0 = midi_to_hz(base + pm);
                            for u in 0..osc.unison {
                                let f = if u == 0 && osc.unison == 1 { f0 } else { f0 * osc.ratios[u] };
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
                        }
                        OscKind::Fm { carrier_ratio, mod_ratio, mod_fixed_hz, index } => {
                            let base = osc.fixed_midi.unwrap_or(pitch) + osc.offset;
                            let pm = tg[T_PITCH] + tg[to + O_PITCH];
                            let idx = (index + tg[to + O_INDEX]).clamp(0.0, 40.0);
                            let f0 = midi_to_hz(base + pm);
                            for u in 0..osc.unison {
                                let f = if u == 0 && osc.unison == 1 { f0 } else { f0 * osc.ratios[u] };
                                let ph = &mut v.phase[oi][u];
                                *ph = (*ph + f * carrier_ratio / sr).fract();
                                let mp = &mut v.mphase[oi][u];
                                *mp = (*mp + (f * mod_ratio + mod_fixed_hz) / sr).fract();
                                let s = ((TAU * *ph) + idx * (TAU * *mp).sin()).sin() * level;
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

                // filters in series; coefficients follow modulation at the voice start and every 64 absolute samples
                let update = v.t == 0 || abs % FILTER_BLOCK == 0;
                for (fi, f) in p.filters.iter().enumerate() {
                    let st = &mut v.filters[fi];
                    if update {
                        let tf = T_FILTER + fi * 2;
                        let cutoff = (f.cutoff_hz * 2f64.powf(f.key_track * src[S_KEY] + tg[tf])).clamp(20.0, 20000.0);
                        let res = (f.resonance + tg[tf + 1]).clamp(0.0, 1.0);
                        if f.slope24 {
                            st.coeffs[0] = biquad(f.kind, cutoff, 0.541, sr);
                            st.coeffs[1] = biquad(f.kind, cutoff, 1.307 + res * res * 22.0, sr);
                        } else {
                            st.coeffs[0] = biquad(f.kind, cutoff, 0.707 + res * res * 24.0, sr);
                        }
                    }
                    let mut x = [l, r];
                    if let Some(g) = f.drive {
                        let norm = g.tanh();
                        x = [(g * x[0]).tanh() / norm, (g * x[1]).tanh() / norm];
                    }
                    for stage in 0..(if f.slope24 { 2 } else { 1 }) {
                        let c = st.coeffs[stage];
                        for (ch, xc) in x.iter_mut().enumerate() {
                            let z = &mut st.z[stage][ch];
                            let y = c[0] * *xc + z[0];
                            z[0] = c[1] * *xc - c[3] * y + z[1];
                            z[1] = c[2] * *xc - c[4] * y;
                            *xc = y;
                        }
                    }
                    l = x[0];
                    r = x[1];
                }

                // amp: envelope, velocity, amp mods
                let mut amp = a * v.vel.max(1e-6).powf(vel_exp);
                if p.modded[T_AMP_LEVEL] {
                    amp *= db(tg[T_AMP_LEVEL]);
                }
                let (gl, gr) = if p.modded[T_AMP_PAN] { pan_gains(tg[T_AMP_PAN]) } else { (1.0, 1.0) };
                out_l[i] += (l * amp * gl) as f32;
                out_r[i] += (r * amp * gr) as f32;
                v.t += 1;
            }
        }
        self.rng = rng;

        // effects in list order, on the sum of all voices
        let bpm = self.bpm;
        let p = self.patch.as_deref_mut().unwrap();
        if !p.fx.is_empty() {
            for i in 0..n {
                let mut x = [out_l[i] as f64, out_r[i] as f64];
                for f in p.fx.iter_mut() {
                    x = f.process(x, clock + i as u64, sr, bpm);
                }
                out_l[i] = x[0] as f32;
                out_r[i] = x[1] as f32;
            }
        }
        self.clock += n as u64;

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
                let side = (s[0] - s[1]) * 0.5 * w;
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
}
fn one() -> f64 {
    1.0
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
pub fn render(patch: Patch, notes: &[Note], sr: f32, seconds: f64) -> (Vec<f32>, Vec<f32>) {
    let total = (seconds * sr as f64) as usize;
    let mut sorted: Vec<&Note> = notes.iter().collect();
    sorted.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal));
    let mut events: Vec<(usize, bool, u8, f32)> = Vec::new(); // (sample, on?, note, vel)
    for n in sorted {
        let Some(k) = note_number(&n.note) else { continue };
        let s = (n.start * sr as f64) as usize;
        let gate = ((n.dur * sr as f64) as usize).max(1);
        events.push((s, true, k, n.vel));
        events.push((s + gate, false, k, 0.0));
    }
    events.sort_by_key(|e| (e.0, e.1)); // offs before ons at the same sample
    let mut synth = Synth::new(sr, 64);
    synth.set_patch(Box::new(compile(patch, sr)));
    let (mut l, mut r) = (vec![0.0f32; total], vec![0.0f32; total]);
    let mut pos = 0;
    let mut ev = events.into_iter().peekable();
    while pos < total {
        while let Some(&(s, on, k, v)) = ev.peek() {
            if s > pos {
                break;
            }
            if on {
                synth.note_on(k, v)
            } else {
                synth.note_off(k)
            }
            ev.next();
        }
        let next = ev.peek().map(|e| e.0).unwrap_or(total).min(total);
        let end = next.max(pos + 1).min(total);
        synth.process(&mut l[pos..end], &mut r[pos..end]);
        pos = end;
    }
    (l, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_matches_python() {
        // values printed by mcpsynth.rand.hash_uniform
        assert_eq!(hash_uniform(0, 1, 0, 0), 0.6386765272029058);
        let g = [0.94382856, 0.96593457, -0.59104478];
        for (b, want) in g.iter().enumerate() {
            assert!((hash_uniform(-5, 17, u64::MAX, b as i64) - want).abs() < 1e-8);
        }
    }

    #[test]
    fn targets_parse() {
        assert_eq!(parse_target("osc2.position"), Some(T_OSC + 6 + O_POS));
        assert_eq!(parse_target("filter2.resonance"), Some(T_FILTER + 3));
        assert_eq!(parse_target("osc5.level"), None);
        assert_eq!(parse_source("lfo4"), Some(3));
        assert_eq!(sync_beats("1/8d"), Some(0.75));
    }
}
