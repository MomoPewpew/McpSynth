//! Real-time synth engine, ported from `mcpsynth/engine.py`.
//!
//! `compile()` does everything that allocates (wavetables per MIDI note) and must run off the audio
//! thread. `Synth` then renders with no allocation: voices are preallocated and the compiled patch is
//! swapped in as a whole.

use crate::patch::{Envelope, Oscillator, Patch};
use crate::tables::{self, NoteTable, NoteTables};
use std::f64::consts::TAU;
use std::sync::Arc;

pub const MAX_UNISON: usize = 8;
pub const MAX_OSCS: usize = 4;

#[inline]
pub fn midi_to_hz(m: f64) -> f64 {
    440.0 * 2f64.powf((m - 69.0) / 12.0)
}

#[inline]
fn hz_to_midi(f: f64) -> f64 {
    69.0 + 12.0 * (f / 440.0).log2()
}

#[inline]
fn db(x: f32) -> f32 {
    10f32.powf(x / 20.0)
}

fn pan_gains(pan: f32) -> (f32, f32) {
    let p = (pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
    (p.cos() * std::f32::consts::SQRT_2, p.sin() * std::f32::consts::SQRT_2)
}

// ------------------------------------------------------------------ envelopes

/// ADSR value `t` samples after key-down, for a voice that started from `start` level.
/// Matches Python `envelope_segments` for one segment.
#[inline]
fn ads(e: &Envelope, t: u64, start: f32, sr: f32) -> f32 {
    let ts = t as f32 / sr;
    let ta = e.attack_s * (1.0 - start);
    let tau_d = e.decay_s / 4.6;
    if ta > 0.0 && ts < ta {
        start + (1.0 - start) * ts / ta
    } else {
        e.sustain + (1.0 - e.sustain) * (-(ts - ta.max(0.0)) / tau_d).exp()
    }
}

#[inline]
fn env_value(e: &Envelope, t: u64, off: Option<u64>, start: f32, sr: f32) -> f32 {
    match off {
        Some(o) if t >= o => {
            let level = if o > 0 { ads(e, o - 1, start, sr) } else { start };
            level * (-((t - o) as f32 / sr) / (e.release_s / 4.6)).exp()
        }
        _ => ads(e, t, start, sr),
    }
}

// ------------------------------------------------------------------ compiled patch

enum OscKind {
    Table { position: f32 },
    Fm { carrier_ratio: f64, mod_ratio: f64, mod_fixed_hz: f64, index: f32 },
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
    level: f32,
    /// semitones + cents relative to the note (or to fixed_hz)
    offset: f64,
    fixed_midi: Option<f64>,
    unison: usize,
    detunes: [f64; MAX_UNISON],
    gains: [(f32, f32); MAX_UNISON],
    random_phase: bool,
    amp_env: Option<Envelope>,
    /// per MIDI note (or a single entry for fixed pitch)
    tables: Option<NoteTables>,
}

pub struct CompiledPatch {
    pub patch: Patch,
    pub unsupported: Vec<String>,
    oscs: Vec<CompiledOsc>,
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

/// Build everything the audio thread needs. Allocates; call off the audio thread.
pub fn compile(patch: Patch, sr: f32) -> CompiledPatch {
    let mut oscs = Vec::new();
    for (oi, osc) in patch.oscillators.iter().take(MAX_OSCS).enumerate() {
        let (common, kind, table_spec) = match osc {
            Oscillator::Va { common, wave, pulse_width } => {
                let spec = match wave.as_str() {
                    "pulse" => ("pwm", tables::all_positions(), ((pulse_width - 0.5).abs() / 0.45).clamp(0.0, 1.0)),
                    "sine" => ("basic", vec![0.0], 0.0),
                    "triangle" => ("basic", vec![1.0 / 3.0], 0.0),
                    "square" => ("basic", vec![1.0], 0.0),
                    _ => ("basic", vec![2.0 / 3.0], 0.0),
                };
                (Some(common), OscKind::Table { position: spec.2 }, Some((spec.0.to_string(), spec.1)))
            }
            Oscillator::Wavetable { common, table, position } => {
                (Some(common), OscKind::Table { position: *position }, Some((table.clone(), tables::all_positions())))
            }
            Oscillator::Fm { common, carrier_ratio, mod_ratio, mod_fixed_hz, index } => (
                Some(common),
                OscKind::Fm {
                    carrier_ratio: *carrier_ratio as f64,
                    mod_ratio: *mod_ratio as f64,
                    mod_fixed_hz: *mod_fixed_hz as f64,
                    index: *index,
                },
                None,
            ),
            Oscillator::Noise { color, level_db, pan, stereo, amp_env } => {
                let c = match color.as_str() {
                    "pink" => NoiseColor::Pink,
                    "brown" => NoiseColor::Brown,
                    _ => NoiseColor::White,
                };
                let (gl, gr) = pan_gains(*pan);
                let mut gains = [(0.0, 0.0); MAX_UNISON];
                gains[0] = (gl, gr);
                oscs.push(CompiledOsc {
                    kind: OscKind::Noise { color: c, stereo: *stereo },
                    level: db(*level_db),
                    offset: 0.0,
                    fixed_midi: None,
                    unison: 1,
                    detunes: [0.0; MAX_UNISON],
                    gains,
                    random_phase: false,
                    amp_env: amp_env.clone(),
                    tables: None,
                });
                continue;
            }
        };
        let common = common.unwrap();
        let u = (common.unison.voices as usize).clamp(1, MAX_UNISON);
        let mut detunes = [0.0; MAX_UNISON];
        let mut gains = [(0.0, 0.0); MAX_UNISON];
        let ugain = 1.0 / (u as f32).sqrt();
        for i in 0..u {
            let frac = if u > 1 { i as f32 / (u - 1) as f32 * 2.0 - 1.0 } else { 0.0 };
            detunes[i] = (frac * common.unison.detune_cents / 2.0 / 100.0) as f64;
            let spread = if u > 1 { frac * common.unison.spread } else { 0.0 };
            let (gl, gr) = pan_gains(common.pan + spread);
            gains[i] = (gl * ugain, gr * ugain);
        }
        let offset = (common.semitones + common.cents / 100.0) as f64;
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
            level: db(common.level_db),
            offset,
            fixed_midi,
            unison: u,
            detunes,
            gains,
            random_phase: common.random_phase,
            amp_env: common.amp_env.clone(),
            tables,
        });
    }
    let unsupported = patch.unsupported();
    CompiledPatch { patch, unsupported, oscs }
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

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    note: u8,
    vel: f32,
    t: u64,
    off: Option<u64>,
    kill_at: Option<u64>,
    age: u64,
    phase: [[f64; MAX_UNISON]; MAX_OSCS],
    mphase: [[f64; MAX_UNISON]; MAX_OSCS],
    pink: [[Pink; 2]; MAX_OSCS],
    brown: [[f32; 2]; MAX_OSCS],
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false,
            note: 0,
            vel: 0.0,
            t: 0,
            off: None,
            kill_at: None,
            age: 0,
            phase: [[0.0; MAX_UNISON]; MAX_OSCS],
            mphase: [[0.0; MAX_UNISON]; MAX_OSCS],
            pink: [[Pink::default(); 2]; MAX_OSCS],
            brown: [[0.0; 2]; MAX_OSCS],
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
    voices: Vec<Voice>,
    patch: Option<Box<CompiledPatch>>,
    clock: u64,
    rng: Rng,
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
            voices: vec![Voice::default(); max_voices],
            patch: None,
            clock: 0,
            rng: Rng(0x9E37_79B9_7F4A_7C15),
            dc_b0: 1.0 / (1.0 + k),
            dc_a1: (k - 1.0) / (k + 1.0),
            dc_x: [0.0; 2],
            dc_y: [0.0; 2],
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Swap in a new patch (no allocation). Returns the old one so the caller can drop it off-thread.
    /// Sounding notes are cut: a new preset should be heard on its own.
    pub fn set_patch(&mut self, p: Box<CompiledPatch>) -> Option<Box<CompiledPatch>> {
        for v in self.voices.iter_mut() {
            v.active = false;
        }
        self.patch.replace(p)
    }

    pub fn patch(&self) -> Option<&CompiledPatch> {
        self.patch.as_deref()
    }

    pub fn note_on(&mut self, note: u8, vel: f32) {
        let Some(p) = self.patch.as_deref() else { return };
        // free voice, else steal the oldest
        let idx = match self.voices.iter().position(|v| !v.active) {
            Some(i) => i,
            None => (0..self.voices.len()).min_by_key(|&i| self.voices[i].age).unwrap_or(0),
        };
        self.clock += 1;
        let mut v = Voice { active: true, note, vel, age: self.clock, ..Voice::default() };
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
        self.voices[idx] = v;
    }

    pub fn note_off(&mut self, note: u8) {
        let Some(p) = self.patch.as_deref() else { return };
        let tail = (2.0 * p.patch.envelopes.amp.release_s * self.sr) as u64 + 64;
        for v in self.voices.iter_mut() {
            if v.active && v.note == note && v.off.is_none() {
                let off = v.t.max(1);
                v.off = Some(off);
                v.kill_at = Some(off + tail);
            }
        }
    }

    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.active = false;
        }
    }

    /// Render `out_l.len()` samples, overwriting the buffers.
    pub fn process(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        out_l.fill(0.0);
        out_r.fill(0.0);
        let Some(p) = self.patch.as_deref() else { return };
        let sr = self.sr;
        let amp = &p.patch.envelopes.amp;
        let vel_exp = 2.0 * p.patch.master.velocity_sensitivity;
        let mut rng = self.rng;
        for v in self.voices.iter_mut().filter(|v| v.active) {
            let vel_gain = v.vel.max(1e-6).powf(vel_exp);
            for i in 0..out_l.len() {
                if let Some(k) = v.kill_at {
                    if v.t >= k {
                        v.active = false;
                        break;
                    }
                }
                let a = env_value(amp, v.t, v.off, 0.0, sr) * vel_gain;
                let (mut l, mut r) = (0.0f32, 0.0f32);
                for (oi, osc) in p.oscs.iter().enumerate() {
                    let mut level = osc.level;
                    if let Some(e) = &osc.amp_env {
                        level *= env_value(e, v.t, v.off, 0.0, sr);
                    }
                    match &osc.kind {
                        OscKind::Noise { color, stereo } => {
                            let mut n = [0.0f32; 2];
                            for ch in 0..(if *stereo { 2 } else { 1 }) {
                                let w = rng.gauss();
                                n[ch] = match color {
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
                                n[1] = n[0];
                            }
                            let (gl, gr) = osc.gains[0];
                            l += n[0] * level * gl;
                            r += n[1] * level * gr;
                        }
                        OscKind::Table { position } => {
                            let base = osc.fixed_midi.unwrap_or(v.note as f64) + osc.offset;
                            let t = osc.tables.as_ref().unwrap();
                            let table = if osc.fixed_midi.is_some() { &t[0] } else { &t[v.note as usize] };
                            for u in 0..osc.unison {
                                let f = midi_to_hz(base + osc.detunes[u]);
                                let ph = &mut v.phase[oi][u];
                                *ph = (*ph + f / sr as f64).fract();
                                let s = tables::lookup(table, *ph, *position) * level;
                                l += s * osc.gains[u].0;
                                r += s * osc.gains[u].1;
                            }
                        }
                        OscKind::Fm { carrier_ratio, mod_ratio, mod_fixed_hz, index } => {
                            let base = osc.fixed_midi.unwrap_or(v.note as f64) + osc.offset;
                            for u in 0..osc.unison {
                                let f = midi_to_hz(base + osc.detunes[u]);
                                let ph = &mut v.phase[oi][u];
                                *ph = (*ph + f * carrier_ratio / sr as f64).fract();
                                let mp = &mut v.mphase[oi][u];
                                *mp = (*mp + (f * mod_ratio + mod_fixed_hz) / sr as f64).fract();
                                let s = ((TAU * *ph) + *index as f64 * (TAU * *mp).sin()).sin() as f32 * level;
                                l += s * osc.gains[u].0;
                                r += s * osc.gains[u].1;
                            }
                        }
                    }
                }
                out_l[i] += l * a;
                out_r[i] += r * a;
                v.t += 1;
            }
        }
        self.rng = rng;

        // master: DC blocker, width, level
        let m = &p.patch.master;
        let gain = db(m.level_db);
        let w = m.width;
        for i in 0..out_l.len() {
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
pub fn render(patch: Patch, notes: &[Note], sr: f32, seconds: f64) -> (Vec<f32>, Vec<f32>) {
    let total = (seconds * sr as f64) as usize;
    let mut events: Vec<(usize, bool, u8, f32)> = Vec::new(); // (sample, on?, note, vel)
    for n in notes {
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
