//! Band-limited wavetables: a port of `mcpsynth/tables.py`.
//!
//! Every oscillator shape is a table of FRAMES frames defined by harmonic amplitudes. Frames are
//! rendered per MIDI note with only the harmonics that fit below Nyquist, built at patch-compile time
//! (never on the audio thread).

use realfft::RealFftPlanner;
use std::sync::Arc;

pub const TABLE_LEN: usize = 2048;
pub const FRAMES: usize = 16;

/// One table for one note: `frames * TABLE_LEN` samples, each frame normalized to peak 1.
#[derive(Clone)]
pub struct NoteTable {
    pub frames: usize,
    pub data: Vec<f32>,
    /// harmonics in each frame (hard sync restarts 1/harmonics of a cycle in, past the table's own ripple)
    pub harmonics: usize,
}

/// Seeded random spectra for the 'digital' table (fixed seed, like the Python version's).
fn digital_spectra(n: usize) -> Vec<Vec<f64>> {
    let mut state: u64 = 1234;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..FRAMES)
        .map(|_| {
            (1..=n)
                .map(|k| if k == 1 { 1.0 } else { next().powi(3) / (k as f64).sqrt() })
                .collect()
        })
        .collect()
}

/// Harmonic amplitudes (sine phase) of one frame at `pos` (0..1) for harmonics 1..=n.
pub fn frame_spectrum(table: &str, pos: f64, n: usize, f0: f64) -> Vec<f64> {
    let ks: Vec<f64> = (1..=n).map(|k| k as f64).collect();
    let saw = |k: f64| 1.0 / k;
    let square = |k: f64| if k as u64 % 2 == 1 { 1.0 / k } else { 0.0 };
    let tri = |k: f64| {
        let ki = k as u64;
        if ki % 2 == 1 {
            let sign = if ((ki - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 };
            sign / (k * k)
        } else {
            0.0
        }
    };
    let sine = |k: f64| if k == 1.0 { 1.0 } else { 0.0 };
    match table {
        "basic" => {
            let x = pos * 3.0;
            let i = (x as usize).min(2);
            let f = x - i as f64;
            ks.iter()
                .map(|&k| {
                    let shapes = [sine(k), tri(k), saw(k), square(k)];
                    (1.0 - f) * shapes[i] + f * shapes[i + 1]
                })
                .collect()
        }
        "pwm" => {
            let pw = 0.5 - 0.45 * pos;
            ks.iter().map(|&k| (std::f64::consts::PI * k * pw).sin() / k).collect()
        }
        "harmonic_sweep" => {
            let nb = 1.0 + pos * 60.0;
            ks.iter().map(|&k| (1.0 / k) * (-((k - 1.0) / nb).powi(2)).exp()).collect()
        }
        "odd_even" => ks.iter().map(|&k| if k as u64 % 2 == 1 { 1.0 / k } else { pos / k }).collect(),
        "sparse" => {
            // Python uses rng(7) for per-partial weights; the exact values are cosmetic. Fixed weights here.
            let partials = [1u64, 2, 3, 5, 8, 12, 16, 24];
            let weights = [0.9, 0.75, 0.85, 0.7, 0.8, 0.65, 0.9, 0.7];
            ks.iter()
                .map(|&k| {
                    let ki = k as u64;
                    match partials.iter().position(|&p| p == ki) {
                        Some(j) => {
                            let w = (1.0 - (pos * (partials.len() - 1) as f64 - j as f64).abs() / 2.5).clamp(0.0, 1.0);
                            weights[j] * if ki == 1 { w.max(1.0) } else { w }
                        }
                        None => 0.0,
                    }
                })
                .collect()
        }
        "digital" => {
            let a = digital_spectra(n);
            let x = pos * (FRAMES - 1) as f64;
            let i = (x as usize).min(FRAMES - 2);
            let f = x - i as f64;
            (0..n).map(|j| (1.0 - f) * a[i][j] + f * a[i + 1][j]).collect()
        }
        "formant" => {
            let vowels = [(800.0, 1150.0, 2900.0), (400.0, 1600.0, 2700.0), (270.0, 2300.0, 3000.0), (450.0, 800.0, 2830.0), (325.0, 700.0, 2530.0)];
            let x = pos * (vowels.len() - 1) as f64;
            let i = (x as usize).min(vowels.len() - 2);
            let f = x - i as f64;
            let lerp = |a: f64, b: f64| (1.0 - f) * a + f * b;
            let fm = [lerp(vowels[i].0, vowels[i + 1].0), lerp(vowels[i].1, vowels[i + 1].1), lerp(vowels[i].2, vowels[i + 1].2)];
            let gains = [1.0, 0.6, 0.3];
            ks.iter()
                .map(|&k| {
                    let freq = k * f0;
                    let env: f64 = fm
                        .iter()
                        .zip(gains)
                        .map(|(&ff, g)| g * (-0.5 * ((freq - ff) / (0.12 * ff + 40.0)).powi(2)).exp())
                        .sum();
                    env / k.sqrt() + 0.02 / k
                })
                .collect()
        }
        _ => ks.iter().map(|&k| saw(k)).collect(),
    }
}

/// Render frames for one note. `positions`: frame positions to render (one for a fixed VA shape,
/// FRAMES evenly spaced for morphing tables). Mirrors Python `build_frames`.
pub fn build(table: &str, positions: &[f64], f0: f64, sr: f64, headroom_semitones: f64) -> NoteTable {
    let f_top = f0 * 2f64.powf(headroom_semitones.max(0.0) / 12.0);
    let n = ((0.45 * sr / f_top.max(1e-3)).floor() as usize).clamp(1, TABLE_LEN / 2 - 1);
    let mut planner = RealFftPlanner::<f64>::new();
    let ifft = planner.plan_fft_inverse(TABLE_LEN);
    let mut data = Vec::with_capacity(positions.len() * TABLE_LEN);
    let mut spec = ifft.make_input_vec();
    let mut out = ifft.make_output_vec();
    for &pos in positions {
        let amps = frame_spectrum(table, pos, n, f0);
        for c in spec.iter_mut() {
            *c = Default::default();
        }
        // sine phase: X[k] = -i * a_k * N/2 ; realfft's inverse is unnormalized (like numpy's irfft * N)
        for (k, &a) in amps.iter().enumerate() {
            spec[k + 1].im = -a * (TABLE_LEN as f64 / 2.0);
        }
        ifft.process(&mut spec, &mut out).expect("ifft");
        let peak = out.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9);
        data.extend(out.iter().map(|v| (v / peak) as f32)); // peak-normalized, so the FFT scale cancels
    }
    NoteTable { frames: positions.len(), data, harmonics: n }
}

/// Frames for one note from a custom table's harmonics (Python `build_frames` with `spectra`).
pub fn build_custom(spectra: &[Vec<(f64, f64)>], f0: f64, sr: f64, headroom_semitones: f64) -> NoteTable {
    let f_top = f0 * 2f64.powf(headroom_semitones.max(0.0) / 12.0);
    let n = ((0.45 * sr / f_top.max(1e-3)).floor() as usize).clamp(1, TABLE_LEN / 2 - 1);
    let mut planner = RealFftPlanner::<f64>::new();
    let ifft = planner.plan_fft_inverse(TABLE_LEN);
    let mut data = Vec::with_capacity(spectra.len() * TABLE_LEN);
    let mut spec = ifft.make_input_vec();
    let mut out = ifft.make_output_vec();
    for frame in spectra {
        for c in spec.iter_mut() {
            *c = Default::default();
        }
        for (k, &(re, im)) in frame.iter().take(n).enumerate() {
            spec[k + 1].re = re * (TABLE_LEN as f64 / 2.0);
            spec[k + 1].im = im * (TABLE_LEN as f64 / 2.0);
        }
        ifft.process(&mut spec, &mut out).expect("ifft");
        let peak = out.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9);
        data.extend(out.iter().map(|v| (v / peak) as f32));
    }
    NoteTable { frames: spectra.len(), data, harmonics: n }
}

pub fn all_positions() -> Vec<f64> {
    (0..FRAMES).map(|i| i as f64 / (FRAMES - 1) as f64).collect()
}

/// Read a table: `phase` in cycles [0,1), `position` 0..1 across frames. Linear in both, like Python.
#[inline(always)]
pub fn lookup(t: &NoteTable, phase: f64, position: f32) -> f32 {
    let ph = phase * TABLE_LEN as f64;
    let i0 = ph as usize % TABLE_LEN;
    let fr = (ph - ph.floor()) as f32;
    let i1 = (i0 + 1) % TABLE_LEN;
    if t.frames == 1 {
        let d = &t.data;
        return d[i0] * (1.0 - fr) + d[i1] * fr;
    }
    let pos = position.clamp(0.0, 1.0) * (t.frames - 1) as f32;
    let f0 = (pos as usize).min(t.frames - 2);
    let ff = pos - f0 as f32;
    let a = &t.data[f0 * TABLE_LEN..(f0 + 1) * TABLE_LEN];
    let b = &t.data[(f0 + 1) * TABLE_LEN..(f0 + 2) * TABLE_LEN];
    let va = a[i0] * (1.0 - fr) + a[i1] * fr;
    let vb = b[i0] * (1.0 - fr) + b[i1] * fr;
    va * (1.0 - ff) + vb * ff
}

/// Tables for all 128 MIDI notes, shared between voices.
pub type NoteTables = Arc<Vec<NoteTable>>;
