//! Effects, ported sample by sample from `mcpsynth/fx.py` (the reference; golden tests compare the two).
//!
//! All buffers are allocated in `Fx::new` (called from `compile`, off the audio thread); `process` never
//! allocates. Python computes the feedback effects in blocks for speed, but they are sample-recursive, so this
//! sample-by-sample version produces the same output.

use crate::patch::Effect;
use std::f64::consts::{PI, TAU};

/// Biquad, direct form II transposed (as scipy's lfilter), stereo.
#[derive(Clone, Copy, Default)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2], // a1, a2 (a0 normalized to 1)
    z: [[f64; 2]; 2],
}

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        Self { b: [b[0] / a[0], b[1] / a[0], b[2] / a[0]], a: [a[1] / a[0], a[2] / a[0]], z: [[0.0; 2]; 2] }
    }

    /// 2nd-order Butterworth (= scipy.signal.butter(2, fc, kind, fs)): the bilinear RBJ form with Q = 1/sqrt(2).
    fn butter2(highpass: bool, fc: f64, sr: f64) -> Self {
        let w0 = TAU * fc / sr;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
        let b = if highpass {
            [(1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0]
        } else {
            [(1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0]
        };
        Self::new(b, [1.0 + alpha, -2.0 * cw, 1.0 - alpha])
    }

    /// RBJ shelf with S = 1, as Python `_shelf`.
    fn shelf(low: bool, f0: f64, gain_db: f64, sr: f64) -> Self {
        let a_ = 10f64.powf(gain_db / 40.0);
        let w0 = TAU * f0 / sr;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / 2.0 * 2f64.sqrt();
        let sa = 2.0 * a_.sqrt() * alpha;
        let (b, a) = if low {
            (
                [
                    a_ * ((a_ + 1.0) - (a_ - 1.0) * cw + sa),
                    2.0 * a_ * ((a_ - 1.0) - (a_ + 1.0) * cw),
                    a_ * ((a_ + 1.0) - (a_ - 1.0) * cw - sa),
                ],
                [(a_ + 1.0) + (a_ - 1.0) * cw + sa, -2.0 * ((a_ - 1.0) + (a_ + 1.0) * cw), (a_ + 1.0) + (a_ - 1.0) * cw - sa],
            )
        } else {
            (
                [
                    a_ * ((a_ + 1.0) + (a_ - 1.0) * cw + sa),
                    -2.0 * a_ * ((a_ - 1.0) + (a_ + 1.0) * cw),
                    a_ * ((a_ + 1.0) + (a_ - 1.0) * cw - sa),
                ],
                [(a_ + 1.0) - (a_ - 1.0) * cw + sa, 2.0 * ((a_ - 1.0) - (a_ + 1.0) * cw), (a_ + 1.0) - (a_ - 1.0) * cw - sa],
            )
        };
        Self::new(b, a)
    }

    #[inline]
    fn process(&mut self, x: f64, ch: usize) -> f64 {
        let z = &mut self.z[ch];
        let y = self.b[0] * x + z[0];
        z[0] = self.b[1] * x - self.a[0] * y + z[1];
        z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// One-pole lowpass coefficient, as Python `_onepole`: y = (1-p) x + p y[-1].
fn onepole(fc: f64, sr: f64) -> f64 {
    (-TAU * fc / sr).exp()
}

/// Delay-time rounding shared with Python: nearest sample.
fn samples(seconds: f64, sr: f64) -> usize {
    (seconds * sr + 0.5) as usize
}

// ------------------------------------------------------------------ distortion oversampling

pub const OS_FACTOR: usize = 4;
pub const OS_TAPS: usize = 129;
pub const OS_LATENCY: usize = (OS_TAPS - 1) / OS_FACTOR;
const OS_CUTOFF: f64 = 0.11;
const OS_BETA: f64 = 6.0;
const OS_HIST: usize = OS_TAPS.div_ceil(OS_FACTOR); // input samples the upsampling filter needs

/// Modified Bessel function of the first kind, order 0 (power series).
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    let q = x * x / 4.0;
    loop {
        term *= q / (k * k);
        sum += term;
        if term < sum * 1e-17 {
            return sum;
        }
        k += 1.0;
    }
}

/// Kaiser-windowed sinc lowpass, normalized to unity DC gain. Same as Python `fx.oversampling_taps`.
pub fn oversampling_taps() -> [f64; OS_TAPS] {
    let m = (OS_TAPS - 1) as f64 / 2.0;
    let mut h = [0.0; OS_TAPS];
    let i0b = bessel_i0(OS_BETA);
    for (i, hi) in h.iter_mut().enumerate() {
        let k = i as f64 - m;
        let x = 2.0 * OS_CUTOFF * k;
        let sinc = if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) };
        let r = 2.0 * i as f64 / (OS_TAPS - 1) as f64 - 1.0;
        let w = bessel_i0(OS_BETA * (1.0 - r * r).max(0.0).sqrt()) / i0b;
        *hi = 2.0 * OS_CUTOFF * sinc * w;
    }
    let s: f64 = h.iter().sum();
    h.iter_mut().for_each(|v| *v /= s);
    h
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Soft,
    Hard,
    Fold,
    Bitcrush,
}

struct Distortion {
    shape: Shape,
    g: f64,
    q: f64,
    mix: f64,
    out_gain: f64,
    /// taps reversed and split per phase, so the filters are plain dot products over contiguous history
    phase_taps: [[f64; OS_HIST]; OS_FACTOR],
    h_rev: [f64; OS_TAPS],
    /// per channel: recent inputs and shaped 4x samples, each stored twice (mirrored rings: a window of the
    /// latest values is always one contiguous slice), and the dry delay
    hist: [[f64; 2 * OS_HIST]; 2],
    w: [[f64; 2 * OS_TAPS]; 2],
    dry: [[f64; OS_LATENCY]; 2],
    hi: usize,
    wi: usize,
    di: usize,
}

impl Distortion {
    #[inline]
    fn shape(&self, u: f64) -> f64 {
        match self.shape {
            Shape::Soft => (u * self.g).tanh(),
            Shape::Hard => (u * self.g).clamp(-1.0, 1.0),
            _ => (u * self.g * PI / 2.0).sin(),
        }
    }

    fn process(&mut self, x: [f64; 2]) -> [f64; 2] {
        if self.shape == Shape::Bitcrush {
            let mut out = [0.0; 2];
            for ch in 0..2 {
                let wet = ((x[ch] * self.g).clamp(-1.0, 1.0) * self.q).round_ties_even() / self.q;
                out[ch] = ((1.0 - self.mix) * x[ch] + self.mix * wet) * self.out_gain;
            }
            return out;
        }
        self.hi = (self.hi + 1) % OS_HIST;
        let mut out = [0.0; 2];
        for ch in 0..2 {
            let v = x[ch] * OS_FACTOR as f64;
            self.hist[ch][self.hi] = v;
            self.hist[ch][self.hi + OS_HIST] = v;
            // oldest..newest input window: x[n-OS_HIST+1] ..= x[n]
            let win = &self.hist[ch][self.hi + 1..self.hi + 1 + OS_HIST];
            let mut wet = 0.0;
            for r in 0..OS_FACTOR {
                // upsampled value at 4x index 4n + r = sum_k h[r + 4k] x[n - k]
                let u: f64 = self.phase_taps[r].iter().zip(win).map(|(a, b)| a * b).sum();
                let wpos = (self.wi + r) % OS_TAPS;
                let sv = self.shape(u);
                self.w[ch][wpos] = sv;
                self.w[ch][wpos + OS_TAPS] = sv;
                if r == 0 {
                    // decimated output at 4x index 4n = sum_j h[j] w[4n - j], over the window oldest..newest
                    let ww = &self.w[ch][wpos + 1..wpos + 1 + OS_TAPS];
                    wet = self.h_rev.iter().zip(ww).map(|(a, b)| a * b).sum();
                }
            }
            let dry = self.dry[ch][self.di];
            self.dry[ch][self.di] = x[ch];
            out[ch] = ((1.0 - self.mix) * dry + self.mix * wet) * self.out_gain;
        }
        self.wi = (self.wi + OS_FACTOR) % OS_TAPS;
        self.di = (self.di + 1) % OS_LATENCY;
        out
    }
}

// ------------------------------------------------------------------ EQ

struct Eq {
    stages: [Option<Biquad>; 4],
}

// ------------------------------------------------------------------ chorus

const CHORUS_MAX_MS: f64 = 62.0; // delay_ms <= 40 + depth_ms <= 20, plus margin

struct Chorus {
    rate: f64,
    depth_ms: f64,
    delay_ms: f64,
    voices: usize,
    mix: f64,
    buf: [Vec<f64>; 2],
}

impl Chorus {
    fn process(&mut self, x: [f64; 2], n: u64, sr: f64) -> [f64; 2] {
        let len = self.buf[0].len();
        let slot = (n % len as u64) as usize;
        let t = n as f64 / sr;
        let mut out = [0.0; 2];
        for ch in 0..2 {
            self.buf[ch][slot] = x[ch];
            let mut wet = 0.0;
            for v in 0..self.voices {
                let phase = v as f64 / self.voices as f64 + 0.25 * ch as f64;
                let d = (self.delay_ms + self.depth_ms * 0.5 * (1.0 + (TAU * (self.rate * t + phase)).sin())) * sr / 1000.0;
                let pos = n as f64 - d;
                if pos >= 0.0 {
                    // np.interp: fp[j] + (fp[j+1] - fp[j]) * frac
                    let i0 = pos.floor();
                    let fr = pos - i0;
                    let i0 = i0 as u64;
                    let a = self.buf[ch][(i0 % len as u64) as usize];
                    let b = self.buf[ch][((i0 + 1) % len as u64) as usize];
                    wet += a + (b - a) * fr;
                }
            }
            wet /= self.voices as f64;
            out[ch] = (1.0 - self.mix * 0.5) * x[ch] + self.mix * wet;
        }
        out
    }
}

// ------------------------------------------------------------------ delay

const DELAY_MAX_S: f64 = 2.0;

struct Delay {
    time_s: f64,
    sync_beats: Option<f64>,
    feedback: f64,
    ping_pong: bool,
    p: f64,
    mix: f64,
    lp: [f64; 2],
    buf: [Vec<f64>; 2],
}

impl Delay {
    fn process(&mut self, x: [f64; 2], n: u64, sr: f64, bpm: f64) -> [f64; 2] {
        let len = self.buf[0].len();
        let time = match self.sync_beats {
            Some(b) => (b * 60.0 / bpm).min(DELAY_MAX_S),
            None => self.time_s,
        };
        let d = samples(time, sr).clamp(1, len - 1);
        let slot = (n % len as u64) as usize;
        let w = [self.buf[0][slot], self.buf[1][slot]];
        for ch in 0..2 {
            self.lp[ch] = (1.0 - self.p) * w[ch] + self.p * self.lp[ch];
        }
        let inp = if self.ping_pong { [(x[0] + x[1]) / 2.0, 0.0] } else { x };
        let wslot = ((n + d as u64) % len as u64) as usize;
        for ch in 0..2 {
            let fb = self.feedback * if self.ping_pong { self.lp[1 - ch] } else { self.lp[ch] };
            self.buf[ch][wslot] = inp[ch] + fb;
        }
        [(1.0 - self.mix) * x[0] + self.mix * w[0], (1.0 - self.mix) * x[1] + self.mix * w[1]]
    }
}

// ------------------------------------------------------------------ reverb (FDN)

const FDN_MS: [f64; 16] = [23.1, 26.9, 29.7, 31.9, 37.1, 41.1, 43.7, 47.3, 53.0, 56.3, 59.9, 63.1, 67.7, 71.3, 73.1, 79.7];
const DIFF_MS: [f64; 4] = [4.8, 3.6, 12.7, 9.3];
const K: usize = 16;

/// Schroeder allpass y[n] = -g x[n] + x[n-D] + g y[n-D], stereo.
struct Allpass {
    d: usize,
    x: [Vec<f64>; 2],
    y: [Vec<f64>; 2],
    i: usize,
}

impl Allpass {
    fn new(d: usize) -> Self {
        Self { d, x: [vec![0.0; d], vec![0.0; d]], y: [vec![0.0; d], vec![0.0; d]], i: 0 }
    }

    #[inline]
    fn process(&mut self, s: [f64; 2]) -> [f64; 2] {
        let mut out = [0.0; 2];
        for ch in 0..2 {
            let xd = self.x[ch][self.i];
            let yd = self.y[ch][self.i];
            let y = -0.7 * s[ch] + xd + 0.7 * yd;
            self.x[ch][self.i] = s[ch];
            self.y[ch][self.i] = y;
            out[ch] = y;
        }
        self.i = (self.i + 1) % self.d;
        out
    }
}

/// Shimmer pitch shifter: two read heads crossfading across this window (as Python `SHIM_WINDOW_S`).
const SHIM_WINDOW_S: f64 = 0.08;
/// The shimmer feedback is lowpassed here first.
const SHIM_LP_HZ: f64 = 5000.0;
/// Shimmer feedback at shimmer 1 = SHIM_K x mean line length / decay (Python `SHIM_K`).
const SHIM_K: f64 = 7.0;

struct Reverb {
    /// shimmer amount (modulatable), pitch ratio, window and shortest line (samples), mean line length (s), decay (s)
    shim: f64,
    shim_ratio: f64,
    shim_w: f64,
    shim_d0: f64,
    shim_lm: f64,
    shim_decay: f64,
    /// lowpass of the wet output, and its ring (indexed by absolute sample)
    shim_p: f64,
    shim_z: [f64; 2],
    shim_buf: [Vec<f64>; 2],
    pre: usize,
    pre_buf: [Vec<f64>; 2],
    diff: Vec<Allpass>,
    lengths: [f64; K],
    g: [f64; K],
    depth: f64,
    rates: [f64; K],
    phases: [f64; K],
    /// line inputs s_i at (L + time), in rings of `ring` samples
    lines: Vec<f64>,
    big_l: u64,
    ring: usize,
    z: [f64; K],
    p: f64,
    width: f64,
    mix: f64,
}

impl Reverb {
    fn process(&mut self, x: [f64; 2], n: u64, sr: f64) -> [f64; 2] {
        // predelay
        let mut src = x;
        if self.pre > 0 {
            let slot = (n % self.pre as u64) as usize;
            for ch in 0..2 {
                src[ch] = self.pre_buf[ch][slot];
                self.pre_buf[ch][slot] = x[ch];
            }
        }
        for ap in self.diff.iter_mut() {
            src = ap.process(src);
        }
        let inj_scale = 1.0 / (K as f64 / 2.0).sqrt();
        // shimmer: the lowpassed wet output, read back through two crossfading pitch-shifting heads (at least the
        // shortest line ago, as Python's blocks); written every sample so a shimmer that rises later has history
        let mut shim = [0.0; 2];
        let ring = self.shim_buf[0].len() as i64;
        if self.shim > 0.0 {
            let fb = self.shim * SHIM_K * self.shim_lm / self.shim_decay;
            let rate = (self.shim_ratio - 1.0).abs() / self.shim_w;
            let ph = (n as f64 * rate).rem_euclid(1.0);
            for j in [0.0, 0.5] {
                let f = (ph + j).rem_euclid(1.0);
                let dl = self.shim_d0 + self.shim_w * if self.shim_ratio > 1.0 { 1.0 - f } else { f };
                let g = (PI * f).sin().powi(2);
                let pos = n as f64 - dl;
                let i0 = pos.floor();
                let fr = pos - i0;
                let i0 = i0 as i64;
                for ch in 0..2 {
                    let at = |i: i64| if i >= 0 { self.shim_buf[ch][i.rem_euclid(ring) as usize] } else { 0.0 };
                    shim[ch] += g * (at(i0) * (1.0 - fr) + at(i0 + 1) * fr);
                }
            }
            shim = [shim[0] * fb, shim[1] * fb];
        }
        let t = n as f64 / sr;
        let idx = self.big_l + n;
        let mut y = [0.0; K];
        for i in 0..K {
            let m = self.depth * 0.5 * (1.0 + (TAU * (self.rates[i] * t + self.phases[i])).sin());
            let pos = idx as f64 - self.lengths[i] - m;
            let i0 = pos as u64;
            let fr = pos - i0 as f64;
            let base = i * self.ring;
            let a = self.lines[base + (i0 % self.ring as u64) as usize];
            let b = self.lines[base + ((i0 + 1) % self.ring as u64) as usize];
            y[i] = a * (1.0 - fr) + b * fr;
        }
        // damping, gain, Hadamard mix (fast Walsh-Hadamard transform, Sylvester order, / sqrt(16))
        let mut v = [0.0; K];
        for i in 0..K {
            self.z[i] = (1.0 - self.p) * y[i] + self.p * self.z[i];
            v[i] = self.g[i] * self.z[i];
        }
        let mut h = 1;
        while h < K {
            for i in (0..K).step_by(h * 2) {
                for j in i..i + h {
                    let (a, b) = (v[j], v[j + h]);
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
            }
            h *= 2;
        }
        let slot = (idx % self.ring as u64) as usize;
        for i in 0..K {
            let inj = if i < K / 2 { src[0] * inj_scale + shim[0] } else { src[1] * inj_scale + shim[1] };
            self.lines[i * self.ring + slot] = inj + v[i] / 4.0;
        }
        // stereo taps: signs_l = +-+-..., signs_r = ++--...
        let (mut wl, mut wr) = (0.0, 0.0);
        for (i, yi) in y.iter().enumerate() {
            wl += if i % 2 == 0 { *yi } else { -*yi };
            wr += if i % 4 < 2 { *yi } else { -*yi };
        }
        wl /= 4.0;
        wr /= 4.0;
        let mid = (wl + wr) / 2.0;
        let side = (wl - wr) / 2.0 * self.width;
        let wet = [(mid + side) * 0.9, (mid - side) * 0.9];
        let slot = (n as i64).rem_euclid(ring) as usize;
        for ch in 0..2 {
            self.shim_z[ch] = (1.0 - self.shim_p) * wet[ch] + self.shim_p * self.shim_z[ch];
            self.shim_buf[ch][slot] = self.shim_z[ch];
        }
        [(1.0 - self.mix) * x[0] + self.mix * wet[0], (1.0 - self.mix) * x[1] + self.mix * wet[1]]
    }
}

// ------------------------------------------------------------------ phaser, flanger

const PHASER_MAX_STAGES: usize = 12;
const FLANGER_MAX_MS: f64 = 22.0; // delay_ms <= 10 + depth_ms <= 10, plus margin

fn sweep_rate(rate: f64, sync_beats: Option<f64>, bpm: f64) -> f64 {
    sync_beats.map_or(rate, |b| bpm / (b * 60.0))
}

struct Phaser {
    rate: f64,
    sync_beats: Option<f64>,
    stages: usize,
    center: f64,
    depth: f64,
    feedback: f64,
    mix: f64,
    zx: [[f64; PHASER_MAX_STAGES]; 2],
    zy: [[f64; PHASER_MAX_STAGES]; 2],
    last: [f64; 2],
}

impl Phaser {
    fn process(&mut self, x: [f64; 2], n: u64, sr: f64, bpm: f64) -> [f64; 2] {
        let t = n as f64 / sr;
        let rate = sweep_rate(self.rate, self.sync_beats, bpm);
        let mut out = [0.0; 2];
        for ch in 0..2 {
            let fc = (self.center * 2f64.powf(2.0 * self.depth * (TAU * (rate * t + 0.25 * ch as f64)).sin())).min(0.45 * sr);
            let k = (std::f64::consts::PI * fc / sr).tan();
            let a = (k - 1.0) / (k + 1.0);
            let mut u = x[ch] + self.feedback * self.last[ch];
            for s in 0..self.stages {
                let y = a * u + self.zx[ch][s] - a * self.zy[ch][s];
                self.zx[ch][s] = u;
                self.zy[ch][s] = y;
                u = y;
            }
            self.last[ch] = u;
            out[ch] = x[ch] * (1.0 - self.mix / 2.0) + u * (self.mix / 2.0);
        }
        out
    }
}

struct Flanger {
    rate: f64,
    sync_beats: Option<f64>,
    delay_ms: f64,
    depth_ms: f64,
    feedback: f64,
    mix: f64,
    buf: [Vec<f64>; 2],
}

impl Flanger {
    fn process(&mut self, x: [f64; 2], n: u64, sr: f64, bpm: f64) -> [f64; 2] {
        let len = self.buf[0].len() as u64;
        let t = n as f64 / sr;
        let rate = sweep_rate(self.rate, self.sync_beats, bpm);
        let mut out = [0.0; 2];
        for ch in 0..2 {
            let d = (self.delay_ms + self.depth_ms * 0.5 * (1.0 + (TAU * (rate * t + 0.25 * ch as f64)).sin())) * sr / 1000.0;
            let p = n as f64 - d;
            let j = p.floor();
            let fr = p - j;
            let get = |i: f64| if i >= 0.0 { self.buf[ch][(i as u64 % len) as usize] } else { 0.0 };
            let (a, b) = (get(j), get(j + 1.0));
            let y = a + (b - a) * fr;
            self.buf[ch][(n % len) as usize] = x[ch] + self.feedback * y;
            out[ch] = x[ch] * (1.0 - self.mix / 2.0) + y * (self.mix / 2.0);
        }
        out
    }
}

// ------------------------------------------------------------------ dynamics, width

struct Compressor {
    att: f64,
    rel: f64,
    slope: f64,
    threshold: f64,
    knee: f64,
    makeup: f64,
    mix: f64,
    g: f64,
    /// key from the sidechain input's peak instead of the signal's own
    sidechain: bool,
}

impl Compressor {
    fn process(&mut self, x: [f64; 2], key: f64) -> [f64; 2] {
        let peak = if self.sidechain { key } else { x[0].abs().max(x[1].abs()) };
        let over = 20.0 * peak.max(1e-9).log10() - self.threshold;
        let gr = if 2.0 * over < -self.knee {
            0.0
        } else if self.knee > 0.0 && 2.0 * over.abs() <= self.knee {
            self.slope * (over + self.knee / 2.0).powi(2) / (2.0 * self.knee)
        } else {
            self.slope * over
        };
        self.g = if gr < self.g { self.att * self.g + (1.0 - self.att) * gr } else { self.rel * self.g + (1.0 - self.rel) * gr };
        let gain = 10f64.powf((self.g + self.makeup) / 20.0);
        [x[0] * (1.0 - self.mix) + x[0] * gain * self.mix, x[1] * (1.0 - self.mix) + x[1] * gain * self.mix]
    }
}

struct Widener {
    width: f64,
    /// one-pole lowpass coefficient for the side signal's low end (None = full-range side)
    p: Option<f64>,
    lp: f64,
}

impl Widener {
    fn process(&mut self, x: [f64; 2]) -> [f64; 2] {
        let mid = (x[0] + x[1]) / 2.0;
        let mut side = (x[0] - x[1]) / 2.0;
        if let Some(p) = self.p {
            self.lp = (1.0 - p) * side + p * self.lp;
            side -= self.lp;
        }
        side *= self.width;
        [mid + side, mid - side]
    }
}

// ------------------------------------------------------------------ chain

enum Kind {
    Eq(Eq),
    Distortion(Box<Distortion>),
    Chorus(Chorus),
    Delay(Delay),
    Reverb(Box<Reverb>),
    Phaser(Box<Phaser>),
    Flanger(Flanger),
    Compressor(Compressor),
    Widener(Widener),
}

/// Effect parameters macros can move (Python `FX_TARGETS`): index into `Fx::modulate`'s deltas.
pub const FX_MIX: usize = 0;
pub const FX_DRIVE: usize = 1;
pub const FX_FEEDBACK: usize = 2;
pub const FX_DECAY: usize = 3;
pub const FX_OUTPUT: usize = 4;
pub const FX_WIDTH: usize = 5;
pub const FX_THRESHOLD: usize = 6;
pub const FX_SHIMMER: usize = 7;
pub const N_FX_PARAMS: usize = 8;

/// Parse an fx target parameter ("mix", "drive", ...) for an effect type; None if that effect doesn't have it.
pub fn fx_param(e: &Effect, param: &str) -> Option<usize> {
    let ok = match (param, e) {
        ("mix", Effect::Eq { .. } | Effect::Widener { .. }) => false,
        ("mix", _) => true,
        ("drive", Effect::Distortion { .. }) => true,
        ("feedback", Effect::Delay { .. } | Effect::Phaser { .. } | Effect::Flanger { .. }) => true,
        ("width", Effect::Widener { .. }) => true,
        ("threshold", Effect::Compressor { .. }) => true,
        ("decay" | "shimmer", Effect::Reverb { .. }) => true,
        ("output", Effect::Distortion { .. }) => true,
        _ => false,
    };
    ok.then(|| match param {
        "mix" => FX_MIX,
        "drive" => FX_DRIVE,
        "feedback" => FX_FEEDBACK,
        "output" => FX_OUTPUT,
        "width" => FX_WIDTH,
        "threshold" => FX_THRESHOLD,
        "shimmer" => FX_SHIMMER,
        _ => FX_DECAY,
    })
}

/// One effect with its state. Built off the audio thread.
pub struct Fx {
    kind: Kind,
    /// unmodulated mix, drive_db, feedback, decay_s (as in the patch)
    base: [f64; N_FX_PARAMS],
}

impl Fx {
    pub fn new(e: &Effect, sr: f64) -> Self {
        let mut base = [0.0; N_FX_PARAMS];
        match e {
            Effect::Eq { .. } => {}
            Effect::Distortion { drive_db, mix, output_db, .. } => {
                (base[FX_MIX], base[FX_DRIVE], base[FX_OUTPUT]) = (*mix as f64, *drive_db as f64, *output_db as f64)
            }
            Effect::Chorus { mix, .. } => base[FX_MIX] = *mix as f64,
            Effect::Delay { feedback, mix, .. } | Effect::Phaser { feedback, mix, .. } | Effect::Flanger { feedback, mix, .. } => {
                (base[FX_MIX], base[FX_FEEDBACK]) = (*mix as f64, *feedback as f64)
            }
            Effect::Reverb { decay_s, mix, shimmer, .. } => {
                (base[FX_MIX], base[FX_DECAY], base[FX_SHIMMER]) = (*mix as f64, *decay_s as f64, *shimmer as f64)
            }
            Effect::Compressor { threshold_db, mix, .. } => (base[FX_MIX], base[FX_THRESHOLD]) = (*mix as f64, *threshold_db as f64),
            Effect::Widener { width, .. } => base[FX_WIDTH] = *width as f64,
        }
        let kind = match e {
            Effect::Eq { low_cut_hz, high_cut_hz, low_shelf_db, high_shelf_db } => {
                let mut stages = [None; 4];
                if *low_cut_hz > 20.0 {
                    stages[0] = Some(Biquad::butter2(true, *low_cut_hz as f64, sr));
                }
                if *high_cut_hz < 20000.0 {
                    stages[1] = Some(Biquad::butter2(false, (*high_cut_hz as f64).min(0.45 * sr), sr));
                }
                if *low_shelf_db != 0.0 {
                    stages[2] = Some(Biquad::shelf(true, 200.0, *low_shelf_db as f64, sr));
                }
                if *high_shelf_db != 0.0 {
                    stages[3] = Some(Biquad::shelf(false, 5000.0, *high_shelf_db as f64, sr));
                }
                Kind::Eq(Eq { stages })
            }
            Effect::Distortion { mode, drive_db, bits, mix, output_db } => Kind::Distortion(Box::new(Distortion {
                shape: match mode.as_str() {
                    "hard" => Shape::Hard,
                    "fold" => Shape::Fold,
                    "bitcrush" => Shape::Bitcrush,
                    _ => Shape::Soft,
                },
                g: 10f64.powf(*drive_db as f64 / 20.0),
                q: 2f64.powi(*bits as i32 - 1),
                mix: *mix as f64,
                out_gain: 10f64.powf(*output_db as f64 / 20.0),
                phase_taps: {
                    let h = oversampling_taps();
                    std::array::from_fn(|r| {
                        // window index i holds x[n - (OS_HIST - 1 - i)]: tap h[r + 4k] with k = OS_HIST - 1 - i
                        std::array::from_fn(|i| h.get(r + OS_FACTOR * (OS_HIST - 1 - i)).copied().unwrap_or(0.0))
                    })
                },
                h_rev: {
                    let h = oversampling_taps();
                    std::array::from_fn(|i| h[OS_TAPS - 1 - i])
                },
                hist: [[0.0; 2 * OS_HIST]; 2],
                w: [[0.0; 2 * OS_TAPS]; 2],
                dry: [[0.0; OS_LATENCY]; 2],
                hi: 0,
                wi: 0,
                di: 0,
            })),
            Effect::Chorus { rate_hz, depth_ms, delay_ms, voices, mix } => {
                let len = (CHORUS_MAX_MS / 1000.0 * sr) as usize + 4;
                Kind::Chorus(Chorus {
                    rate: *rate_hz as f64,
                    depth_ms: *depth_ms as f64,
                    delay_ms: *delay_ms as f64,
                    voices: (*voices as usize).clamp(1, 4),
                    mix: *mix as f64,
                    buf: [vec![0.0; len], vec![0.0; len]],
                })
            }
            Effect::Delay { time_s, sync, feedback, ping_pong, tone_hz, mix } => {
                let len = (DELAY_MAX_S * sr) as usize + 4;
                Kind::Delay(Delay {
                    time_s: *time_s as f64,
                    sync_beats: sync.as_deref().and_then(crate::engine::sync_beats),
                    feedback: *feedback as f64,
                    ping_pong: *ping_pong,
                    p: onepole(*tone_hz as f64, sr),
                    mix: *mix as f64,
                    lp: [0.0; 2],
                    buf: [vec![0.0; len], vec![0.0; len]],
                })
            }
            Effect::Reverb { decay_s, size, predelay_ms, damping_hz, width, mix, shimmer, shimmer_semitones } => {
                let pre = samples(*predelay_ms as f64 / 1000.0, sr);
                let scale = 0.35 + 1.1 * *size as f64;
                let lengths: [f64; K] = std::array::from_fn(|i| (FDN_MS[i] * scale * sr / 1000.0).round());
                let depth = (0.0012 * sr) as usize;
                let max_len = lengths.iter().cloned().fold(0.0, f64::max) as usize;
                let big_l = max_len + depth + 2;
                let ring = big_l + 4;
                let w = SHIM_WINDOW_S * sr;
                let d0 = lengths.iter().cloned().fold(f64::MAX, f64::min);
                let lm = lengths.iter().sum::<f64>() / K as f64 / sr;
                let shim_ring = (d0 + w) as usize + 4;
                Kind::Reverb(Box::new(Reverb {
                    shim: *shimmer as f64,
                    shim_ratio: 2f64.powf(*shimmer_semitones as f64 / 12.0),
                    shim_w: w,
                    shim_d0: d0,
                    shim_lm: lm,
                    shim_decay: *decay_s as f64,
                    shim_p: onepole(SHIM_LP_HZ, sr),
                    shim_z: [0.0; 2],
                    shim_buf: [vec![0.0; shim_ring], vec![0.0; shim_ring]],
                    pre,
                    pre_buf: [vec![0.0; pre], vec![0.0; pre]],
                    diff: DIFF_MS.iter().map(|ms| Allpass::new(((ms * sr / 1000.0) as usize).max(1))).collect(),
                    lengths,
                    g: std::array::from_fn(|i| 10f64.powf(-3.0 * lengths[i] / (sr * *decay_s as f64))),
                    depth: depth as f64,
                    rates: std::array::from_fn(|i| 0.31 + i as f64 * ((1.13 - 0.31) / (K - 1) as f64)),
                    phases: std::array::from_fn(|i| i as f64 * 0.618),
                    lines: vec![0.0; K * ring],
                    big_l: big_l as u64,
                    ring,
                    z: [0.0; K],
                    p: onepole(*damping_hz as f64, sr),
                    width: *width as f64,
                    mix: *mix as f64,
                }))
            }
            Effect::Phaser { rate_hz, sync, stages, center_hz, depth, feedback, mix } => Kind::Phaser(Box::new(Phaser {
                rate: *rate_hz as f64,
                sync_beats: sync.as_deref().and_then(crate::engine::sync_beats),
                stages: (*stages as usize).clamp(1, PHASER_MAX_STAGES),
                center: *center_hz as f64,
                depth: *depth as f64,
                feedback: *feedback as f64,
                mix: *mix as f64,
                zx: [[0.0; PHASER_MAX_STAGES]; 2],
                zy: [[0.0; PHASER_MAX_STAGES]; 2],
                last: [0.0; 2],
            })),
            Effect::Flanger { rate_hz, sync, delay_ms, depth_ms, feedback, mix } => {
                let len = (FLANGER_MAX_MS / 1000.0 * sr) as usize + 4;
                Kind::Flanger(Flanger {
                    rate: *rate_hz as f64,
                    sync_beats: sync.as_deref().and_then(crate::engine::sync_beats),
                    delay_ms: (*delay_ms as f64).clamp(0.5, 10.0),
                    depth_ms: (*depth_ms as f64).clamp(0.0, 10.0),
                    feedback: *feedback as f64,
                    mix: *mix as f64,
                    buf: [vec![0.0; len], vec![0.0; len]],
                })
            }
            Effect::Compressor { mode, threshold_db, ratio, attack_ms, release_ms, knee_db, makeup_db, mix, sidechain } => {
                Kind::Compressor(Compressor {
                    att: (-1.0 / (*attack_ms as f64 / 1000.0 * sr)).exp(),
                    rel: (-1.0 / (*release_ms as f64 / 1000.0 * sr)).exp(),
                    slope: if mode == "limiter" { -1.0 } else { 1.0 / (*ratio as f64).max(1.0) - 1.0 },
                    threshold: *threshold_db as f64,
                    knee: *knee_db as f64,
                    makeup: *makeup_db as f64,
                    mix: *mix as f64,
                    g: 0.0,
                    sidechain: *sidechain,
                })
            }
            Effect::Widener { width, mono_below_hz } => Kind::Widener(Widener {
                width: *width as f64,
                p: (*mono_below_hz > 0.0).then(|| onepole(*mono_below_hz as f64, sr)),
                lp: 0.0,
            }),
        };
        Self { kind, base }
    }

    /// Apply macro modulation: `d` = offsets to the patch's mix, drive_db, feedback, decay_s, output_db (clamped to their
    /// ranges, as Python `Patch.effective_fx`). No allocation.
    pub fn modulate(&mut self, d: [f64; N_FX_PARAMS], sr: f64) {
        let b = self.base;
        let mix = (b[FX_MIX] + d[FX_MIX]).clamp(0.0, 1.0);
        match &mut self.kind {
            Kind::Eq(_) => {}
            Kind::Distortion(x) => {
                x.mix = mix;
                x.g = 10f64.powf((b[FX_DRIVE] + d[FX_DRIVE]).clamp(0.0, 48.0) / 20.0);
                x.out_gain = 10f64.powf((b[FX_OUTPUT] + d[FX_OUTPUT]).clamp(-24.0, 12.0) / 20.0);
            }
            Kind::Chorus(c) => c.mix = mix,
            Kind::Delay(x) => {
                x.mix = mix;
                x.feedback = (b[FX_FEEDBACK] + d[FX_FEEDBACK]).clamp(0.0, 0.95);
            }
            Kind::Phaser(x) => {
                x.mix = mix;
                x.feedback = (b[FX_FEEDBACK] + d[FX_FEEDBACK]).clamp(-0.9, 0.9);
            }
            Kind::Flanger(x) => {
                x.mix = mix;
                x.feedback = (b[FX_FEEDBACK] + d[FX_FEEDBACK]).clamp(-0.95, 0.95);
            }
            Kind::Compressor(x) => {
                x.mix = mix;
                x.threshold = (b[FX_THRESHOLD] + d[FX_THRESHOLD]).clamp(-60.0, 0.0);
            }
            Kind::Widener(x) => x.width = (b[FX_WIDTH] + d[FX_WIDTH]).clamp(0.0, 2.0),
            Kind::Reverb(r) => {
                r.mix = mix;
                let decay = (b[FX_DECAY] + d[FX_DECAY]).clamp(0.2, 30.0);
                let len = r.lengths;
                r.g = std::array::from_fn(|i| 10f64.powf(-3.0 * len[i] / (sr * decay)));
                r.shim_decay = decay;
                r.shim = (b[FX_SHIMMER] + d[FX_SHIMMER]).clamp(0.0, 1.0);
            }
        }
    }

    /// One stereo sample. `n` = absolute sample clock (modulation phase), `bpm` for synced delays.
    #[inline]
    pub fn process(&mut self, x: [f64; 2], n: u64, sr: f64, bpm: f64, key: f64) -> [f64; 2] {
        match &mut self.kind {
            Kind::Eq(e) => {
                let mut s = x;
                for st in e.stages.iter_mut().flatten() {
                    s = [st.process(s[0], 0), st.process(s[1], 1)];
                }
                s
            }
            Kind::Distortion(d) => d.process(x),
            Kind::Chorus(c) => c.process(x, n, sr),
            Kind::Delay(d) => d.process(x, n, sr, bpm),
            Kind::Reverb(r) => r.process(x, n, sr),
            Kind::Phaser(p) => p.process(x, n, sr, bpm),
            Kind::Flanger(f) => f.process(x, n, sr, bpm),
            Kind::Compressor(c) => c.process(x, key),
            Kind::Widener(w) => w.process(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taps_match_python() {
        // values printed by mcpsynth.fx.oversampling_taps()
        let h = oversampling_taps();
        for (got, want) in [(h[0], 1.83999616e-05), (h[1], -4.15754443e-05), (h[2], -1.13004258e-04), (h[64], 0.22004063863353965)] {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
    }
}
