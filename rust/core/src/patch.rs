//! Serde mirror of `mcpsynth/schema.py` (schema "mcpsynth/0.1").
//!
//! Python is the validator; this side accepts anything that parses, fills in the same defaults,
//! and ignores unknown fields, so newer patches still load.

use serde::{Deserialize, Serialize};

fn d<T: From<f64>>(v: f64) -> T {
    T::from(v)
}

macro_rules! default_fn {
    ($name:ident, $ty:ty, $val:expr) => {
        fn $name() -> $ty {
            $val
        }
    };
}

default_fn!(m6, f64, -6.0);
default_fn!(m18, f64, -18.0);
default_fn!(t, bool, true);
default_fn!(one, f64, 1.0);
default_fn!(half, f64, 0.5);
default_fn!(two, f64, 2.0);
default_fn!(ten, f64, 10.0);
default_fn!(one_u, u32, 1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Envelope {
    #[serde(default = "env_a")]
    pub attack_s: f64,
    #[serde(default = "env_d")]
    pub decay_s: f64,
    #[serde(default = "env_s")]
    pub sustain: f64,
    #[serde(default = "env_d")]
    pub release_s: f64,
    #[serde(default)]
    pub delay_s: f64,
    #[serde(default)]
    pub hold_s: f64,
    /// 0 = linear attack, +1 = fast start, -1 = slow start
    #[serde(default)]
    pub attack_curve: f64,
    /// repeat attack-hold-decay while the key is held
    #[serde(default, rename = "loop")]
    pub looping: bool,
}
default_fn!(env_a, f64, 0.005);
default_fn!(env_d, f64, 0.3);
default_fn!(env_s, f64, 0.8);

impl Default for Envelope {
    fn default() -> Self {
        Self { attack_s: 0.005, decay_s: 0.3, sustain: 0.8, release_s: 0.3, delay_s: 0.0, hold_s: 0.0, attack_curve: 0.0, looping: false }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Unison {
    #[serde(default = "one_u")]
    pub voices: u32,
    #[serde(default = "ten")]
    pub detune_cents: f64,
    #[serde(default = "half")]
    pub spread: f64,
}

impl Default for Unison {
    fn default() -> Self {
        Self { voices: 1, detune_cents: 10.0, spread: 0.5 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OscCommon {
    #[serde(default = "m6")]
    pub level_db: f64,
    #[serde(default)]
    pub semitones: f64,
    #[serde(default)]
    pub cents: f64,
    #[serde(default)]
    pub pan: f64,
    #[serde(default)]
    pub unison: Unison,
    #[serde(default = "t")]
    pub random_phase: bool,
    #[serde(default)]
    pub fixed_hz: Option<f64>,
    #[serde(default)]
    pub amp_env: Option<Envelope>,
    /// false = only modulates other oscillators
    #[serde(default = "t")]
    pub audible: bool,
    /// cross FM / ring mod / hard sync source: an earlier oscillator, numbered from 1
    #[serde(default)]
    pub fm_from: Option<usize>,
    #[serde(default = "one")]
    pub fm_amount: f64,
    #[serde(default)]
    pub ring_with: Option<usize>,
    #[serde(default = "one")]
    pub ring_amount: f64,
    #[serde(default)]
    pub sync_to: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Oscillator {
    Va {
        #[serde(flatten)]
        common: OscCommon,
        #[serde(default = "saw")]
        wave: String,
        #[serde(default = "half")]
        pulse_width: f64,
    },
    Wavetable {
        #[serde(flatten)]
        common: OscCommon,
        #[serde(default = "basic")]
        table: String,
        #[serde(default)]
        position: f64,
    },
    Fm {
        #[serde(flatten)]
        common: OscCommon,
        #[serde(default = "one")]
        carrier_ratio: f64,
        #[serde(default = "two")]
        mod_ratio: f64,
        #[serde(default)]
        mod_fixed_hz: f64,
        #[serde(default = "one")]
        index: f64,
        #[serde(default)]
        feedback: f64,
    },
    /// Physical model (Python `PhysicalOsc`): an exciter sets a waveguide string or a bank of modes ringing.
    Physical {
        #[serde(flatten)]
        common: OscCommon,
        #[serde(default)]
        model: PhysModel,
        #[serde(default)]
        exciter: PhysExciter,
        #[serde(default)]
        material: Material,
        #[serde(default = "two_64")]
        decay_s: f64,
        #[serde(default = "f06_64")]
        brightness: f64,
        #[serde(default = "f02_64")]
        position: f64,
        #[serde(default = "f06_64")]
        hardness: f64,
        #[serde(default)]
        body: Body,
        #[serde(default = "one_64")]
        body_size: f64,
        #[serde(default = "f08_64")]
        body_mix: f64,
        #[serde(default = "f02_64")]
        breath_noise: f64,
        #[serde(default)]
        bow_noise: f64,
        #[serde(default)]
        stiffness: f64,
        #[serde(default = "one_i64")]
        strings: i64,
        #[serde(default = "one_64")]
        string_detune_cents: f64,
        /// hammer: soundboard modes rung by the blow (Python `thump`)
        #[serde(default)]
        thump: f64,
        /// tubes: how far the breath has built up behind the tongue at the key-down; bows: the share of its steady motion
        /// the string starts with, times the velocity (Python `tongue`)
        #[serde(default)]
        tongue: f64,
        /// hammer, friction and tubes: per-key partial levels (Python `excitation`): a hammer's blow, a bowed string's sound
        #[serde(default)]
        excitation: Option<Vec<ExcitationKey>>,
        /// tuning hook for fitting scripts: overrides the hammer's built-in constants (the Python schema rejects
        /// it, so presets never carry it)
        #[serde(default)]
        tune: Option<HammerTune>,
    },
    /// Granular (Python `GranularOsc`): a cloud of wavetable grains.
    Granular {
        #[serde(flatten)]
        common: OscCommon,
        #[serde(default = "basic")]
        table: String,
        /// grains from this sample in the store instead of the table
        #[serde(default)]
        sample: Option<String>,
        /// grains from another patch, recorded when this one compiles
        #[serde(default)]
        source: Option<Box<GrainSource>>,
        #[serde(default = "f60_64")]
        sample_root: f64,
        /// grains from the Sidechain input: the last input_seconds of it (position = how far back)
        #[serde(default)]
        live_input: bool,
        #[serde(default = "g_input_s")]
        input_seconds: f64,
        /// offline renders feed this sample in as the input
        #[serde(default)]
        input_preview: Option<String>,
        #[serde(default)]
        freeze: f64,
        #[serde(default)]
        position: f64,
        #[serde(default = "g_density")]
        density_hz: f64,
        #[serde(default = "g_grain")]
        grain_ms: f64,
        #[serde(default = "half_64")]
        jitter: f64,
        #[serde(default)]
        pitch_spread: f64,
        #[serde(default)]
        pitch_snap: GrainSnap,
        #[serde(default = "f01_64")]
        position_spread: f64,
        #[serde(default = "half_64")]
        pan_spread: f64,
        #[serde(default)]
        shape: f64,
    },
    Sampler {
        #[serde(flatten)]
        common: OscCommon,
        /// an imported zone map in the sample store, or zones listed here
        #[serde(default)]
        instrument: Option<String>,
        #[serde(default)]
        zones: Option<Vec<SampleZoneDef>>,
        /// where the instrument's pack comes from (the agent's fetch_samples rebuilds it; the plugin only reads it
        /// to say so)
        #[serde(default)]
        source: Option<serde_json::Value>,
    },
    Noise {
        #[serde(default = "white")]
        color: String,
        #[serde(default = "m18")]
        level_db: f64,
        #[serde(default)]
        pan: f64,
        #[serde(default = "t")]
        stereo: bool,
        #[serde(default)]
        amp_env: Option<Envelope>,
    },
}
default_fn!(saw, String, "saw".into());
default_fn!(basic, String, "basic".into());
default_fn!(white, String, "white".into());
default_fn!(two_64, f64, 2.0);
default_fn!(f06_64, f64, 0.6);
default_fn!(f02_64, f64, 0.2);
default_fn!(f12_64, f64, 12.0);
default_fn!(one_i64, i64, 1);
default_fn!(one_64, f64, 1.0);
default_fn!(f08_64, f64, 0.8);
default_fn!(g_density, f64, 20.0);
default_fn!(g_input_s, f64, 4.0);
default_fn!(g_grain, f64, 80.0);
default_fn!(half_64, f64, 0.5);
default_fn!(f01_64, f64, 0.1);

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GrainSnap {
    #[default]
    None,
    Semitone,
    Octave,
    Fifth,
}

// Physical-model choices are enums, not strings: a value from a newer McpSynth fails to parse ("needs a newer
// McpSynth") instead of quietly playing as the default.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PhysModel {
    #[default]
    String,
    Modal,
    Tube,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PhysExciter {
    #[default]
    Pluck,
    Strike,
    Bow,
    Friction,
    Hammer,
    Reed,
    Jet,
    Lips,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Material {
    #[default]
    Marimba,
    Vibraphone,
    Bar,
    Bell,
    Glass,
    Membrane,
    Plate,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Body {
    #[default]
    None,
    Guitar,
    Violin,
    Cello,
    Zither,
    Box,
    Soundboard,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Filter {
    #[serde(rename = "type", default = "lowpass")]
    pub kind: String,
    #[serde(default = "slope24")]
    pub slope_db: u32,
    #[serde(default = "cut2000")]
    pub cutoff_hz: f64,
    #[serde(default = "res01")]
    pub resonance: f64,
    #[serde(default)]
    pub drive_db: f64,
    #[serde(default)]
    pub key_track: f64,
    /// formant only: A (0) .. U (1)
    #[serde(default)]
    pub vowel: f64,
    /// ladder/comb: oscillator (from 1) moving the cutoff at audio rate
    #[serde(default)]
    pub fm_from: Option<usize>,
    #[serde(default = "one")]
    pub fm_amount: f64,
}
default_fn!(lowpass, String, "lowpass".into());
default_fn!(series, String, "series".into());
default_fn!(slope24, u32, 24);
default_fn!(cut2000, f64, 2000.0);
default_fn!(res01, f64, 0.1);

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Envelopes {
    #[serde(default)]
    pub amp: Envelope,
    #[serde(default)]
    pub env1: Option<Envelope>,
    #[serde(default)]
    pub env2: Option<Envelope>,
}

/// A knob in the plugin; modulation source `macroN`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Macro {
    pub name: String,
    /// knob position when the preset loads, 0..1
    #[serde(default = "half")]
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lfo {
    #[serde(default = "sine")]
    pub shape: String,
    #[serde(default = "one")]
    pub rate_hz: f64,
    #[serde(default)]
    pub phase: f64,
    #[serde(default)]
    pub fade_in_s: f64,
    #[serde(default)]
    pub retrigger: bool,
    #[serde(default)]
    pub sync: Option<String>,
}
default_fn!(sine, String, "sine".into());

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mod {
    pub source: String,
    pub target: String,
    pub amount: f64,
    /// round the route's contribution to whole target units
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub quantize: bool,
    /// optional second source scaling the route: amount x source x via
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    /// reshape the source first: points (x, y), straight lines between, flat beyond the ends
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curve: Option<Vec<(f64, f64)>>,
}

impl Mod {
    /// Largest |via| (key spans about +-5 octaves from C4), times the curve's largest |y|: pitch headroom for
    /// wavetables. Python: same name.
    pub fn headroom_scale(&self) -> f64 {
        let v = if self.via.as_deref() == Some("key") { 6.0 } else { 1.0 };
        match &self.curve {
            Some(c) if !c.is_empty() => v * c.iter().fold(0.0f64, |m, p| m.max(p.1.abs())),
            _ => v,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Effect {
    Eq {
        #[serde(default = "f20")]
        low_cut_hz: f64,
        #[serde(default = "f20k")]
        high_cut_hz: f64,
        #[serde(default)]
        low_shelf_db: f64,
        #[serde(default)]
        high_shelf_db: f64,
    },
    Distortion {
        #[serde(default = "soft")]
        mode: String,
        #[serde(default = "f12")]
        drive_db: f64,
        #[serde(default = "bits8")]
        bits: u32,
        #[serde(default = "one")]
        mix: f64,
        #[serde(default)]
        output_db: f64,
    },
    Chorus {
        #[serde(default = "f04")]
        rate_hz: f64,
        #[serde(default = "f3")]
        depth_ms: f64,
        #[serde(default = "f12")]
        delay_ms: f64,
        #[serde(default = "two_u")]
        voices: u32,
        #[serde(default = "f04")]
        mix: f64,
    },
    Delay {
        #[serde(default = "f0375")]
        time_s: f64,
        #[serde(default)]
        sync: Option<String>,
        #[serde(default = "f04")]
        feedback: f64,
        #[serde(default = "t")]
        ping_pong: bool,
        #[serde(default = "f5000")]
        tone_hz: f64,
        #[serde(default = "f03")]
        mix: f64,
    },
    Reverb {
        #[serde(default = "f3")]
        decay_s: f64,
        #[serde(default = "f07")]
        size: f64,
        #[serde(default = "f20")]
        predelay_ms: f64,
        #[serde(default = "f6000")]
        damping_hz: f64,
        #[serde(default = "one")]
        width: f64,
        #[serde(default = "f03")]
        mix: f64,
        #[serde(default)]
        shimmer: f64,
        #[serde(default = "f12_64")]
        shimmer_semitones: f64,
    },
    Phaser {
        #[serde(default = "fx_p_rate")]
        rate_hz: f64,
        #[serde(default)]
        sync: Option<String>,
        #[serde(default = "fx_p_stages")]
        stages: u32,
        #[serde(default = "fx_p_center")]
        center_hz: f64,
        #[serde(default = "f07")]
        depth: f64,
        #[serde(default = "f04")]
        feedback: f64,
        #[serde(default = "half")]
        mix: f64,
    },
    Flanger {
        #[serde(default = "fx_f_rate")]
        rate_hz: f64,
        #[serde(default)]
        sync: Option<String>,
        #[serde(default = "two")]
        delay_ms: f64,
        #[serde(default = "fx_f_depth")]
        depth_ms: f64,
        #[serde(default = "half")]
        feedback: f64,
        #[serde(default = "half")]
        mix: f64,
    },
    Compressor {
        #[serde(default = "fx_c_mode")]
        mode: String,
        #[serde(default = "m18")]
        threshold_db: f64,
        #[serde(default = "fx_c_ratio")]
        ratio: f64,
        #[serde(default = "ten")]
        attack_ms: f64,
        #[serde(default = "fx_c_release")]
        release_ms: f64,
        #[serde(default = "fx_c_knee")]
        knee_db: f64,
        #[serde(default)]
        makeup_db: f64,
        #[serde(default = "one")]
        mix: f64,
        #[serde(default)]
        sidechain: bool,
    },
    Widener {
        #[serde(default = "fx_w_width")]
        width: f64,
        #[serde(default)]
        mono_below_hz: f64,
    },
}
default_fn!(fx_p_rate, f64, 0.3);
default_fn!(fx_p_stages, u32, 6);
default_fn!(fx_p_center, f64, 700.0);
default_fn!(fx_f_rate, f64, 0.2);
default_fn!(fx_f_depth, f64, 1.5);
default_fn!(fx_c_mode, String, "compressor".into());
default_fn!(fx_c_ratio, f64, 4.0);
default_fn!(fx_c_release, f64, 150.0);
default_fn!(fx_c_knee, f64, 6.0);
default_fn!(fx_w_width, f64, 1.5);
default_fn!(f20, f64, 20.0);
default_fn!(f20k, f64, 20000.0);
default_fn!(soft, String, "soft".into());
default_fn!(f12, f64, 12.0);
default_fn!(bits8, u32, 8);
default_fn!(f04, f64, 0.4);
default_fn!(f3, f64, 3.0);
default_fn!(two_u, u32, 2);
default_fn!(f0375, f64, 0.375);
default_fn!(f5000, f64, 5000.0);
default_fn!(f03, f64, 0.3);
default_fn!(f07, f64, 0.7);
default_fn!(f6000, f64, 6000.0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Voice {
    #[serde(default = "poly")]
    pub mode: String,
    #[serde(default)]
    pub glide_s: f64,
    #[serde(default = "legato")]
    pub glide_mode: String,
    /// pitch-bend wheel range in semitones
    #[serde(default = "two")]
    pub bend_range: f64,
    /// MPE: per-note pitch bend range in semitones (bends on member channels 2-16)
    #[serde(default = "f48")]
    pub mpe_bend_range: f64,
    /// chord memory: semitone offsets every key plays (empty = off)
    #[serde(default)]
    pub chord: Vec<i32>,
}

/// Microtuning (Python `schema.Tuning`): `edo` or `steps` (cents as numbers, ratios as "p/q" strings).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tuning {
    #[serde(default)]
    pub edo: Option<u32>,
    #[serde(default = "f1200")]
    pub period_cents: f64,
    #[serde(default)]
    pub steps: Option<Vec<serde_json::Value>>,
    /// MIDI number or note name ("C4")
    #[serde(default = "root60")]
    pub root: serde_json::Value,
    #[serde(default)]
    pub root_hz: Option<f64>,
}
default_fn!(f1200, f64, 1200.0);
default_fn!(root60, serde_json::Value, serde_json::Value::from(60));

impl Tuning {
    /// Cents of degrees 1..n above the root; the last is the period. None if the scale is unusable.
    pub fn degree_cents(&self) -> Option<Vec<f64>> {
        if let Some(n) = self.edo.filter(|&n| n > 0) {
            return Some((0..n).map(|i| self.period_cents * (i + 1) as f64 / n as f64).collect());
        }
        let steps = self.steps.as_ref()?;
        let mut out = Vec::with_capacity(steps.len());
        for s in steps {
            let c = match s {
                serde_json::Value::Number(x) => x.as_f64()?,
                serde_json::Value::String(r) => {
                    let (p, q) = match r.split_once('/') {
                        Some((p, q)) => (p.trim().parse::<f64>().ok()?, q.trim().parse::<f64>().ok()?),
                        None => (r.trim().parse::<f64>().ok()?, 1.0),
                    };
                    if p <= 0.0 || q <= 0.0 {
                        return None;
                    }
                    1200.0 * (p / q).log2()
                }
                _ => return None,
            };
            out.push(c);
        }
        (!out.is_empty() && *out.last().unwrap() > 0.0).then_some(out)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Arp {
    #[serde(default = "arp_up")]
    pub mode: String,
    #[serde(default = "arp_rate")]
    pub rate: String,
    #[serde(default = "one_u")]
    pub octaves: u32,
    #[serde(default = "half")]
    pub gate: f64,
}
default_fn!(arp_up, String, "up".into());
default_fn!(arp_rate, String, "1/16".into());
default_fn!(poly, String, "poly".into());
default_fn!(f48, f64, 48.0);
default_fn!(f60_64, f64, 60.0);
default_fn!(k127, i64, 127);
default_fn!(loop_none, String, "none".into());

default_fn!(k60, u8, 60);
default_fn!(f08_32, f32, 0.8);
default_fn!(f1_64, f64, 1.0);
default_fn!(f3_64, f64, 3.0);

/// A granular source (Python: schema.GrainSource): another patch, played once and recorded at compile time.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GrainSource {
    pub patch: Patch,
    #[serde(default = "k60")]
    pub note: u8,
    #[serde(default = "f08_32")]
    pub vel: f32,
    #[serde(default = "f1_64")]
    pub hold_s: f64,
    #[serde(default = "f3_64")]
    pub seconds: f64,
}

/// One sample mapped to keys and velocities (Python: schema.SampleZone). Positions in frames of the sample file.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SampleZoneDef {
    pub sample: String,
    #[serde(default = "f60_64")]
    pub root: f64,
    #[serde(default)]
    pub lo_key: i64,
    #[serde(default = "k127")]
    pub hi_key: i64,
    #[serde(default)]
    pub lo_vel: f64,
    #[serde(default = "one_64")]
    pub hi_vel: f64,
    #[serde(default)]
    pub tune_cents: f64,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub pan: f64,
    #[serde(default = "one_64")]
    pub keytrack: f64,
    #[serde(default)]
    pub offset: u64,
    #[serde(default = "loop_none")]
    #[serde(rename = "loop")]
    pub loop_mode: String,
    #[serde(default)]
    pub loop_start: u64,
    #[serde(default)]
    pub loop_end: u64,
    #[serde(default)]
    pub rand_lo: f64,
    #[serde(default = "one_64")]
    pub rand_hi: f64,
    #[serde(default = "one_i64")]
    pub seq_length: i64,
    #[serde(default = "one_i64")]
    pub seq_position: i64,
    /// "attack" (key-down) or "release" (key-up)
    #[serde(default = "attack")]
    pub trigger: String,
    #[serde(default)]
    pub rt_decay: f64,
}
default_fn!(attack, String, "attack".into());
default_fn!(legato, String, "legato".into());

impl Default for Voice {
    fn default() -> Self {
        Self { mode: "poly".into(), glide_s: 0.0, glide_mode: "legato".into(), bend_range: 2.0, mpe_bend_range: 48.0, chord: Vec::new() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Master {
    #[serde(default = "m6")]
    pub level_db: f64,
    #[serde(default = "half")]
    pub velocity_sensitivity: f64,
    #[serde(default = "one")]
    pub width: f64,
}

impl Default for Master {
    fn default() -> Self {
        Self { level_db: -6.0, velocity_sensitivity: 0.5, width: 1.0 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Patch {
    #[serde(default = "schema_v")]
    pub schema: String,
    #[serde(default = "untitled")]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub seed: i64,
    pub oscillators: Vec<Oscillator>,
    #[serde(default)]
    pub filters: Vec<Filter>,
    #[serde(default = "series")]
    pub filter_routing: String,
    #[serde(default = "half")]
    pub filter_mix: f64,
    #[serde(default)]
    pub voice: Voice,
    #[serde(default)]
    pub tuning: Option<Tuning>,
    /// community preset this was saved from (repo path, hash): the plugin uses it to spot updates
    #[serde(default)]
    pub origin: Option<serde_json::Value>,
    #[serde(default)]
    pub arp: Option<Arp>,
    #[serde(default)]
    pub envelopes: Envelopes,
    #[serde(default)]
    pub lfos: Vec<Lfo>,
    #[serde(default)]
    pub macros: Vec<Macro>,
    #[serde(default)]
    pub modulation: Vec<Mod>,
    #[serde(default)]
    pub fx: Vec<Effect>,
    #[serde(default)]
    pub master: Master,
    #[serde(default)]
    pub wavetables: Vec<WaveTableDef>,
}

/// One key of an excitation table (Python `ExcitationKey`): [ratio to the fundamental, dB] points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExcitationKey {
    pub key: f64,
    pub points: Vec<(f64, f64)>,
    /// tubes: the velocity the curve was measured at
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vel: Option<f64>,
    /// tubes: dB added to each point at the onset's knots (engine.rs ONSET_KNOTS, but the last)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onset: Option<Vec<Vec<f64>>>,
}

/// Hammer constants a fitting script may override (Python HAMMER_* / BRIDGE_COUPLING / STRING_WEIGHT).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct HammerTune {
    pub mass: Option<f64>,
    pub t: Option<f64>,
    pub p: Option<f64>,
    pub v_lo: Option<f64>,
    pub v_hi: Option<f64>,
    pub coupling: Option<f64>,
    pub w2: Option<f64>,
    pub w3: Option<f64>,
    pub knock: Option<f64>,
    pub stiff_exp: Option<f64>,
    pub stiff_bass: Option<f64>,
    pub board: Option<f64>,
    pub board_ring: Option<f64>,
}

/// Harmonics per custom wavetable frame (Python `schema.CUSTOM_HARMONICS`).
pub const CUSTOM_HARMONICS: usize = 256;

/// A patch's own wavetable: hand-written harmonic amplitudes, or imported data (Python `schema.WaveTable`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveTableDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harmonics: Option<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
}

impl WaveTableDef {
    /// Complex harmonics (re, im) per frame, sine phase (a sine = (0, -1)); a single frame is doubled. Empty if the
    /// data doesn't decode (the table then plays silent rather than failing the patch).
    pub fn spectra(&self) -> Vec<Vec<(f64, f64)>> {
        let mut out: Vec<Vec<(f64, f64)>> = Vec::new();
        if let Some(h) = &self.harmonics {
            for frame in h {
                let mut f = vec![(0.0, 0.0); CUSTOM_HARMONICS];
                for (k, a) in frame.iter().take(CUSTOM_HARMONICS).enumerate() {
                    f[k] = (0.0, -a);
                }
                out.push(f);
            }
        } else if let Some(bytes) = self.data.as_deref().and_then(base64_decode) {
            let per = CUSTOM_HARMONICS * 4;
            if bytes.len() % per == 0 {
                for chunk in bytes.chunks(per) {
                    let v = |i: usize| i16::from_le_bytes([chunk[2 * i], chunk[2 * i + 1]]) as f64;
                    out.push((0..CUSTOM_HARMONICS).map(|k| (v(2 * k), v(2 * k + 1))).collect());
                }
            }
        }
        if out.len() == 1 {
            out.push(out[0].clone());
        }
        out
    }
}

/// Standard base64 (with padding, whitespace ignored); None if malformed.
fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let clean: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    if clean.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for q in clean.chunks(4) {
        let pad = q.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 {
            return None;
        }
        let mut n = 0u32;
        for &c in &q[..4 - pad] {
            n = (n << 6) | val(c)?;
        }
        n <<= 6 * pad as u32;
        let b = n.to_be_bytes();
        out.extend_from_slice(&b[1..4 - pad]);
    }
    Some(out)
}
default_fn!(schema_v, String, "mcpsynth/0.1".into());
default_fn!(untitled, String, "untitled".into());

impl Patch {
    pub fn from_json(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }

    /// `from_json` with an error a person can act on: a type this build doesn't know (an oscillator, filter or
    /// effect from a newer McpSynth) says to update instead of showing the raw parse error.
    pub fn parse(s: &str) -> Result<Self, String> {
        Self::from_json(s).map_err(|e| {
            let msg = e.to_string();
            match msg.strip_prefix("unknown variant `").and_then(|r| r.split_once('`')) {
                Some((kind, _)) => format!("uses '{kind}', which needs a newer McpSynth: update the plugin"),
                None => msg,
            }
        })
    }

    /// Patch features the real-time engine doesn't implement (shown in the plugin, reported to the agent).
    /// Everything is implemented now; kept so future features can be ported incrementally.
    pub fn unsupported(&self) -> Vec<String> {
        Vec::new()
    }
}

#[allow(dead_code)]
fn _unused() -> f64 {
    d(0.0)
}

#[cfg(test)]
mod tests {
    use super::Patch;

    #[test]
    fn unknown_types_ask_for_an_update() {
        let e = Patch::parse(r#"{"oscillators": [{"type": "theremin"}]}"#).unwrap_err();
        assert!(e.starts_with("uses 'theremin', which needs a newer McpSynth"), "{e}");
        let e = Patch::parse(r#"{"oscillators": [{"type": "physical", "exciter": "breath"}]}"#).unwrap_err();
        assert!(e.starts_with("uses 'breath', which needs a newer McpSynth"), "{e}");
        let e = Patch::parse(r#"{"oscillators": 3}"#).unwrap_err();
        assert!(e.contains("invalid type"), "{e}");
    }
}
