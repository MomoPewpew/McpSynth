//! Serde mirror of `mcpsynth/schema.py` (schema "mcpsynth/0.1").
//!
//! Python is the validator; this side accepts anything that parses, fills in the same defaults,
//! and ignores unknown fields, so newer patches still load.

use serde::{Deserialize, Serialize};

fn d<T: From<f32>>(v: f32) -> T {
    T::from(v)
}

macro_rules! default_fn {
    ($name:ident, $ty:ty, $val:expr) => {
        fn $name() -> $ty {
            $val
        }
    };
}

default_fn!(m6, f32, -6.0);
default_fn!(m18, f32, -18.0);
default_fn!(t, bool, true);
default_fn!(one, f32, 1.0);
default_fn!(half, f32, 0.5);
default_fn!(two, f32, 2.0);
default_fn!(ten, f32, 10.0);
default_fn!(one_u, u32, 1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Envelope {
    #[serde(default = "env_a")]
    pub attack_s: f32,
    #[serde(default = "env_d")]
    pub decay_s: f32,
    #[serde(default = "env_s")]
    pub sustain: f32,
    #[serde(default = "env_d")]
    pub release_s: f32,
    #[serde(default)]
    pub delay_s: f32,
    #[serde(default)]
    pub hold_s: f32,
    /// 0 = linear attack, +1 = fast start, -1 = slow start
    #[serde(default)]
    pub attack_curve: f32,
    /// repeat attack-hold-decay while the key is held
    #[serde(default, rename = "loop")]
    pub looping: bool,
}
default_fn!(env_a, f32, 0.005);
default_fn!(env_d, f32, 0.3);
default_fn!(env_s, f32, 0.8);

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
    pub detune_cents: f32,
    #[serde(default = "half")]
    pub spread: f32,
}

impl Default for Unison {
    fn default() -> Self {
        Self { voices: 1, detune_cents: 10.0, spread: 0.5 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OscCommon {
    #[serde(default = "m6")]
    pub level_db: f32,
    #[serde(default)]
    pub semitones: f32,
    #[serde(default)]
    pub cents: f32,
    #[serde(default)]
    pub pan: f32,
    #[serde(default)]
    pub unison: Unison,
    #[serde(default = "t")]
    pub random_phase: bool,
    #[serde(default)]
    pub fixed_hz: Option<f32>,
    #[serde(default)]
    pub amp_env: Option<Envelope>,
    /// false = only modulates other oscillators
    #[serde(default = "t")]
    pub audible: bool,
    /// cross FM / ring mod / hard sync source: an earlier oscillator, numbered from 1
    #[serde(default)]
    pub fm_from: Option<usize>,
    #[serde(default = "one")]
    pub fm_amount: f32,
    #[serde(default)]
    pub ring_with: Option<usize>,
    #[serde(default = "one")]
    pub ring_amount: f32,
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
        pulse_width: f32,
    },
    Wavetable {
        #[serde(flatten)]
        common: OscCommon,
        #[serde(default = "basic")]
        table: String,
        #[serde(default)]
        position: f32,
    },
    Fm {
        #[serde(flatten)]
        common: OscCommon,
        #[serde(default = "one")]
        carrier_ratio: f32,
        #[serde(default = "two")]
        mod_ratio: f32,
        #[serde(default)]
        mod_fixed_hz: f32,
        #[serde(default = "one")]
        index: f32,
        #[serde(default)]
        feedback: f32,
    },
    /// Physical model (Python `PhysicalOsc`): an exciter sets a waveguide string or a bank of modes ringing.
    Physical {
        #[serde(flatten)]
        common: OscCommon,
        #[serde(default = "string")]
        model: String,
        #[serde(default = "pluck")]
        exciter: String,
        #[serde(default = "marimba")]
        material: String,
        #[serde(default = "two")]
        decay_s: f32,
        #[serde(default = "f06")]
        brightness: f32,
        #[serde(default = "f02")]
        position: f32,
        #[serde(default = "f06")]
        hardness: f32,
        #[serde(default = "none_s")]
        body: String,
        #[serde(default = "one")]
        body_size: f32,
        #[serde(default = "f08")]
        body_mix: f32,
    },
    Noise {
        #[serde(default = "white")]
        color: String,
        #[serde(default = "m18")]
        level_db: f32,
        #[serde(default)]
        pan: f32,
        #[serde(default = "t")]
        stereo: bool,
        #[serde(default)]
        amp_env: Option<Envelope>,
    },
}
default_fn!(saw, String, "saw".into());
default_fn!(basic, String, "basic".into());
default_fn!(white, String, "white".into());
default_fn!(string, String, "string".into());
default_fn!(pluck, String, "pluck".into());
default_fn!(marimba, String, "marimba".into());
default_fn!(f06, f32, 0.6);
default_fn!(f02, f32, 0.2);
default_fn!(f08, f32, 0.8);
default_fn!(none_s, String, "none".into());

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Filter {
    #[serde(rename = "type", default = "lowpass")]
    pub kind: String,
    #[serde(default = "slope24")]
    pub slope_db: u32,
    #[serde(default = "cut2000")]
    pub cutoff_hz: f32,
    #[serde(default = "res01")]
    pub resonance: f32,
    #[serde(default)]
    pub drive_db: f32,
    #[serde(default)]
    pub key_track: f32,
    /// formant only: A (0) .. U (1)
    #[serde(default)]
    pub vowel: f32,
    /// ladder/comb: oscillator (from 1) moving the cutoff at audio rate
    #[serde(default)]
    pub fm_from: Option<usize>,
    #[serde(default = "one")]
    pub fm_amount: f32,
}
default_fn!(lowpass, String, "lowpass".into());
default_fn!(series, String, "series".into());
default_fn!(slope24, u32, 24);
default_fn!(cut2000, f32, 2000.0);
default_fn!(res01, f32, 0.1);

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
    pub value: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lfo {
    #[serde(default = "sine")]
    pub shape: String,
    #[serde(default = "one")]
    pub rate_hz: f32,
    #[serde(default)]
    pub phase: f32,
    #[serde(default)]
    pub fade_in_s: f32,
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
    pub amount: f32,
    /// round the route's contribution to whole target units
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub quantize: bool,
    /// optional second source scaling the route: amount x source x via
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
}

impl Mod {
    /// Largest |via| (key spans about +-5 octaves from C4): pitch headroom for wavetables. Python: same name.
    pub fn headroom_scale(&self) -> f32 {
        if self.via.as_deref() == Some("key") {
            6.0
        } else {
            1.0
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Effect {
    Eq {
        #[serde(default = "f20")]
        low_cut_hz: f32,
        #[serde(default = "f20k")]
        high_cut_hz: f32,
        #[serde(default)]
        low_shelf_db: f32,
        #[serde(default)]
        high_shelf_db: f32,
    },
    Distortion {
        #[serde(default = "soft")]
        mode: String,
        #[serde(default = "f12")]
        drive_db: f32,
        #[serde(default = "bits8")]
        bits: u32,
        #[serde(default = "one")]
        mix: f32,
        #[serde(default)]
        output_db: f32,
    },
    Chorus {
        #[serde(default = "f04")]
        rate_hz: f32,
        #[serde(default = "f3")]
        depth_ms: f32,
        #[serde(default = "f12")]
        delay_ms: f32,
        #[serde(default = "two_u")]
        voices: u32,
        #[serde(default = "f04")]
        mix: f32,
    },
    Delay {
        #[serde(default = "f0375")]
        time_s: f32,
        #[serde(default)]
        sync: Option<String>,
        #[serde(default = "f04")]
        feedback: f32,
        #[serde(default = "t")]
        ping_pong: bool,
        #[serde(default = "f5000")]
        tone_hz: f32,
        #[serde(default = "f03")]
        mix: f32,
    },
    Reverb {
        #[serde(default = "f3")]
        decay_s: f32,
        #[serde(default = "f07")]
        size: f32,
        #[serde(default = "f20")]
        predelay_ms: f32,
        #[serde(default = "f6000")]
        damping_hz: f32,
        #[serde(default = "one")]
        width: f32,
        #[serde(default = "f03")]
        mix: f32,
    },
    Phaser {
        #[serde(default = "fx_p_rate")]
        rate_hz: f32,
        #[serde(default)]
        sync: Option<String>,
        #[serde(default = "fx_p_stages")]
        stages: u32,
        #[serde(default = "fx_p_center")]
        center_hz: f32,
        #[serde(default = "f07")]
        depth: f32,
        #[serde(default = "f04")]
        feedback: f32,
        #[serde(default = "half")]
        mix: f32,
    },
    Flanger {
        #[serde(default = "fx_f_rate")]
        rate_hz: f32,
        #[serde(default)]
        sync: Option<String>,
        #[serde(default = "two")]
        delay_ms: f32,
        #[serde(default = "fx_f_depth")]
        depth_ms: f32,
        #[serde(default = "half")]
        feedback: f32,
        #[serde(default = "half")]
        mix: f32,
    },
    Compressor {
        #[serde(default = "fx_c_mode")]
        mode: String,
        #[serde(default = "m18")]
        threshold_db: f32,
        #[serde(default = "fx_c_ratio")]
        ratio: f32,
        #[serde(default = "ten")]
        attack_ms: f32,
        #[serde(default = "fx_c_release")]
        release_ms: f32,
        #[serde(default = "fx_c_knee")]
        knee_db: f32,
        #[serde(default)]
        makeup_db: f32,
        #[serde(default = "one")]
        mix: f32,
    },
    Widener {
        #[serde(default = "fx_w_width")]
        width: f32,
        #[serde(default)]
        mono_below_hz: f32,
    },
}
default_fn!(fx_p_rate, f32, 0.3);
default_fn!(fx_p_stages, u32, 6);
default_fn!(fx_p_center, f32, 700.0);
default_fn!(fx_f_rate, f32, 0.2);
default_fn!(fx_f_depth, f32, 1.5);
default_fn!(fx_c_mode, String, "compressor".into());
default_fn!(fx_c_ratio, f32, 4.0);
default_fn!(fx_c_release, f32, 150.0);
default_fn!(fx_c_knee, f32, 6.0);
default_fn!(fx_w_width, f32, 1.5);
default_fn!(f20, f32, 20.0);
default_fn!(f20k, f32, 20000.0);
default_fn!(soft, String, "soft".into());
default_fn!(f12, f32, 12.0);
default_fn!(bits8, u32, 8);
default_fn!(f04, f32, 0.4);
default_fn!(f3, f32, 3.0);
default_fn!(two_u, u32, 2);
default_fn!(f0375, f32, 0.375);
default_fn!(f5000, f32, 5000.0);
default_fn!(f03, f32, 0.3);
default_fn!(f07, f32, 0.7);
default_fn!(f6000, f32, 6000.0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Voice {
    #[serde(default = "poly")]
    pub mode: String,
    #[serde(default)]
    pub glide_s: f32,
    #[serde(default = "legato")]
    pub glide_mode: String,
    /// pitch-bend wheel range in semitones
    #[serde(default = "two")]
    pub bend_range: f32,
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
    pub gate: f32,
}
default_fn!(arp_up, String, "up".into());
default_fn!(arp_rate, String, "1/16".into());
default_fn!(poly, String, "poly".into());
default_fn!(legato, String, "legato".into());

impl Default for Voice {
    fn default() -> Self {
        Self { mode: "poly".into(), glide_s: 0.0, glide_mode: "legato".into(), bend_range: 2.0, chord: Vec::new() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Master {
    #[serde(default = "m6")]
    pub level_db: f32,
    #[serde(default = "half")]
    pub velocity_sensitivity: f32,
    #[serde(default = "one")]
    pub width: f32,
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
    pub filter_mix: f32,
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
fn _unused() -> f32 {
    d(0.0)
}

#[cfg(test)]
mod tests {
    use super::Patch;

    #[test]
    fn unknown_types_ask_for_an_update() {
        let e = Patch::parse(r#"{"oscillators": [{"type": "granular"}]}"#).unwrap_err();
        assert!(e.starts_with("uses 'granular', which needs a newer McpSynth"), "{e}");
        let e = Patch::parse(r#"{"oscillators": 3}"#).unwrap_err();
        assert!(e.contains("invalid type"), "{e}");
    }
}
