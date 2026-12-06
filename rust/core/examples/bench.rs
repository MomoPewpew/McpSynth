//! CPU check: render a heavy patch (unison, 2 filters with modulation, 4 LFOs) with many voices and report
//! how much faster than real time it runs.   cargo run --release -p mcpsynth-core --example bench
use mcpsynth_core::{compile, Patch, Synth};
use std::time::Instant;

fn main() {
    let json = r#"{"oscillators": [
        {"type": "va", "wave": "saw", "unison": {"voices": 5, "detune_cents": 20}},
        {"type": "wavetable", "table": "formant", "position": 0.4, "unison": {"voices": 3}},
        {"type": "fm", "mod_ratio": 2, "index": 2},
        {"type": "noise", "color": "pink"}],
      "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 800, "resonance": 0.5, "drive_db": 6},
                  {"type": "highpass", "slope_db": 12, "cutoff_hz": 100}],
      "envelopes": {"env1": {"decay_s": 0.5, "sustain": 0.2}},
      "lfos": [{"shape": "sine", "rate_hz": 5}, {"shape": "smooth_random", "rate_hz": 2, "retrigger": true},
               {"shape": "triangle", "rate_hz": 0.3}, {"shape": "sample_hold", "sync": "1/16"}],
      "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": 3},
                     {"source": "lfo1", "target": "pitch", "amount": 0.2},
                     {"source": "lfo2", "target": "osc2.position", "amount": 0.3},
                     {"source": "lfo3", "target": "osc1.pan", "amount": 0.5},
                     {"source": "lfo4", "target": "filter2.cutoff", "amount": 1}]}"#;
    let typical = r#"{"oscillators": [
        {"type": "va", "wave": "saw", "unison": {"voices": 3, "detune_cents": 12}},
        {"type": "wavetable", "table": "harmonic_sweep", "position": 0.2}],
      "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 1200, "resonance": 0.3}],
      "lfos": [{"shape": "sine", "rate_hz": 0.3}],
      "modulation": [{"source": "lfo1", "target": "filter1.cutoff", "amount": 0.5}]}"#;
    let with_fx = typical.trim_end_matches('}').to_string()
        + r#", "fx": [{"type": "distortion", "mode": "soft", "drive_db": 6, "mix": 0.3},
                    {"type": "chorus", "voices": 4}, {"type": "delay", "sync": "1/8d", "feedback": 0.5},
                    {"type": "reverb", "decay_s": 4, "size": 1.0}]}"#;
    let string = r#"{"oscillators": [{"type": "physical", "model": "string", "exciter": "friction", "decay_s": 10, "body": "violin"}],
      "lfos": [{"shape": "sine", "rate_hz": 5}],
      "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.2}]}"#;
    let stiff = r#"{"oscillators": [{"type": "physical", "exciter": "strike", "decay_s": 6, "stiffness": 0.5, "body": "soundboard"}],
      "lfos": [{"shape": "sine", "rate_hz": 5}],
      "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.2}]}"#;
    let piano = r#"{"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 14, "stiffness": 0.5,
      "position": 0.12, "strings": 3, "body": "soundboard", "body_mix": 0.5}]}"#;
    let cloud = r#"{"oscillators": [{"type": "granular", "table": "formant", "density_hz": 1000, "grain_ms": 1000, "pitch_spread": 12}],
      "lfos": [{"shape": "sine", "rate_hz": 5}],
      "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 0.2}]}"#;
    let brass = r#"{"oscillators": [{"type": "physical", "model": "tube", "exciter": "lips", "hardness": 0.8}],
      "lfos": [{"shape": "sine", "rate_hz": 5}],
      "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.2}]}"#;
    let bell = r#"{"oscillators": [{"type": "physical", "model": "modal", "material": "bell", "exciter": "strike", "decay_s": 6}],
      "lfos": [{"shape": "sine", "rate_hz": 5}],
      "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.2}]}"#;
    let sr = 48000.0;
    for (label, json) in [("heavy", json), ("typical", typical), ("typical + distortion, chorus, delay, reverb", &with_fx),
                          ("physical string, friction bow + violin body, vibrato", string), ("physical tube, brass, vibrato", brass), ("granular, 32 grains at once (the most)", cloud), ("physical hammer, 3 stiff strings, soundboard", piano), ("physical stiff string + soundboard, vibrato", stiff), ("physical bell (8 modes), vibrato", bell)] {
    println!("{label} patch");
    for voices in [1usize, 8, 16, 32] {
        let mut s = Synth::new(sr, 32);
        s.set_patch(Box::new(compile(Patch::from_json(json).unwrap(), sr)));
        for k in 0..voices {
            s.note_on(36 + (k as u8 % 48), 0.8);
        }
        let (mut l, mut r) = (vec![0.0f32; 256], vec![0.0f32; 256]);
        let blocks = (sr as usize * 5) / 256; // 5 s of audio
        let t0 = Instant::now();
        for _ in 0..blocks {
            s.process(&mut l, &mut r);
        }
        let secs = t0.elapsed().as_secs_f64();
        println!("  {voices:2} voices: {:6.1}x real time ({:.1}% of one core)", 5.0 / secs, secs / 5.0 * 100.0);
    }
    }
}
