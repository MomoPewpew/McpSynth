//! Per-effect CPU (stereo, 48 kHz).   cargo run --release -p mcpsynth-core --example fxbench
use mcpsynth_core::fx::Fx;
use mcpsynth_core::patch::Effect;
use std::time::Instant;

fn main() {
    let sr = 48000.0;
    for json in [
        r#"{"type": "eq", "low_cut_hz": 80, "high_cut_hz": 8000, "low_shelf_db": 3, "high_shelf_db": -3}"#,
        r#"{"type": "distortion", "mode": "soft"}"#,
        r#"{"type": "distortion", "mode": "bitcrush"}"#,
        r#"{"type": "chorus", "voices": 4}"#,
        r#"{"type": "delay", "sync": "1/8d"}"#,
        r#"{"type": "reverb", "size": 1.0}"#,
    ] {
        let e: Effect = serde_json::from_str(json).unwrap();
        let mut fx = Fx::new(&e, sr);
        let n = sr as u64 * 5;
        let t0 = Instant::now();
        let mut acc = 0.0;
        for i in 0..n {
            let x = ((i as f64) * 0.01).sin() * 0.5;
            let y = fx.process([x, -x], i, sr, 120.0, 0.0);
            acc += y[0];
        }
        let secs = t0.elapsed().as_secs_f64();
        println!("{:60} {:5.2}% of one core   ({acc:.1})", json, secs / 5.0 * 100.0);
    }
}
