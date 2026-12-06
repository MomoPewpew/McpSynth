//! mcpsynth-render <patch.json> <notes.json> <out.wav> [seconds] [sample_rate] [controllers.json] [tempo_bpm]
//! Offline render with the real-time engine; used by the golden tests against the Python reference.
use mcpsynth_core::{render, Controllers, Note, Patch};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: mcpsynth-render <patch.json> <notes.json> <out.wav> [seconds] [sample_rate]");
        std::process::exit(2);
    }
    let patch = Patch::from_json(&std::fs::read_to_string(&a[1]).expect("read patch")).expect("parse patch");
    let notes: Vec<Note> = serde_json::from_str(&std::fs::read_to_string(&a[2]).expect("read notes")).expect("parse notes");
    let secs: f64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(5.0);
    let sr: f32 = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(48000.0);
    let ctl: Controllers = a
        .get(6)
        .map(|f| serde_json::from_str(&std::fs::read_to_string(f).expect("read controllers")).expect("parse controllers"))
        .unwrap_or_default();
    let tempo: f64 = a.get(7).and_then(|s| s.parse().ok()).unwrap_or(120.0);
    let (l, r) = render(patch, &notes, sr, secs, ctl, tempo);
    // 32-bit float WAV
    let n = l.len() as u32;
    let data_len = n * 8;
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3]).expect("create wav"));
    let sr_u = sr as u32;
    f.write_all(b"RIFF").unwrap();
    f.write_all(&(36 + data_len).to_le_bytes()).unwrap();
    f.write_all(b"WAVEfmt ").unwrap();
    f.write_all(&16u32.to_le_bytes()).unwrap();
    f.write_all(&3u16.to_le_bytes()).unwrap(); // IEEE float
    f.write_all(&2u16.to_le_bytes()).unwrap();
    f.write_all(&sr_u.to_le_bytes()).unwrap();
    f.write_all(&(sr_u * 8).to_le_bytes()).unwrap();
    f.write_all(&8u16.to_le_bytes()).unwrap();
    f.write_all(&32u16.to_le_bytes()).unwrap();
    f.write_all(b"data").unwrap();
    f.write_all(&data_len.to_le_bytes()).unwrap();
    for i in 0..l.len() {
        f.write_all(&l[i].to_le_bytes()).unwrap();
        f.write_all(&r[i].to_le_bytes()).unwrap();
    }
}
