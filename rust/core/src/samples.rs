//! The sample store: WAV files named by content hash (Python: mcpsynth/samples.py, which defines the decoding this
//! mirrors value for value). Loaded samples are shared: every patch using a sample holds the same copy.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// One decoded sample: 1 or 2 channels of f32 frames, at the rate its header gives.
#[derive(Debug)]
pub struct SampleData {
    pub ch: Vec<Vec<f32>>,
    pub frames: usize,
    pub sr: f64,
}

/// MCPSYNTH_SAMPLE_DIR, else MCPSYNTH_DATA/samples, else ~/.mcpsynth/samples (as Python's sample_dir).
pub fn sample_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("MCPSYNTH_SAMPLE_DIR") {
        return PathBuf::from(d);
    }
    if let Some(d) = std::env::var_os("MCPSYNTH_DATA") {
        return PathBuf::from(d).join("samples");
    }
    let order = if cfg!(windows) { ["USERPROFILE", "HOME"] } else { ["HOME", "USERPROFILE"] };
    let home = order.iter().find_map(std::env::var_os).unwrap_or_else(|| ".".into());
    PathBuf::from(home).join(".mcpsynth").join("samples")
}

/// Decode a WAV: PCM 8/16/24/32-bit or float 32/64, the first two channels.
pub fn read_wav(b: &[u8]) -> Result<SampleData, String> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let mut pos = 12;
    let mut fmt = None;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let size = u32_at(pos + 4) as usize;
        let body = &b[pos + 8..(pos + 8 + size).min(b.len())];
        if id == b"fmt " && body.len() >= 16 {
            let o = pos + 8;
            let mut tag = u16_at(o);
            if tag == 0xFFFE && body.len() >= 26 {
                tag = u16_at(o + 24);
            }
            fmt = Some((tag, u16_at(o + 2) as usize, u32_at(o + 4), u16_at(o + 14)));
        } else if id == b"data" {
            data = Some(body);
        }
        pos += 8 + size + (size & 1);
    }
    let (Some((tag, nch, sr, bits)), Some(data)) = (fmt, data) else {
        return Err("WAV without fmt or data chunk".into());
    };
    if nch == 0 {
        return Err("WAV with no channels".into());
    }
    let bps = bits as usize / 8;
    if bps == 0 {
        return Err("unsupported WAV encoding".into());
    }
    let frames = data.len() / (bps * nch);
    let keep = nch.min(2);
    let mut ch = vec![Vec::with_capacity(frames); keep];
    for f in 0..frames {
        for (c, out) in ch.iter_mut().enumerate() {
            let o = (f * nch + c) * bps;
            let s = &data[o..o + bps];
            let v: f32 = match (tag, bits) {
                (1, 8) => ((s[0] as f64 - 128.0) / 128.0) as f32,
                (1, 16) => (i16::from_le_bytes([s[0], s[1]]) as f64 / 32768.0) as f32,
                (1, 24) => {
                    let v = (s[0] as i32) | ((s[1] as i32) << 8) | ((s[2] as i32) << 16);
                    let v = if v >= 1 << 23 { v - (1 << 24) } else { v };
                    (v as f64 / 8388608.0) as f32
                }
                (1, 32) => (i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64 / 2147483648.0) as f32,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (3, 64) => f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32,
                _ => return Err(format!("unsupported WAV encoding (format {tag}, {bits}-bit)")),
            };
            out.push(v);
        }
    }
    Ok(SampleData { ch, frames, sr: sr as f64 })
}

fn cache() -> &'static Mutex<HashMap<String, Weak<SampleData>>> {
    static C: OnceLock<Mutex<HashMap<String, Weak<SampleData>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// An instrument's zone map (JSON) from the store.
pub fn load_zones(id: &str) -> Result<Vec<crate::patch::SampleZoneDef>, String> {
    if id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("bad instrument id '{id}'"));
    }
    let path = sample_dir().join(format!("{id}.json"));
    let text = std::fs::read_to_string(&path).map_err(|_| format!("instrument {id} is not in the sample store"))?;
    serde_json::from_str(&text).map_err(|e| format!("instrument {id}: {e}"))
}

/// The sample with this id from the store (shared if already loaded). Never call on the audio thread.
pub fn load(id: &str) -> Result<Arc<SampleData>, String> {
    if id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("bad sample id '{id}'"));
    }
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = c.get(id).and_then(|w| w.upgrade()) {
        return Ok(s);
    }
    c.retain(|_, w| w.strong_count() > 0);
    let path = sample_dir().join(format!("{id}.wav"));
    let bytes = std::fs::read(&path).map_err(|_| format!("sample {id} is not in the sample store"))?;
    let s = Arc::new(read_wav(&bytes).map_err(|e| format!("sample {id}: {e}"))?);
    c.insert(id.to_string(), Arc::downgrade(&s));
    Ok(s)
}
