//! The sample store: WAV files named by content hash (Python: mcpsynth/samples.py, which defines the decoding this
//! mirrors value for value). Loaded samples are shared: every patch using a sample holds the same copy.
//!
//! Sampler zones that play straight through load only a sample's head (`load_stream`); the rest streams from disk
//! while a note plays (stream.rs). Samples read anywhere (loops, granular) load whole (`load`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::stream;

/// A streamed sample: its key in the stream pool; `ch` holds its first `resident` frames.
#[derive(Debug, Clone, Copy)]
pub struct StreamInfo {
    pub key: u32,
    pub resident: usize,
}

/// One decoded sample: 1 or 2 channels of f32 frames, at the rate its header gives. Streamed samples hold only
/// their head in `ch` (`frames` is the whole length).
#[derive(Debug)]
pub struct SampleData {
    pub ch: Vec<Vec<f32>>,
    pub frames: usize,
    pub sr: f64,
    pub stream: Option<StreamInfo>,
}

impl SampleData {
    /// Channel c at frame k (0 outside the sample); frames past the head come from the stream slot `h`.
    #[inline]
    pub fn tap(&self, c: usize, k: i64, h: Option<stream::Handle>, wait: bool) -> f64 {
        if k < 0 || k as usize >= self.frames {
            return 0.0;
        }
        let k = k as usize;
        let x = &self.ch[c];
        if k < x.len() {
            return x[k] as f64;
        }
        match (h, self.stream) {
            (Some(h), Some(s)) => stream::pool().frame(h, c, k, s.resident, wait) as f64,
            _ => 0.0,
        }
    }

    /// Channel c at a fractional frame: 4-point Catmull-Rom as engine::read_sample (same arithmetic).
    #[inline]
    pub fn read(&self, c: usize, m: f64, h: Option<stream::Handle>, wait: bool) -> f64 {
        let i0 = m.floor();
        let f = m - i0;
        let i0 = i0 as i64;
        let (xm1, x0, x1, x2) = (self.tap(c, i0 - 1, h, wait), self.tap(c, i0, h, wait), self.tap(c, i0 + 1, h, wait), self.tap(c, i0 + 2, h, wait));
        let c1 = 0.5 * (x1 - xm1);
        let c2 = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2;
        let c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
        ((c3 * f + c2) * f + c1) * f + x0
    }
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

/// One sample value: PCM 8/16/24/32-bit or float 32/64 (Python: read_wav_bytes).
#[inline]
pub fn decode(tag: u16, bits: u16, s: &[u8]) -> Result<f32, String> {
    Ok(match (tag, bits) {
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
    })
}

/// A WAV's format and where its data chunk is: (tag, channels, rate, bits), (data offset, data size). The data may
/// run past `b` (a header read).
fn parse_header(b: &[u8]) -> Result<((u16, usize, u32, u16), (usize, usize)), String> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let mut pos = 12;
    let mut fmt = None;
    let mut data = None;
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
            data = Some((pos + 8, size));
            if fmt.is_some() {
                break;
            }
        }
        pos += 8 + size + (size & 1);
    }
    match (fmt, data) {
        (Some(f), Some(d)) if f.1 > 0 && f.3 >= 8 => Ok((f, d)),
        (Some(_), Some(_)) => Err("unsupported WAV encoding".into()),
        _ => Err("WAV without fmt or data chunk".into()),
    }
}

fn decode_frames(tag: u16, bits: u16, nch: usize, data: &[u8], frames: usize) -> Result<Vec<Vec<f32>>, String> {
    let bps = bits as usize / 8;
    let keep = nch.min(2);
    let mut ch = vec![Vec::with_capacity(frames); keep];
    for f in 0..frames {
        for (c, out) in ch.iter_mut().enumerate() {
            let o = (f * nch + c) * bps;
            out.push(decode(tag, bits, &data[o..o + bps])?);
        }
    }
    Ok(ch)
}

/// Decode a WAV: PCM 8/16/24/32-bit or float 32/64, the first two channels.
pub fn read_wav(b: &[u8]) -> Result<SampleData, String> {
    let ((tag, nch, sr, bits), (off, size)) = parse_header(b)?;
    let data = &b[off..(off + size).min(b.len())];
    let frames = data.len() / (bits as usize / 8 * nch);
    let ch = decode_frames(tag, bits, nch, data, frames)?;
    Ok(SampleData { ch, frames, sr: sr as f64, stream: None })
}

type Cache = Mutex<HashMap<String, Weak<SampleData>>>;

fn cache() -> &'static Cache {
    static C: OnceLock<Cache> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stream_cache() -> &'static Cache {
    static C: OnceLock<Cache> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn check_id(id: &str, what: &str) -> Result<(), String> {
    if id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("bad {what} id '{id}'"));
    }
    Ok(())
}

/// An instrument's zone map (JSON) from the store.
pub fn load_zones(id: &str) -> Result<Vec<crate::patch::SampleZoneDef>, String> {
    check_id(id, "instrument")?;
    let path = sample_dir().join(format!("{id}.json"));
    let text = std::fs::read_to_string(&path).map_err(|_| format!("instrument {id} is not in the sample store"))?;
    serde_json::from_str(&text).map_err(|e| format!("instrument {id}: {e}"))
}

/// The sample with this id from the store, whole (shared if already loaded). Never call on the audio thread.
pub fn load(id: &str) -> Result<Arc<SampleData>, String> {
    check_id(id, "sample")?;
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

/// The sample with this id for straight-through playback: its first stream::HEAD_S seconds in memory and the rest
/// streamed from disk while it plays; short samples load whole. Never call on the audio thread.
pub fn load_stream(id: &str) -> Result<Arc<SampleData>, String> {
    check_id(id, "sample")?;
    let mut c = stream_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = c.get(id).and_then(|w| w.upgrade()) {
        return Ok(s);
    }
    c.retain(|_, w| w.strong_count() > 0);
    let path = sample_dir().join(format!("{id}.wav"));
    let missing = || format!("sample {id} is not in the sample store");
    let mut f = File::open(&path).map_err(|_| missing())?;
    let len = f.metadata().map_err(|_| missing())?.len() as usize;
    let mut head = vec![0u8; len.min(1 << 16)];
    f.read_exact(&mut head).map_err(|_| missing())?;
    let Ok(((tag, nch, sr, bits), (off, size))) = parse_header(&head) else {
        drop(c);
        return load(id); // an unusual header (data far in, or none): whole, with load's errors
    };
    let fb = bits as usize / 8 * nch;
    let frames = size.min(len.saturating_sub(off)) / fb;
    let resident = ((stream::HEAD_S * sr as f64).round() as usize).min(frames);
    if frames <= resident + 2 * stream::PAGE {
        drop(c);
        return load(id);
    }
    let mut bytes = vec![0u8; resident * fb];
    f.seek(SeekFrom::Start(off as u64)).and_then(|_| f.read_exact(&mut bytes)).map_err(|_| missing())?;
    let ch = decode_frames(tag, bits, nch, &bytes, resident).map_err(|e| format!("sample {id}: {e}"))?;
    let key = stream::pool().register(stream::Src { path, data_offset: off as u64, tag, bits, nch, frames, resident });
    let s = Arc::new(SampleData { ch, frames, sr: sr as f64, stream: Some(StreamInfo { key, resident }) });
    c.insert(id.to_string(), Arc::downgrade(&s));
    Ok(s)
}
