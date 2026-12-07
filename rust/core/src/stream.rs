//! Disk streaming for sampler zones: a sample's head stays in memory (notes start at once) and a background thread
//! reads the rest from its file into per-note page rings while the note plays. Real-time safe: the audio thread only
//! touches atomics. Python has no streaming (it loads samples whole); the values read are identical.
//!
//! A slot is one playing zone's ring of PAGES pages of PAGE frames. Page q of a sample (frames resident + q x PAGE
//! onward) lives in ring page q % PAGES; `loaded[r]` says which page (and which claim of the slot, `gen`) it holds,
//! published after the data with Release / Acquire. The disk thread fills pages want .. want + PAGES - 2, so the page
//! before the one playing stays for the interpolation's look-back. Slot states: FREE -> (audio claims) ACTIVE ->
//! (audio lets go, or the disk thread finds it untouched for STALE) RELEASING -> (the disk thread clears it) FREE.
//! Only the one disk thread writes pages or frees slots, so a slot is never re-claimed under a page being written.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Frames per page, pages per slot, and slots (playing streamed zones across every instance in the process).
pub const PAGE: usize = 4096;
pub const PAGES: usize = 8;
pub const SLOTS: usize = 128;
/// Seconds of each streamed sample kept in memory: what plays while the first pages load.
pub const HEAD_S: f64 = 0.25;
/// A slot the audio thread stopped reading for this long is freed (a voice dropped without letting go).
const STALE: Duration = Duration::from_secs(5);
/// Offline renders wait for pages; past this, a page counts as missing.
const WAIT_MAX: Duration = Duration::from_secs(10);

const FREE: u8 = 0;
const CLAIMING: u8 = 1;
const ACTIVE: u8 = 2;
const RELEASING: u8 = 3;

/// Where a streamed sample's frames are in its file.
pub(crate) struct Src {
    pub path: PathBuf,
    pub data_offset: u64,
    pub tag: u16,
    pub bits: u16,
    pub nch: usize,
    pub frames: usize,
    pub resident: usize,
}

struct Slot {
    state: AtomicU8,
    gen: AtomicU32,
    key: AtomicU32,
    want: AtomicU64,
    touched: AtomicU64,
    loaded: [AtomicU64; PAGES],
    data: [Box<[AtomicU32]>; 2],
}

/// A claim on a slot, as the audio thread holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Handle {
    idx: u16,
    gen: u32,
}

pub struct Pool {
    slots: Vec<Slot>,
    srcs: Mutex<HashMap<u32, Arc<Src>>>,
    next_key: AtomicU32,
    /// pages the audio thread needed before they arrived (heard as a gap)
    pub underruns: AtomicU64,
}

#[inline]
fn pack(gen: u32, q: u64) -> u64 {
    ((gen as u64) << 32) | (q + 1)
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// The process-wide pool (its disk thread starts with it).
pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| {
        std::thread::Builder::new()
            .name("mcpsynth-disk".into())
            .spawn(|| {
                let p = loop {
                    if let Some(p) = POOL.get() {
                        break p;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                };
                p.run();
            })
            .expect("disk thread");
        let zeros = || (0..PAGES * PAGE).map(|_| AtomicU32::new(0)).collect::<Vec<_>>().into_boxed_slice();
        Pool {
            slots: (0..SLOTS)
                .map(|_| Slot {
                    state: AtomicU8::new(FREE),
                    gen: AtomicU32::new(0),
                    key: AtomicU32::new(0),
                    want: AtomicU64::new(0),
                    touched: AtomicU64::new(0),
                    loaded: std::array::from_fn(|_| AtomicU64::new(0)),
                    data: [zeros(), zeros()],
                })
                .collect(),
            srcs: Mutex::new(HashMap::new()),
            next_key: AtomicU32::new(1),
            underruns: AtomicU64::new(0),
        }
    })
}

impl Pool {
    /// Register a streamed sample (not on the audio thread); returns its key.
    pub(crate) fn register(&self, src: Src) -> u32 {
        let key = self.next_key.fetch_add(1, Relaxed);
        self.srcs.lock().unwrap_or_else(|e| e.into_inner()).insert(key, Arc::new(src));
        key
    }

    /// Audio thread: claim a slot for a zone starting at `frame`. None when every slot is busy (the zone then plays
    /// its head and goes quiet).
    pub fn claim(&self, key: u32, frame: usize, resident: usize) -> Option<Handle> {
        for (i, s) in self.slots.iter().enumerate() {
            if s.state.load(Relaxed) == FREE && s.state.compare_exchange(FREE, CLAIMING, Acquire, Relaxed).is_ok() {
                let gen = s.gen.load(Relaxed).wrapping_add(1);
                s.gen.store(gen, Relaxed);
                s.key.store(key, Relaxed);
                s.want.store((frame.saturating_sub(resident) / PAGE) as u64, Relaxed);
                s.touched.store(0, Relaxed);
                s.state.store(ACTIVE, Release);
                return Some(Handle { idx: i as u16, gen });
            }
        }
        None
    }

    /// Audio thread: the zone is done with its slot.
    pub fn release(&self, h: Handle) {
        let s = &self.slots[h.idx as usize];
        if s.gen.load(Relaxed) == h.gen {
            let _ = s.state.compare_exchange(ACTIVE, RELEASING, Release, Relaxed);
        }
    }

    /// Audio thread: playback is at `frame` (sets which pages to load next, and shows the slot is in use).
    #[inline]
    pub fn touch(&self, h: Handle, frame: usize, resident: usize) {
        let s = &self.slots[h.idx as usize];
        s.want.store((frame.saturating_sub(resident) / PAGE) as u64, Relaxed);
        s.touched.fetch_add(1, Relaxed);
    }

    /// Audio thread: channel c of frame k (>= resident), if its page has arrived.
    #[inline]
    pub fn get(&self, h: Handle, c: usize, k: usize, resident: usize) -> Option<f32> {
        let s = &self.slots[h.idx as usize];
        let rel = k - resident;
        let q = (rel / PAGE) as u64;
        let r = (q as usize) % PAGES;
        if s.loaded[r].load(Acquire) != pack(h.gen, q) {
            return None;
        }
        Some(f32::from_bits(s.data[c][r * PAGE + rel % PAGE].load(Relaxed)))
    }

    /// As `get`; offline renders (`wait`) wait for the page instead of reading silence.
    #[inline]
    pub fn frame(&self, h: Handle, c: usize, k: usize, resident: usize, wait: bool) -> f32 {
        if let Some(v) = self.get(h, c, k, resident) {
            return v;
        }
        if wait {
            let t0 = Instant::now();
            while t0.elapsed() < WAIT_MAX {
                std::thread::sleep(Duration::from_micros(20));
                if let Some(v) = self.get(h, c, k, resident) {
                    return v;
                }
            }
        }
        self.underruns.fetch_add(1, Relaxed);
        0.0
    }

    fn run(&self) {
        let mut files: HashMap<u32, File> = HashMap::new();
        let mut seen: Vec<(u32, u64, Instant)> = vec![(0, 0, Instant::now()); SLOTS];
        let mut buf: Vec<u8> = Vec::new();
        loop {
            let mut busy = false;
            for (i, s) in self.slots.iter().enumerate() {
                match s.state.load(Acquire) {
                    RELEASING => {
                        for l in &s.loaded {
                            l.store(0, Relaxed);
                        }
                        s.state.store(FREE, Release);
                    }
                    ACTIVE => {
                        let (g, t) = (s.gen.load(Relaxed), s.touched.load(Relaxed));
                        if seen[i].0 != g || seen[i].1 != t {
                            seen[i] = (g, t, Instant::now());
                        } else if seen[i].2.elapsed() > STALE {
                            let _ = s.state.compare_exchange(ACTIVE, RELEASING, Relaxed, Relaxed);
                        }
                    }
                    _ => {}
                }
            }
            // the most urgent pages first: every slot's next page, then the one after, ...
            for d in 0..(PAGES - 1) as u64 {
                for s in &self.slots {
                    if s.state.load(Acquire) != ACTIVE {
                        continue;
                    }
                    let gen = s.gen.load(Relaxed);
                    let key = s.key.load(Relaxed);
                    let q = s.want.load(Relaxed) + d;
                    let r = (q as usize) % PAGES;
                    if s.loaded[r].load(Relaxed) == pack(gen, q) {
                        continue;
                    }
                    let Some(src) = self.srcs.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() else { continue };
                    let start = src.resident + q as usize * PAGE;
                    if start >= src.frames {
                        continue;
                    }
                    let n = PAGE.min(src.frames - start);
                    if !files.contains_key(&key) {
                        match File::open(&src.path) {
                            Ok(f) => {
                                files.insert(key, f);
                            }
                            Err(_) => continue,
                        }
                    }
                    let f = files.get_mut(&key).unwrap();
                    let bps = src.bits as usize / 8;
                    let fb = bps * src.nch;
                    buf.resize(n * fb, 0);
                    if f.seek(SeekFrom::Start(src.data_offset + (start * fb) as u64)).is_err() || f.read_exact(&mut buf).is_err() {
                        continue;
                    }
                    for j in 0..n {
                        for c in 0..src.nch.min(2) {
                            let o = j * fb + c * bps;
                            let v = crate::samples::decode(src.tag, src.bits, &buf[o..o + bps]).unwrap_or(0.0);
                            s.data[c][r * PAGE + j].store(v.to_bits(), Relaxed);
                        }
                    }
                    s.loaded[r].store(pack(gen, q), Release);
                    busy = true;
                }
            }
            if !busy {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}
