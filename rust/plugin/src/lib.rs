//! McpSynth plugin: plays patches the agent writes into this instance's test bin.
//!
//! Threads:
//! - audio: renders `Synth`; receives compiled patches through a lock-free ring, returns old ones the same way.
//! - worker: heartbeat (instance.json), polls library/test folders, compiles patches when the loaded patch or
//!   sample rate changes. It is the only thread that compiles, so compiling never blocks the GUI or audio.
//! - GUI (editor.rs): reads the worker's snapshot, performs user actions (load / save / reject / rename).

mod community;
mod editor;
mod focus;
pub mod protocol;

use mcpsynth_core::{compile, CompiledPatch, Patch, Synth};
use nih_plug::prelude::*;
use nih_plug_egui::EguiState;
use protocol::{Entry, Loaded};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const INIT_PATCH: &str = r#"{
  "name": "Init",
  "description": "Default patch: a single saw. Ask your agent to send presets to this instance.",
  "oscillators": [{"type": "va", "wave": "saw", "unison": {"voices": 3, "detune_cents": 12, "spread": 0.6}}],
  "envelopes": {"amp": {"attack_s": 0.01, "decay_s": 0.4, "sustain": 0.7, "release_s": 0.4}}
}"#;

/// Stored in the DAW project.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PersistState {
    pub instance_id: String,
    pub instance_name: String,
    /// The loaded patch itself, so the project recalls its sound even if files change.
    pub patch_json: String,
    pub loaded: Loaded,
}

/// What the worker last saw on disk, for the GUI.
#[derive(Default, Clone)]
pub struct Snapshot {
    /// library presets; `file` is the path relative to the library ("pads/dark.json")
    pub library: Vec<Entry>,
    /// library folders, relative paths, including empty ones
    pub folders: Vec<String>,
    pub test: Vec<Entry>,
    pub unsupported: Vec<String>,
    pub error: Option<String>,
    /// the loaded preset's macro knobs (Macro 1..4 parameters): name and the position it starts at
    pub macros: Vec<(String, f32)>,
}

pub struct Shared {
    pub persist: Arc<RwLock<PersistState>>,
    pub snapshot: Mutex<Snapshot>,
    /// set by the GUI after an action, so the worker refreshes immediately
    pub dirty: AtomicBool,
    sample_rate: AtomicU32,
    stop: AtomicBool,
    /// current Macro 1..4 positions (f32 bits), stored by the audio thread for the worker and the GUI
    macro_values: [AtomicU32; 4],
}

impl Shared {
    pub fn macro_values(&self) -> [f32; 4] {
        std::array::from_fn(|i| f32::from_bits(self.macro_values[i].load(Ordering::Relaxed)))
    }
}

#[derive(Params)]
pub struct SynthParams {
    #[persist = "editor-state"]
    pub editor_state: Arc<EguiState>,
    #[persist = "mcpsynth-state"]
    pub state: Arc<RwLock<PersistState>>,
    #[id = "volume"]
    pub volume: FloatParam,
    // macro knobs: each preset names and wires its own (patch "macros"); the host sees generic names
    #[id = "macro1"]
    pub macro1: FloatParam,
    #[id = "macro2"]
    pub macro2: FloatParam,
    #[id = "macro3"]
    pub macro3: FloatParam,
    #[id = "macro4"]
    pub macro4: FloatParam,
}

impl SynthParams {
    pub fn macros(&self) -> [&FloatParam; 4] {
        [&self.macro1, &self.macro2, &self.macro3, &self.macro4]
    }
}

/// A macro knob; `poly` = its polyphonic modulation id (CLAP hosts can move it per voice).
/// Polyphony: voices the engine runs.
const VOICES: usize = 32;

fn macro_param(name: &str, poly: u32) -> FloatParam {
    FloatParam::new(name, 0.5, FloatRange::Linear { min: 0.0, max: 1.0 })
        .with_poly_modulation_id(poly)
        .with_unit(" %")
        .with_value_to_string(formatters::v2s_f32_percentage(0))
        .with_string_to_value(formatters::s2v_f32_percentage())
}

impl Default for SynthParams {
    fn default() -> Self {
        Self {
            editor_state: EguiState::from_size(760, 460),
            state: Arc::new(RwLock::new(PersistState::default())),
            volume: FloatParam::new(
                "Volume",
                util::db_to_gain(0.0),
                FloatRange::Skewed { min: util::db_to_gain(-36.0), max: util::db_to_gain(12.0), factor: FloatRange::gain_skew_factor(-36.0, 12.0) },
            )
            .with_smoother(SmoothingStyle::Logarithmic(30.0))
            .with_unit(" dB")
            .with_value_to_string(formatters::v2s_f32_gain_to_db(1))
            .with_string_to_value(formatters::s2v_f32_gain_to_db()),
            macro1: macro_param("Macro 1", 0),
            macro2: macro_param("Macro 2", 1),
            macro3: macro_param("Macro 3", 2),
            macro4: macro_param("Macro 4", 3),
        }
    }
}

type PatchBox = Box<CompiledPatch>;

pub struct McpSynth {
    params: Arc<SynthParams>,
    shared: Arc<Shared>,
    synth: Synth,
    patch_rx: rtrb::Consumer<PatchBox>,
    trash_tx: rtrb::Producer<PatchBox>,
    worker_ends: Option<(rtrb::Producer<PatchBox>, rtrb::Consumer<PatchBox>)>,
    worker: Option<JoinHandle<()>>,
    /// latency last reported to the host (samples)
    latency: u32,
    /// the sidechain input's peak per sample (sized to the host's largest buffer in initialize)
    key: Vec<f32>,
    /// the sidechain input's audio, left and right (live granular oscillators record it)
    inp: [Vec<f32>; 2],
}

impl Default for McpSynth {
    fn default() -> Self {
        let params = Arc::new(SynthParams::default());
        let shared = Arc::new(Shared {
            persist: params.state.clone(),
            snapshot: Mutex::new(Snapshot::default()),
            dirty: AtomicBool::new(true),
            sample_rate: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            macro_values: Default::default(),
        });
        let (patch_tx, patch_rx) = rtrb::RingBuffer::new(8);
        let (trash_tx, trash_rx) = rtrb::RingBuffer::new(32);
        Self {
            params,
            shared,
            synth: Synth::new(48000.0, VOICES),
            patch_rx,
            trash_tx,
            worker_ends: Some((patch_tx, trash_rx)),
            worker: None,
            latency: 0,
            key: Vec::new(),
            inp: [Vec::new(), Vec::new()],
        }
    }
}

impl Drop for McpSynth {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

fn worker_loop(shared: Arc<Shared>, mut patch_tx: rtrb::Producer<PatchBox>, mut trash_rx: rtrb::Consumer<PatchBox>) {
    let mut lib_cache = protocol::FolderCache::default();
    let mut test_cache = protocol::FolderCache::default();
    let mut compiled_key: Option<(u64, u32)> = None; // (hash of patch json, sample rate bits)
    let mut last_poll = Instant::now() - Duration::from_secs(10);
    let mut last_beat = Instant::now() - Duration::from_secs(10);
    let mut unsupported: Vec<String> = Vec::new();
    let mut error: Option<String> = None;
    let mut macro_names: Vec<(String, f32)> = Vec::new();
    // the compiled patch with its macro start values left out: a change to only those needs no recompile
    let mut compiled_shape: Option<serde_json::Value> = None;

    // identity: keep the id/name from the project, or create them
    {
        let mut p = shared.persist.write().unwrap();
        if p.instance_id.is_empty() {
            p.instance_id = protocol::new_instance_id();
        }
        if p.instance_name.is_empty() {
            p.instance_name = protocol::free_name(&p.instance_id);
        }
        if p.patch_json.is_empty() {
            p.patch_json = INIT_PATCH.to_string();
            p.loaded = Loaded { name: "Init".into(), source: "project".into(), file: String::new() };
        }
    }

    while !shared.stop.load(Ordering::Relaxed) {
        // drop patches the audio thread is done with (never on the audio thread)
        while trash_rx.pop().is_ok() {}

        let sr_bits = shared.sample_rate.load(Ordering::Relaxed);
        let (json, id, name, loaded) = {
            let p = shared.persist.read().unwrap();
            (p.patch_json.clone(), p.instance_id.clone(), p.instance_name.clone(), p.loaded.clone())
        };

        // compile when the patch or the sample rate changed
        if sr_bits != 0 {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            json.hash(&mut h);
            let key = (h.finish(), sr_bits);
            if compiled_key != Some(key) {
                let shape = macro_free_shape(&json);
                if shape.is_some() && shape == compiled_shape {
                    // only the knobs' start values changed (saved from the GUI): keep the running patch
                    if let Ok(patch) = Patch::from_json(&json) {
                        macro_names = patch.macros.iter().take(4).map(|m| (m.name.clone(), m.value as f32)).collect();
                    }
                    compiled_key = Some(key);
                    shared.dirty.store(true, Ordering::Relaxed);
                    continue;
                }
                match Patch::parse(&json) {
                    Ok(patch) => {
                        let c = compile(patch, f32::from_bits(sr_bits));
                        unsupported = c.unsupported.clone();
                        macro_names = c.patch.macros.iter().take(4).map(|m| (m.name.clone(), m.value as f32)).collect();
                        error = None;
                        if patch_tx.push(Box::new(c)).is_ok() {
                            compiled_key = Some(key);
                            compiled_shape = shape;
                        }
                    }
                    Err(e) => {
                        error = Some(format!("can't read patch: {e}"));
                        compiled_key = Some(key);
                    }
                }
                shared.dirty.store(true, Ordering::Relaxed);
            }
        }

        let dirty = shared.dirty.swap(false, Ordering::Relaxed);
        if dirty || last_poll.elapsed() >= Duration::from_millis(400) {
            last_poll = Instant::now();
            let (library, folders) = lib_cache.list_tree(&protocol::library_dir());
            let test = test_cache.list(&protocol::test_dir(&id));
            if dirty || last_beat.elapsed() >= Duration::from_secs(2) {
                last_beat = Instant::now();
                let file = protocol::InstanceFile {
                    id: &id,
                    name: &name,
                    pid: std::process::id(),
                    heartbeat_unix: protocol::now_unix(),
                    sample_rate: f32::from_bits(sr_bits),
                    loaded: &loaded,
                    unsupported: &unsupported,
                    test: &test,
                    macros: {
                        let now = shared.macro_values();
                        macro_names
                            .iter()
                            .zip(now)
                            .map(|((name, preset), v)| protocol::MacroState { name: name.clone(), value: v, preset_value: *preset })
                            .collect()
                    },
                };
                if let Ok(s) = serde_json::to_string_pretty(&file) {
                    let _ = std::fs::create_dir_all(protocol::test_dir(&id));
                    let _ = protocol::write_atomic(&protocol::instance_dir(&id).join("instance.json"), &s);
                }
            }
            *shared.snapshot.lock().unwrap() = Snapshot { library, folders, test, unsupported: unsupported.clone(), error: error.clone(), macros: macro_names.clone() };
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// A patch's JSON with every macro `value` removed, to tell "only the knob start values changed" apart.
fn macro_free_shape(json: &str) -> Option<serde_json::Value> {
    let mut v: serde_json::Value = serde_json::from_str(json).ok()?;
    if let Some(ms) = v.get_mut("macros").and_then(|m| m.as_array_mut()) {
        for m in ms {
            if let Some(o) = m.as_object_mut() {
                o.remove("value");
            }
        }
    }
    Some(v)
}

impl Plugin for McpSynth {
    const NAME: &'static str = "McpSynth";
    const VENDOR: &'static str = "McpSynth";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    // a stereo sidechain input keys compressors with `sidechain: true` (route a kick track to it); hosts that
    // refuse aux inputs get the second layout
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: None,
            main_output_channels: NonZeroU32::new(2),
            aux_input_ports: &[new_nonzero_u32(2)],
            names: PortNames { aux_inputs: &["Sidechain"], ..PortNames::const_default() },
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: None,
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
    ];
    // MidiCCs: pitch bend, mod wheel, sustain pedal, channel pressure
    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        editor::create(self.params.clone(), self.shared.clone())
    }

    fn initialize(&mut self, _layout: &AudioIOLayout, config: &BufferConfig, ctx: &mut impl InitContext<Self>) -> bool {
        self.synth = Synth::new(config.sample_rate, VOICES);
        ctx.set_current_voice_capacity(VOICES as u32);
        self.key = vec![0.0; config.max_buffer_size as usize];
        self.inp = [vec![0.0; config.max_buffer_size as usize], vec![0.0; config.max_buffer_size as usize]];
        // drop whatever is queued for the old sample rate; the worker recompiles on the rate change
        while self.patch_rx.pop().is_ok() {}
        self.shared.sample_rate.store(config.sample_rate.to_bits(), Ordering::Relaxed);
        if self.worker.is_none() {
            if let Some((tx, rx)) = self.worker_ends.take() {
                let shared = self.shared.clone();
                self.worker = std::thread::Builder::new()
                    .name("mcpsynth-worker".into())
                    .spawn(move || worker_loop(shared, tx, rx))
                    .ok();
            }
        }
        true
    }

    fn reset(&mut self) {
        self.synth.all_notes_off();
    }

    fn process(&mut self, buffer: &mut Buffer, aux: &mut AuxiliaryBuffers, context: &mut impl ProcessContext<Self>) -> ProcessStatus {
        while let Ok(p) = self.patch_rx.pop() {
            if let Some(old) = self.synth.set_patch(p) {
                if let Err(rtrb::PushError::Full(old)) = self.trash_tx.push(old) {
                    std::mem::forget(old); // never free on the audio thread; trash is drained every 50 ms
                }
            }
        }

        let m = self.params.macros().map(|p| p.value());
        self.synth.set_macros(m);
        for (a, v) in self.shared.macro_values.iter().zip(m) {
            a.store(v.to_bits(), Ordering::Relaxed);
        }
        let transport = context.transport();
        if let Some(bpm) = transport.tempo {
            self.synth.set_tempo(bpm); // synced LFOs and delays follow the song tempo
        }
        // while the song plays, synced LFOs lock to its bars
        self.synth.set_transport(if transport.playing { transport.pos_beats() } else { None });

        let len = buffer.samples();
        // the sidechain's peak per sample (stereo-linked, as the compressor's own detector); none connected = silence
        let has_key = match aux.inputs.first_mut() {
            Some(sc) if len <= self.key.len() => {
                let ch = sc.as_slice_immutable();
                for i in 0..len {
                    self.key[i] = ch.iter().fold(0.0f32, |m, c| m.max(c.get(i).map_or(0.0, |v| v.abs())));
                }
                // its audio too (mono: both sides)
                for (c, buf) in self.inp.iter_mut().enumerate() {
                    if let Some(src) = ch.get(c).or(ch.first()) {
                        let m = len.min(src.len());
                        buf[..m].copy_from_slice(&src[..m]);
                        buf[m..len].fill(0.0);
                    } else {
                        buf[..len].fill(0.0);
                    }
                }
                true
            }
            _ => false,
        };
        let channels = buffer.as_slice();
        let (left, right) = channels.split_at_mut(1);
        let (l, r) = (&mut *left[0], &mut *right[0]);

        let mut next = context.next_event();
        let mut pos = 0;
        while pos < len {
            while let Some(ev) = next {
                if ev.timing() as usize > pos {
                    break;
                }
                match ev {
                    // MPE: channel 1 (0 here) speaks for the whole keyboard, channels 2-16 for the notes on them
                    NoteEvent::NoteOn { note, velocity, channel, voice_id, .. } => {
                        self.synth.note_on_vid(note, velocity, channel, voice_id)
                    }
                    // release velocity; keyboards that don't measure it send 0 or 64: both mean "normal"
                    NoteEvent::NoteOff { note, velocity, .. } => {
                        self.synth.note_off_vel(note, if velocity > 0.0 { velocity } else { 0.5 })
                    }
                    // CLAP polyphonic modulation of the macro knobs (ids 0-3)
                    NoteEvent::PolyModulation { voice_id, poly_modulation_id, normalized_offset, .. } => {
                        self.synth.poly_modulate(voice_id, poly_modulation_id as usize, normalized_offset)
                    }
                    NoteEvent::MidiPitchBend { value, channel, .. } => self.synth.channel_bend(channel, value * 2.0 - 1.0),
                    NoteEvent::MidiChannelPressure { pressure, channel, .. } => self.synth.channel_pressure(channel, pressure),
                    NoteEvent::MidiCC { cc: 74, value, channel, .. } => self.synth.channel_slide(channel, value),
                    // per-note: poly aftertouch and the host's note expressions (CLAP / VST3, MIDI 2.0 per-note)
                    NoteEvent::PolyPressure { note, pressure, .. } => self.synth.note_pressure(note, pressure),
                    NoteEvent::PolyBrightness { note, brightness, .. } => self.synth.note_slide(note, brightness),
                    NoteEvent::PolyVolume { note, gain, .. } => self.synth.note_volume(note, gain),
                    NoteEvent::PolyPan { note, pan, .. } => self.synth.note_pan(note, pan),
                    NoteEvent::PolyTuning { note, tuning, .. } => self.synth.set_note_tuning(note, tuning),
                    NoteEvent::MidiCC { cc: 1, value, .. } => self.synth.set_mod_wheel(value),
                    NoteEvent::MidiCC { cc: 64, value, .. } => self.synth.set_sustain(value >= 0.5),
                    NoteEvent::MidiCC { cc: 120 | 123, .. } => self.synth.all_notes_off(),
                    _ => {}
                }
                next = context.next_event();
            }
            let end = next.map(|e| (e.timing() as usize).min(len)).unwrap_or(len).max(pos + 1);
            let key: &[f32] = if has_key { &self.key[pos..end] } else { &[] };
            let inp: [&[f32]; 2] = if has_key { [&self.inp[0][pos..end], &self.inp[1][pos..end]] } else { [&[], &[]] };
            self.synth.process_io(&mut l[pos..end], &mut r[pos..end], key, inp);
            // tell the host which voices ended (it frees their polyphonic modulation)
            self.synth.take_ended(|vid, channel, note, t| {
                let timing = (pos + t as usize).min(len - 1) as u32;
                context.send_event(NoteEvent::VoiceTerminated { timing, voice_id: Some(vid), channel, note });
            });
            pos = end;
        }
        // distortion's oversampling delays the sound: tell the host, so it can line the track up
        let lat = self.synth.latency_samples();
        if lat != self.latency {
            self.latency = lat;
            context.set_latency_samples(lat);
        }
        // patches replaced during this buffer (after a preset-switch fade) go to the worker to be dropped
        while let Some(old) = self.synth.take_retired() {
            if let Err(rtrb::PushError::Full(old)) = self.trash_tx.push(old) {
                std::mem::forget(old);
            }
        }

        for i in 0..len {
            let g = self.params.volume.smoothed.next();
            l[i] *= g;
            r[i] *= g;
        }
        ProcessStatus::Normal
    }
}

impl ClapPlugin for McpSynth {
    const CLAP_ID: &'static str = "org.mcpsynth.synth";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("Agent-programmable synthesizer");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[ClapFeature::Instrument, ClapFeature::Synthesizer, ClapFeature::Stereo];
    // the macro knobs can be modulated per voice (Bitwig and other CLAP hosts)
    const CLAP_POLY_MODULATION_CONFIG: Option<PolyModulationConfig> =
        Some(PolyModulationConfig { max_voice_capacity: VOICES as u32, supports_overlapping_voices: false });
}

impl Vst3Plugin for McpSynth {
    const VST3_CLASS_ID: [u8; 16] = *b"McpSynthAgentSy1";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Instrument, Vst3SubCategory::Synth];
}

/// Run the real worker without a host (for the headless end-to-end test in examples/headless.rs).
#[doc(hidden)]
pub fn spawn_headless_worker(sample_rate: f32) -> (Arc<Shared>, rtrb::Consumer<Box<CompiledPatch>>, JoinHandle<()>) {
    let persist = Arc::new(RwLock::new(PersistState::default()));
    let shared = Arc::new(Shared {
        persist,
        snapshot: Mutex::new(Snapshot::default()),
        dirty: AtomicBool::new(true),
        sample_rate: AtomicU32::new(sample_rate.to_bits()),
        stop: AtomicBool::new(false),
        macro_values: Default::default(),
    });
    let (tx, rx) = rtrb::RingBuffer::new(8);
    let (_trash_tx, trash_rx) = rtrb::RingBuffer::new(8);
    let s2 = shared.clone();
    let h = std::thread::spawn(move || worker_loop(s2, tx, trash_rx));
    (shared, rx, h)
}

#[doc(hidden)]
pub fn stop_worker(shared: &Shared) {
    shared.stop.store(true, Ordering::Relaxed);
}

nih_export_clap!(McpSynth);
nih_export_vst3!(McpSynth);
