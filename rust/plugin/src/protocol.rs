//! The file protocol shared with the agent (see docs/PLUGIN_PLAN.md).
//!
//! ~/.mcpsynth/library/*.json                 saved presets (left list)
//! ~/.mcpsynth/instances/<id>/instance.json   heartbeat + state, written by this plugin
//! ~/.mcpsynth/instances/<id>/test/*.json     test bin (right list), written by the agent
//! ~/.mcpsynth/instances/<id>/rejected/*.json presets the user rejected (feedback for the agent)

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const ALIVE_SECS: u64 = 10;

pub fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("MCPSYNTH_DATA") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_else(|| ".".into());
    PathBuf::from(home).join(".mcpsynth")
}

pub fn library_dir() -> PathBuf {
    data_dir().join("library")
}

pub fn instance_dir(id: &str) -> PathBuf {
    data_dir().join("instances").join(id)
}

pub fn test_dir(id: &str) -> PathBuf {
    instance_dir(id).join("test")
}

pub fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn new_instance_id() -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let x = (t as u64) ^ ((std::process::id() as u64) << 32) ^ (&t as *const _ as u64);
    // splitmix64 for a well-mixed id
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    format!("{:012x}", (z ^ (z >> 31)) & 0xFFFF_FFFF_FFFF)
}

/// Write via temp file + rename so readers never see a partial file.
pub fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, contents)?;
    std::fs::rename(&tmp, path)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    pub file: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Deserialize)]
struct PatchMeta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: String,
    #[serde(default)]
    tags: Vec<String>,
}

/// Lists a folder of patch files, re-parsing only files whose modification time changed.
#[derive(Default)]
pub struct FolderCache {
    cache: HashMap<PathBuf, (SystemTime, Entry)>,
}

impl FolderCache {
    pub fn list(&mut self, dir: &Path) -> Vec<Entry> {
        let mut out = Vec::new();
        let mut seen = Vec::new();
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) != Some("json") {
                    continue;
                }
                let Ok(mtime) = e.metadata().and_then(|m| m.modified()) else { continue };
                seen.push(p.clone());
                if let Some((t, entry)) = self.cache.get(&p) {
                    if *t == mtime {
                        out.push(entry.clone());
                        continue;
                    }
                }
                let file = p.file_name().unwrap().to_string_lossy().to_string();
                let stem = p.file_stem().unwrap().to_string_lossy().to_string();
                let entry = match std::fs::read_to_string(&p).ok().and_then(|s| serde_json::from_str::<PatchMeta>(&s).ok()) {
                    Some(m) => Entry { file, name: m.name.unwrap_or(stem), description: m.description, tags: m.tags },
                    None => Entry { file, name: format!("{stem} (unreadable)"), description: String::new(), tags: vec![] },
                };
                self.cache.insert(p, (mtime, entry.clone()));
                out.push(entry);
            }
        }
        self.cache.retain(|p, _| seen.contains(p));
        out.sort_by(|a, b| a.file.cmp(&b.file));
        out
    }
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in s.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    let out = out.trim_end_matches('-').to_string();
    if out.is_empty() { "untitled".into() } else { out.chars().take(60).collect() }
}

/// Move a test-bin preset into the library, named after the patch. Returns the new file name.
pub fn save_to_library(instance_id: &str, file: &str, patch_name: &str) -> std::io::Result<String> {
    let src = test_dir(instance_id).join(file);
    let lib = library_dir();
    std::fs::create_dir_all(&lib)?;
    let base = slugify(patch_name);
    let mut name = format!("{base}.json");
    let mut i = 2;
    while lib.join(&name).exists() {
        name = format!("{base}-{i}.json");
        i += 1;
    }
    std::fs::rename(&src, lib.join(&name)).or_else(|_| {
        // different filesystems: copy + delete
        std::fs::copy(&src, lib.join(&name))?;
        std::fs::remove_file(&src)
    })?;
    Ok(name)
}

/// Move a test-bin preset to rejected/ (kept so the agent can learn what was rejected).
pub fn reject(instance_id: &str, file: &str) -> std::io::Result<()> {
    let dir = instance_dir(instance_id).join("rejected");
    std::fs::create_dir_all(&dir)?;
    std::fs::rename(test_dir(instance_id).join(file), dir.join(file))
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Loaded {
    pub name: String,
    /// "test", "library" or "project" (restored from the DAW project / built-in)
    pub source: String,
    pub file: String,
}

#[derive(Serialize)]
pub struct InstanceFile<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub pid: u32,
    pub heartbeat_unix: u64,
    pub sample_rate: f32,
    pub loaded: &'a Loaded,
    pub unsupported: &'a [String],
    pub test: &'a [Entry],
}

#[derive(Deserialize)]
struct OtherInstance {
    #[serde(default)]
    name: String,
    #[serde(default)]
    heartbeat_unix: u64,
}

/// Names of other instances that are alive (heartbeat within ALIVE_SECS).
pub fn alive_names(except_id: &str) -> Vec<String> {
    let mut out = Vec::new();
    let now = now_unix();
    if let Ok(rd) = std::fs::read_dir(data_dir().join("instances")) {
        for e in rd.flatten() {
            if e.file_name().to_string_lossy() == except_id {
                continue;
            }
            let Ok(s) = std::fs::read_to_string(e.path().join("instance.json")) else { continue };
            if let Ok(o) = serde_json::from_str::<OtherInstance>(&s) {
                if now.saturating_sub(o.heartbeat_unix) < ALIVE_SECS {
                    out.push(o.name);
                }
            }
        }
    }
    out
}

/// Lowest free "synth N".
pub fn free_name(except_id: &str) -> String {
    let taken = alive_names(except_id);
    (1..).map(|n| format!("synth {n}")).find(|n| !taken.contains(n)).unwrap()
}
