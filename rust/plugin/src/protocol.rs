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
    // the same folder as Python's Path.home(): USERPROFILE on Windows (HOME there may be a Git Bash/MSYS one)
    let order = if cfg!(windows) { ["USERPROFILE", "HOME"] } else { ["HOME", "USERPROFILE"] };
    let home = order.iter().find_map(std::env::var_os).unwrap_or_else(|| ".".into());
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
    /// Patch files directly in `dir` (the test bin). `Entry.file` is the file name.
    pub fn list(&mut self, dir: &Path) -> Vec<Entry> {
        let mut seen = Vec::new();
        let mut out = Vec::new();
        self.scan(dir, "", false, &mut seen, &mut out, &mut Vec::new());
        self.cache.retain(|p, _| seen.contains(p));
        out.sort_by(|a, b| a.file.cmp(&b.file));
        out
    }

    /// The library tree: every patch below `dir` (`Entry.file` = relative path with '/', e.g. "pads/dark.json")
    /// and every folder (relative paths, including empty ones). Hidden folders (".trash") are skipped.
    pub fn list_tree(&mut self, dir: &Path) -> (Vec<Entry>, Vec<String>) {
        let mut seen = Vec::new();
        let mut out = Vec::new();
        let mut folders = Vec::new();
        self.scan(dir, "", true, &mut seen, &mut out, &mut folders);
        self.cache.retain(|p, _| seen.contains(p));
        out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()).then(a.file.cmp(&b.file)));
        folders.sort_by_key(|f| f.to_lowercase());
        (out, folders)
    }

    fn scan(&mut self, dir: &Path, prefix: &str, recurse: bool, seen: &mut Vec<PathBuf>, out: &mut Vec<Entry>, folders: &mut Vec<String>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let fname = e.file_name().to_string_lossy().to_string();
            if fname.starts_with('.') {
                continue;
            }
            let rel = format!("{prefix}{fname}");
            if p.is_dir() {
                if recurse {
                    folders.push(rel.clone());
                    self.scan(&p, &format!("{rel}/"), true, seen, out, folders);
                }
                continue;
            }
            if p.extension().and_then(|x| x.to_str()) != Some("json") {
                continue;
            }
            let Ok(mtime) = e.metadata().and_then(|m| m.modified()) else { continue };
            seen.push(p.clone());
            if let Some((t, entry)) = self.cache.get(&p) {
                if *t == mtime && entry.file == rel {
                    out.push(entry.clone());
                    continue;
                }
            }
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let entry = match std::fs::read_to_string(&p).ok().and_then(|s| serde_json::from_str::<PatchMeta>(&s).ok()) {
                Some(m) => Entry { file: rel, name: m.name.unwrap_or(stem), description: m.description, tags: m.tags },
                None => Entry { file: rel, name: format!("{stem} (unreadable)"), description: String::new(), tags: vec![] },
            };
            self.cache.insert(p, (mtime, entry.clone()));
            out.push(entry);
        }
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

fn io_err(msg: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Other, msg.into())
}

/// Parent folder of a library-relative path ("" = library root).
pub fn parent_of(rel: &str) -> &str {
    rel.rsplit_once('/').map(|(p, _)| p).unwrap_or("")
}

/// Last component of a library-relative path.
pub fn base_of(rel: &str) -> &str {
    rel.rsplit_once('/').map(|(_, b)| b).unwrap_or(rel)
}

fn join_rel(folder: &str, name: &str) -> String {
    if folder.is_empty() { name.to_string() } else { format!("{folder}/{name}") }
}

/// A free "<slug>.json" (or "<slug>-2.json", ...) inside `folder` of the library. Returns the relative path.
fn free_preset_path(folder: &str, patch_name: &str) -> String {
    let lib = library_dir();
    let base = slugify(patch_name);
    let mut rel = join_rel(folder, &format!("{base}.json"));
    let mut i = 2;
    while lib.join(&rel).exists() {
        rel = join_rel(folder, &format!("{base}-{i}.json"));
        i += 1;
    }
    rel
}

fn move_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::rename(src, dst).or_else(|_| {
        // different filesystems: copy + delete
        std::fs::copy(src, dst)?;
        std::fs::remove_file(src)
    })
}

/// Copy a preset file (e.g. a downloaded community preset) into the library root. Returns the new relative path.
pub fn import_to_library(src: &Path, patch_name: &str) -> std::io::Result<String> {
    std::fs::create_dir_all(library_dir())?;
    let rel = free_preset_path("", patch_name);
    std::fs::copy(src, library_dir().join(&rel))?;
    Ok(rel)
}

/// Move a test-bin preset into the library root, named after the patch. Returns the new relative path.
/// A preset with the same name may already exist (the GUI warns first); both are kept.
pub fn save_to_library(instance_id: &str, file: &str, patch_name: &str) -> std::io::Result<String> {
    std::fs::create_dir_all(library_dir())?;
    let rel = free_preset_path("", patch_name);
    move_file(&test_dir(instance_id).join(file), &library_dir().join(&rel))?;
    Ok(rel)
}

/// A user-typed folder name: one path component, not hidden, no separators.
fn check_folder_name(name: &str) -> std::io::Result<&str> {
    let n = name.trim();
    if n.is_empty() || n.starts_with('.') || n.contains(['/', '\\']) {
        return Err(io_err(format!("\"{n}\" is not a valid folder name")));
    }
    Ok(n)
}

/// Create "New folder" (or "New folder 2", ...) inside `parent`. Returns its relative path.
pub fn create_folder(parent: &str) -> std::io::Result<String> {
    let lib = library_dir();
    let mut rel = join_rel(parent, "New folder");
    let mut i = 2;
    while lib.join(&rel).exists() {
        rel = join_rel(parent, &format!("New folder {i}"));
        i += 1;
    }
    std::fs::create_dir_all(lib.join(&rel))?;
    Ok(rel)
}

/// Rename a library folder in place. Returns its new relative path.
pub fn rename_folder(rel: &str, new_name: &str) -> std::io::Result<String> {
    let n = check_folder_name(new_name)?;
    let new_rel = join_rel(parent_of(rel), n);
    if new_rel == rel {
        return Ok(new_rel);
    }
    let lib = library_dir();
    // on case-insensitive filesystems "Pads" -> "pads" finds the folder itself: that's allowed
    let same = std::fs::canonicalize(lib.join(&new_rel)).ok() == std::fs::canonicalize(lib.join(rel)).ok();
    if lib.join(&new_rel).exists() && !same {
        return Err(io_err(format!("a folder named \"{n}\" already exists there")));
    }
    std::fs::rename(lib.join(rel), lib.join(&new_rel))?;
    Ok(new_rel)
}

/// Set the "name" inside a patch file, keeping everything else.
fn set_patch_name(path: &Path, new_name: &str) -> std::io::Result<()> {
    let text = std::fs::read_to_string(path)?;
    let mut v: serde_json::Value = serde_json::from_str(&text).map_err(|e| io_err(e.to_string()))?;
    let obj = v.as_object_mut().ok_or_else(|| io_err("patch is not a JSON object"))?;
    obj.insert("name".into(), serde_json::Value::String(new_name.to_string()));
    write_atomic(path, &(serde_json::to_string_pretty(&v).map_err(|e| io_err(e.to_string()))? + "\n"))
}

/// Write knob positions into a preset's `macros[i].value` (rounded to 0.001). Returns the new JSON text.
pub fn set_macro_values(path: &Path, values: &[f32]) -> std::io::Result<String> {
    let text = std::fs::read_to_string(path)?;
    let mut v: serde_json::Value = serde_json::from_str(&text).map_err(|e| io_err(e.to_string()))?;
    let ms = v.get_mut("macros").and_then(|m| m.as_array_mut()).ok_or_else(|| io_err("this preset has no macros"))?;
    for (m, x) in ms.iter_mut().zip(values) {
        if let Some(o) = m.as_object_mut() {
            let r = ((x.clamp(0.0, 1.0) as f64) * 1000.0).round() / 1000.0;
            o.insert("value".into(), serde_json::json!(r));
        }
    }
    let out = serde_json::to_string_pretty(&v).map_err(|e| io_err(e.to_string()))? + "\n";
    write_atomic(path, &out)?;
    Ok(out)
}

fn check_preset_name(name: &str) -> std::io::Result<&str> {
    let n = name.trim();
    if n.is_empty() {
        return Err(io_err("a preset needs a name"));
    }
    Ok(n)
}

/// Rename a library preset: sets its patch name and renames the file to match. Returns the new relative path.
pub fn rename_library_preset(rel: &str, new_name: &str) -> std::io::Result<String> {
    let n = check_preset_name(new_name)?;
    let lib = library_dir();
    set_patch_name(&lib.join(rel), n)?;
    let folder = parent_of(rel);
    // keep the file if it already matches the name ("pad.json" or "pad-2.json" for "Pad")
    let stem = base_of(rel).trim_end_matches(".json");
    let slug = slugify(n);
    let matches = stem == slug
        || stem.strip_prefix(&format!("{slug}-")).is_some_and(|d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()));
    if matches {
        return Ok(rel.to_string());
    }
    let new_rel = free_preset_path(folder, n);
    std::fs::rename(lib.join(rel), lib.join(&new_rel))?;
    Ok(new_rel)
}

/// Rename a test-bin preset (patch name only: the file keeps its number so the agent's order is stable).
pub fn rename_test_preset(instance_id: &str, file: &str, new_name: &str) -> std::io::Result<()> {
    let n = check_preset_name(new_name)?;
    set_patch_name(&test_dir(instance_id).join(file), n)
}

/// Move a library preset or folder into `dest` ("" = root). Returns the new relative path.
/// Presets with the same name may coexist (the GUI warns first); a folder can't replace an existing one.
pub fn move_in_library(rel: &str, dest: &str, is_folder: bool, patch_name: &str) -> std::io::Result<String> {
    let lib = library_dir();
    if parent_of(rel) == dest {
        return Ok(rel.to_string());
    }
    if is_folder {
        if dest == rel || dest.starts_with(&format!("{rel}/")) {
            return Err(io_err("can't move a folder into itself"));
        }
        let new_rel = join_rel(dest, base_of(rel));
        if lib.join(&new_rel).exists() {
            return Err(io_err(format!("a folder named \"{}\" already exists there", base_of(rel))));
        }
        std::fs::rename(lib.join(rel), lib.join(&new_rel))?;
        return Ok(new_rel);
    }
    let new_rel = free_preset_path(dest, patch_name);
    move_file(&lib.join(rel), &lib.join(&new_rel))?;
    Ok(new_rel)
}

/// Move a test-bin preset to rejected/ (kept so the agent can learn what was rejected).
pub fn reject(instance_id: &str, file: &str) -> std::io::Result<()> {
    let dir = instance_dir(instance_id).join("rejected");
    std::fs::create_dir_all(&dir)?;
    std::fs::rename(test_dir(instance_id).join(file), dir.join(file))
}

/// Delete a library preset or folder: moved to library/.trash/ (not listed anywhere, recoverable by hand).
pub fn delete_from_library(rel: &str) -> std::io::Result<()> {
    let lib = library_dir();
    let trash = lib.join(".trash");
    std::fs::create_dir_all(&trash)?;
    std::fs::rename(lib.join(rel), trash.join(format!("{}-{}", now_unix(), rel.replace('/', "__"))))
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
    /// the loaded preset's knobs: where the user has them now, and where the preset starts them
    pub macros: Vec<MacroState>,
}

#[derive(Serialize)]
pub struct MacroState {
    pub name: String,
    pub value: f32,
    pub preset_value: f32,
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

#[cfg(test)]
mod tests {
    #[test]
    fn macro_values_written() {
        let dir = std::env::temp_dir().join(format!("mcpsynth-macro-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("p.json");
        std::fs::write(&f, r#"{"name": "P", "oscillators": [{"type": "va"}], "macros": [{"name": "A", "value": 0.5}, {"name": "B"}]}"#).unwrap();
        let out = set_macro_values(&f, &[0.81234, 1.7]).unwrap();
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["macros"][0]["value"], serde_json::json!(0.812));
        assert_eq!(v["macros"][1]["value"], serde_json::json!(1.0)); // clamped
        assert_eq!(v["macros"][1]["name"], "B");
        assert_eq!(std::fs::read_to_string(&f).unwrap(), out);
        std::fs::write(&f, r#"{"name": "Q", "oscillators": [{"type": "va"}]}"#).unwrap();
        assert!(set_macro_values(&f, &[0.1]).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    use super::*;

    fn patch(name: &str) -> String {
        format!("{{\"name\": \"{name}\", \"description\": \"d\", \"oscillators\": []}}")
    }

    /// One test (the data folder comes from an environment variable shared by the whole process).
    #[test]
    fn library_operations() {
        let tmp = std::env::temp_dir().join(format!("mcpsynth-proto-{}", new_instance_id()));
        std::env::set_var("MCPSYNTH_DATA", &tmp);
        let lib = library_dir();
        std::fs::create_dir_all(test_dir("i1")).unwrap();
        std::fs::write(test_dir("i1").join("01-dark-pad.json"), patch("Dark Pad")).unwrap();
        std::fs::write(test_dir("i1").join("02-dark-pad.json"), patch("Dark Pad")).unwrap();

        // save twice under the same name: both kept
        assert_eq!(save_to_library("i1", "01-dark-pad.json", "Dark Pad").unwrap(), "dark-pad.json");
        assert_eq!(save_to_library("i1", "02-dark-pad.json", "Dark Pad").unwrap(), "dark-pad-2.json");

        // folders: create, rename, nested listing; hidden .trash never listed
        let f = create_folder("").unwrap();
        assert_eq!(f, "New folder");
        assert_eq!(create_folder("").unwrap(), "New folder 2");
        let pads = rename_folder(&f, "Pads").unwrap();
        assert_eq!(pads, "Pads");
        assert!(rename_folder("New folder 2", "Pads").is_err(), "folder name collision must fail");
        assert!(rename_folder("New folder 2", "../escape").is_err());

        // move a preset into the folder, then rename it (file follows the name)
        let moved = move_in_library("dark-pad.json", "Pads", false, "Dark Pad").unwrap();
        assert_eq!(moved, "Pads/dark-pad.json");
        let renamed = rename_library_preset(&moved, "Upside Down").unwrap();
        assert_eq!(renamed, "Pads/upside-down.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(lib.join(&renamed)).unwrap()).unwrap();
        assert_eq!(v["name"], "Upside Down");
        assert_eq!(v["description"], "d", "other fields kept");
        // renaming to the name it already matches keeps the file
        assert_eq!(rename_library_preset("dark-pad-2.json", "Dark Pad").unwrap(), "dark-pad-2.json");

        // folder into folder, not into itself
        assert!(move_in_library("Pads", "Pads", true, "").is_err());
        assert_eq!(move_in_library("New folder 2", "Pads", true, "").unwrap(), "Pads/New folder 2");
        assert!(move_in_library("Pads", "Pads/New folder 2", true, "").is_err());

        let mut cache = FolderCache::default();
        let (entries, folders) = cache.list_tree(&lib);
        let files: Vec<_> = entries.iter().map(|e| e.file.as_str()).collect();
        assert_eq!(files, ["dark-pad-2.json", "Pads/upside-down.json"]);
        assert_eq!(folders, ["Pads", "Pads/New folder 2"]);

        // delete a folder with a preset inside: gone from the listing, kept in .trash
        delete_from_library("Pads").unwrap();
        let (entries, folders) = cache.list_tree(&lib);
        assert_eq!(entries.len(), 1);
        assert!(folders.is_empty());
        assert_eq!(std::fs::read_dir(lib.join(".trash")).unwrap().count(), 1);

        // test-bin rename keeps the file (agent's numbering), changes the name
        std::fs::write(test_dir("i1").join("03-x.json"), patch("X")).unwrap();
        rename_test_preset("i1", "03-x.json", "Y").unwrap();
        assert_eq!(cache.list(&test_dir("i1"))[0].name, "Y");

        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
