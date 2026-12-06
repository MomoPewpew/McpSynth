//! Community tab: browse the shared preset repo (github.com/MomoPewpew/McpSynth-presets) and audition presets.
//! Network use is opt-in (a setting in ~/.mcpsynth/settings.json). Downloads go to ~/.mcpsynth/community/.
use crate::protocol;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const REPO_URL: &str = "https://github.com/MomoPewpew/McpSynth-presets";
const RAW: &str = "https://raw.githubusercontent.com/MomoPewpew/McpSynth-presets/main/";

#[derive(Deserialize, Clone)]
pub struct CEntry {
    pub path: String,
    pub category: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub author: String,
}

#[derive(Deserialize)]
struct Index {
    presets: Vec<CEntry>,
}

#[derive(Default)]
pub struct Fetch {
    pub index: Option<Vec<CEntry>>,
    pub loading: bool,
    pub error: Option<String>,
}

pub struct Community {
    pub enabled: bool,
    pub search: String,
    pub state: Arc<Mutex<Fetch>>,
}

fn settings_path() -> PathBuf {
    protocol::data_dir().join("settings.json")
}

pub fn cache_dir() -> PathBuf {
    protocol::data_dir().join("community")
}

fn get(url: &str) -> Result<String, String> {
    ureq::get(url).timeout(Duration::from_secs(15)).call().map_err(|e| e.to_string())?.into_string().map_err(|e| e.to_string())
}

impl Community {
    pub fn new() -> Self {
        let enabled = std::fs::read_to_string(settings_path())
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("community_network").and_then(|b| b.as_bool()))
            .unwrap_or(false);
        Self { enabled, search: String::new(), state: Arc::new(Mutex::new(Fetch::default())) }
    }

    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        let path = settings_path();
        let mut v: serde_json::Value =
            std::fs::read_to_string(&path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(serde_json::json!({}));
        v["community_network"] = serde_json::Value::Bool(on);
        let _ = std::fs::create_dir_all(protocol::data_dir());
        let _ = std::fs::write(path, serde_json::to_string_pretty(&v).unwrap_or_default());
    }

    /// Download the index in the background (once, or again after `refresh`).
    pub fn ensure_index(&self, ctx: &nih_plug_egui::egui::Context) {
        let mut st = self.state.lock().unwrap();
        if st.index.is_some() || st.loading || st.error.is_some() {
            return;
        }
        st.loading = true;
        let state = self.state.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let r = get(&format!("{RAW}index.json")).and_then(|s| serde_json::from_str::<Index>(&s).map_err(|e| e.to_string()));
            let mut st = state.lock().unwrap();
            st.loading = false;
            match r {
                Ok(i) => st.index = Some(i.presets),
                Err(e) => st.error = Some(format!("can't reach the community library: {e}")),
            }
            ctx.request_repaint();
        });
    }

    pub fn refresh(&self) {
        let mut st = self.state.lock().unwrap();
        st.index = None;
        st.error = None;
    }
}

/// Download one preset into the cache (if not there yet). Returns (cache dir, file relative to it).
pub fn download(e: &CEntry) -> Result<(PathBuf, String), String> {
    let dir = cache_dir();
    let file = e.path.trim_start_matches("presets/").to_string();
    if !file.chars().all(|c| c.is_ascii_alphanumeric() || "-_/.".contains(c)) || file.contains("..") {
        return Err(format!("bad preset path {}", e.path));
    }
    let dest = dir.join(&file);
    let json = get(&format!("{RAW}{}", e.path))?;
    mcpsynth_core::Patch::from_json(&json).map_err(|err| format!("{}: {err}", e.name))?;
    std::fs::create_dir_all(dest.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::write(&dest, json).map_err(|e| e.to_string())?;
    Ok((dir, file))
}
