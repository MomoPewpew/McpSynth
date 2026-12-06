//! Minimal UI: library (left, searchable folder tree) | test bin (right).
//! - Click a preset = load it. A slow second click on the selected row = rename (like a file manager).
//! - Library: drag presets/folders onto folders (or the empty space below = top level) to move them;
//!   hovering reveals export / delete. "New folder" creates one inside the selected folder.
//! - Test bin: save (warns if the library root already has that name) / reject.
//! Icons must exist in egui's bundled fonts (a missing glyph renders as an empty box).

use crate::community::{self, CEntry, Community, Saved};
use crate::focus::{KeyboardGrab, ParentTracking};
use crate::protocol::{self, base_of, parent_of, Entry, Loaded};
use crate::{Shared, SynthParams};
use nih_plug::prelude::Editor;
use nih_plug_egui::{create_egui_editor, egui};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const ACCENT: egui::Color32 = egui::Color32::from_rgb(110, 190, 255);
const DIM: egui::Color32 = egui::Color32::from_rgb(140, 140, 150);
const DANGER: egui::Color32 = egui::Color32::from_rgb(240, 110, 110);
const WARN: egui::Color32 = egui::Color32::from_rgb(230, 180, 90);

const ICON_DELETE: &str = "🗑";
const ICON_EXPORT: &str = "📤";
const ICON_SAVE: &str = "💾";
const ICON_REJECT: &str = "👎";
const ICON_FOLDER: &str = "🗀";
const ICON_FOLDER_OPEN: &str = "🗁";
const ICON_COLLAPSED: &str = "⏵";
const ICON_EXPANDED: &str = "⏷";
const ICON_WARN: &str = "⚠";
const ICON_REVEAL: &str = "📂";

/// Seconds: a second click on the selected row after at least this long starts a rename...
const DOUBLE_CLICK_S: f64 = 0.4;
/// ...once no further click has come within this window (that would be a double click).
const RENAME_DELAY_S: f64 = 0.45;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Key {
    /// library preset, path relative to the library
    Lib(String),
    /// library folder, path relative to the library
    Folder(String),
    /// test-bin preset file
    Test(String),
}

/// A confirmation waiting for the user.
enum Pending {
    Delete(Key),
    /// save from the test bin although the library root has a preset with this name
    Save { file: String, name: String },
    /// move into a folder that has a preset with this name
    Move { item: DragItem, dest: String },
}

struct Rename {
    key: Key,
    buf: String,
    /// focus and select-all on the first frame
    fresh: bool,
}

#[derive(Clone)]
struct DragItem {
    rel: String,
    is_folder: bool,
    name: String,
}

#[derive(Default)]
struct ExportState {
    busy: AtomicBool,
    result: Mutex<Option<String>>,
}

struct UiState {
    /// a preset was just loaded: set the Macro parameters to its knob positions
    load_macros: Option<Vec<f32>>,
    name_buf: String,
    editing_name: bool,
    search: String,
    message: Option<String>,
    /// neutral status line (e.g. "Exported to ..."), as opposed to `message` errors
    notice: Option<String>,
    pending: Option<Pending>,
    rename: Option<Rename>,
    /// last clicked row and when
    selected: Option<(Key, f64)>,
    /// a slow second click: rename starts at this time unless a double click cancels it
    rename_at: Option<(Key, f64)>,
    expanded: HashSet<String>,
    export: Arc<ExportState>,
    keyboard: KeyboardGrab,
    community: Community,
    /// left panel shows the community library instead of the user's
    tab_community: bool,
}

enum Action {
    Click { key: Key, double: bool },
    ToggleFolder(String),
    Export(String),
    /// write the current knob positions into a library preset as its new start values
    SaveKnobs(String),
    AskDelete(Key),
    ConfirmDelete,
    CancelPending,
    Drop { item: DragItem, dest: String },
    MoveAnyway,
    RenameDone { key: Key, commit: Option<String> },
    Save { file: String, name: String },
    SaveAnyway,
    Reject(String),
    NewFolder,
}

enum RenameEnd {
    Commit(String),
    Cancel,
}

#[derive(PartialEq)]
enum Look {
    Plain,
    Loaded,
    Selected,
}

/// One full-width row: `left` (name, or the rename box when this row is being renamed) and `buttons`
/// laid out right-to-left. Returns the row response (click/drag), the buttons' result and a finished rename.
#[allow(clippy::too_many_arguments)]
fn row<R>(
    ui: &mut egui::Ui,
    rename: &mut Option<Rename>,
    key: &Key,
    indent: f32,
    look: Look,
    sense: egui::Sense,
    left: impl FnOnce(&mut egui::Ui),
    buttons: impl FnOnce(&mut egui::Ui, bool) -> R,
) -> (egui::Response, R, Option<RenameEnd>, egui::Rect) {
    let h = ui.spacing().interact_size.y + 6.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), h), sense);
    let hovered = ui.rect_contains_pointer(rect);
    let fill = match look {
        Look::Loaded => Some(ACCENT.gamma_multiply(0.15)),
        Look::Selected => Some(ui.visuals().widgets.inactive.weak_bg_fill),
        Look::Plain if hovered => Some(ui.visuals().widgets.hovered.weak_bg_fill),
        Look::Plain => None,
    };
    if let Some(fill) = fill {
        ui.painter().rect_filled(rect, 3.0, fill);
    }
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(rect.shrink2(egui::vec2(6.0, 0.0)))
            .layout(egui::Layout::right_to_left(egui::Align::Center)),
    );
    let out = buttons(&mut child, hovered);
    let mut end = None;
    child.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.add_space(indent);
        match rename.as_mut().filter(|r| &r.key == key) {
            Some(r) => {
                let mut output = egui::TextEdit::singleline(&mut r.buf).desired_width(f32::INFINITY).show(ui);
                if r.fresh {
                    r.fresh = false;
                    output.response.request_focus();
                    let n = r.buf.chars().count();
                    output.state.cursor.set_char_range(Some(egui::text::CCursorRange::two(
                        egui::text::CCursor::new(0),
                        egui::text::CCursor::new(n),
                    )));
                    output.state.store(ui.ctx(), output.response.id);
                } else if output.response.lost_focus() {
                    end = Some(if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        RenameEnd::Cancel
                    } else {
                        RenameEnd::Commit(r.buf.clone())
                    });
                }
            }
            None => left(ui),
        }
    });
    (resp, out, end, rect)
}

fn name_label(ui: &mut egui::Ui, text: egui::RichText) {
    ui.add(egui::Label::new(text).truncate().selectable(false));
}

fn preset_text(e: &Entry, is_loaded: bool) -> egui::RichText {
    if is_loaded {
        egui::RichText::new(format!("▶ {}", e.name)).color(ACCENT).strong()
    } else {
        egui::RichText::new(&e.name)
    }
}

fn preset_tip(resp: egui::Response, e: &Entry) -> egui::Response {
    if e.description.is_empty() && e.tags.is_empty() {
        return resp;
    }
    let tip = if e.tags.is_empty() { e.description.clone() } else { format!("{}\n\n{}", e.description, e.tags.join(", ")) };
    resp.on_hover_text(tip)
}

fn icon_button(ui: &mut egui::Ui, icon: &str, tip: &str) -> bool {
    ui.add(egui::Button::new(egui::RichText::new(icon).size(15.0)).frame(false)).on_hover_text(tip).clicked()
}

fn danger_button(ui: &mut egui::Ui, text: &str) -> bool {
    ui.add(egui::Button::new(egui::RichText::new(text).color(egui::Color32::WHITE)).fill(DANGER.gamma_multiply(0.7)))
        .clicked()
}

/// Load a preset; returns its macro knob positions (the caller sets the Macro parameters to them).
fn load(shared: &Shared, source: &str, dir: PathBuf, file: &str, name: &str) -> Result<Vec<f32>, String> {
    let json = std::fs::read_to_string(dir.join(file)).map_err(|err| format!("can't read {file}: {err}"))?;
    let patch = mcpsynth_core::Patch::parse(&json).map_err(|err| format!("{file}: {err}"))?;
    let mut p = shared.persist.write().unwrap();
    p.patch_json = json;
    p.loaded = Loaded { name: name.into(), source: source.into(), file: file.into() };
    drop(p);
    shared.dirty.store(true, Ordering::Relaxed);
    Ok(patch.macros.iter().take(4).map(|m| m.value as f32).collect())
}

/// Open `dir` in the system file manager (created first so there is something to open).
fn reveal(dir: PathBuf) -> Result<(), String> {
    std::fs::create_dir_all(&dir).map_err(|e| format!("can't create {}: {e}", dir.display()))?;
    let cmd = if cfg!(target_os = "windows") {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let mut command = std::process::Command::new(cmd);
    host_clean_env(&mut command);
    let mut child = command
        .arg(&dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("can't open {} ({cmd}: {e})", dir.display()))?;
    // reap it so it doesn't linger as a zombie
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

/// Hosts shipped as bundles (Ardour's official build) prepend their own libraries to LD_LIBRARY_PATH, which
/// breaks system programs we start (the file manager dies on a symbol lookup error). Ardour keeps the original
/// environment in PREBUNDLE_ENV (the output of `env`): restore that for child processes, as Ardour itself does.
fn host_clean_env(command: &mut std::process::Command) {
    if !cfg!(target_os = "linux") {
        return;
    }
    let Ok(pre) = std::env::var("PREBUNDLE_ENV") else { return };
    let vars: Vec<(&str, &str)> = pre
        .lines()
        .filter_map(|l| l.split_once('='))
        .filter(|(k, _)| !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .collect();
    if vars.iter().any(|(k, _)| *k == "PATH") {
        command.env_clear().envs(vars);
    }
}

fn reveal_button(ui: &mut egui::Ui, dir: PathBuf, what: &str) -> Option<String> {
    let tip = format!("Open the {what} folder\n{}", dir.display());
    if icon_button(ui, ICON_REVEAL, &tip) { reveal(dir).err() } else { None }
}

/// Ask where to save a copy of `src` (system file dialog, on its own thread so the host's UI never blocks).
fn export(src: PathBuf, suggested: String, state: Arc<ExportState>) {
    if state.busy.swap(true, Ordering::AcqRel) {
        return; // a dialog is already open
    }
    std::thread::spawn(move || {
        let dest = rfd::FileDialog::new()
            .set_title("Export preset")
            .set_file_name(&suggested)
            .add_filter("McpSynth preset", &["json"])
            .save_file();
        if let Some(d) = dest {
            let msg = match std::fs::copy(&src, &d) {
                Ok(_) => format!("Exported to {}", d.display()),
                Err(err) => format!("Export failed: {err}"),
            };
            *state.result.lock().unwrap() = Some(msg);
        }
        state.busy.store(false, Ordering::Release);
    });
}

fn folder_label(rel: &str) -> String {
    if rel.is_empty() { "the top level".into() } else { format!("\"{}\"", base_of(rel)) }
}

/// Does `folder` already hold a preset called `name` (case-insensitive)? `except` = the preset being moved.
fn name_taken(lib: &[Entry], folder: &str, name: &str, except: Option<&str>) -> bool {
    lib.iter()
        .any(|e| parent_of(&e.file) == folder && e.name.eq_ignore_ascii_case(name.trim()) && Some(e.file.as_str()) != except)
}

/// Everything the library tree needs while drawing; actions are collected and applied afterwards.
struct LibCtx<'a> {
    lib: &'a [Entry],
    folders: &'a [String],
    loaded: &'a Loaded,
    /// the loaded preset has macro knobs
    has_macros: bool,
    dragging: Option<Arc<DragItem>>,
    released: bool,
    actions: Vec<Action>,
}

impl LibCtx<'_> {
    /// Drop target handling for a row whose drop destination is `dest`.
    fn drop_target(&mut self, ui: &egui::Ui, rect: egui::Rect, dest: &str) {
        let Some(item) = self.dragging.clone() else { return };
        if !ui.rect_contains_pointer(rect) {
            return;
        }
        let valid = parent_of(&item.rel) != dest
            && !(item.is_folder && (dest == item.rel || dest.starts_with(&format!("{}/", item.rel))));
        if valid {
            ui.painter().rect_stroke(rect, 3.0, egui::Stroke::new(1.5, ACCENT), egui::StrokeKind::Inside);
            if self.released {
                self.actions.push(Action::Drop { item: (*item).clone(), dest: dest.to_string() });
            }
        }
    }
}

fn library_preset_row(ui: &mut egui::Ui, st: &mut UiState, cx: &mut LibCtx, e: &Entry, depth: usize, show_path: bool) {
    let key = Key::Lib(e.file.clone());
    let is_loaded = cx.loaded.source == "library" && cx.loaded.file == e.file;
    let confirming = matches!(&st.pending, Some(Pending::Delete(k)) if *k == key);
    let look = if is_loaded { Look::Loaded } else { Look::Plain };
    let text = preset_text(e, is_loaded);
    let folder = parent_of(&e.file).to_string();
    let (resp, action, end, rect) = row(
        ui,
        &mut st.rename,
        &key,
        depth as f32 * 16.0 + 18.0,
        look,
        egui::Sense::click_and_drag(),
        |ui| {
            name_label(ui, text);
            if show_path && !folder.is_empty() {
                name_label(ui, egui::RichText::new(&folder).color(DIM).small());
            }
        },
        |ui, hovered| {
            if confirming {
                if ui.button("Cancel").clicked() {
                    return Some(Action::CancelPending);
                }
                if danger_button(ui, "Delete") {
                    return Some(Action::ConfirmDelete);
                }
                ui.label(egui::RichText::new("Delete?").color(DANGER));
            } else if hovered && cx.dragging.is_none() {
                if icon_button(ui, ICON_DELETE, "Delete from the library") {
                    return Some(Action::AskDelete(Key::Lib(e.file.clone())));
                }
                if icon_button(ui, ICON_EXPORT, "Export a copy (.json)") {
                    return Some(Action::Export(e.file.clone()));
                }
                if is_loaded
                    && cx.has_macros
                    && icon_button(ui, ICON_SAVE, "Save the current knob positions as this preset's starting positions")
                {
                    return Some(Action::SaveKnobs(e.file.clone()));
                }
            }
            None
        },
    );
    let resp = preset_tip(resp.on_hover_cursor(egui::CursorIcon::PointingHand), e);
    if resp.drag_started() {
        egui::DragAndDrop::set_payload(ui.ctx(), DragItem { rel: e.file.clone(), is_folder: false, name: e.name.clone() });
    }
    cx.drop_target(ui, rect, &folder);
    if let Some(a) = action {
        cx.actions.push(a);
    } else if resp.clicked() {
        cx.actions.push(Action::Click { key: key.clone(), double: resp.double_clicked() });
    }
    if let Some(end) = end {
        cx.actions.push(Action::RenameDone { key, commit: match end { RenameEnd::Commit(s) => Some(s), RenameEnd::Cancel => None } });
    }
}

fn library_folder(ui: &mut egui::Ui, st: &mut UiState, cx: &mut LibCtx, folder: &str, depth: usize) {
    let subfolders: Vec<String> = cx.folders.iter().filter(|f| parent_of(f) == folder).cloned().collect();
    for sub in subfolders {
        let key = Key::Folder(sub.clone());
        let open = st.expanded.contains(&sub);
        let selected = matches!(&st.selected, Some((k, _)) if *k == key);
        let confirming = matches!(&st.pending, Some(Pending::Delete(k)) if *k == key);
        let count = cx.lib.iter().filter(|e| e.file.starts_with(&format!("{sub}/"))).count();
        let mut toggle = false;
        let (resp, action, end, rect) = row(
            ui,
            &mut st.rename,
            &key,
            depth as f32 * 16.0,
            if selected { Look::Selected } else { Look::Plain },
            egui::Sense::click_and_drag(),
            |ui| {
                let arrow = if open { ICON_EXPANDED } else { ICON_COLLAPSED };
                if ui.add(egui::Button::new(egui::RichText::new(arrow).color(DIM)).frame(false)).clicked() {
                    toggle = true;
                }
                let icon = if open { ICON_FOLDER_OPEN } else { ICON_FOLDER };
                name_label(ui, egui::RichText::new(format!("{icon} {}", base_of(&sub))));
            },
            |ui, hovered| {
                if confirming {
                    if ui.button("Cancel").clicked() {
                        return Some(Action::CancelPending);
                    }
                    if danger_button(ui, "Delete") {
                        return Some(Action::ConfirmDelete);
                    }
                    let what = match count {
                        0 => "Delete folder?".to_string(),
                        1 => "Delete folder and 1 preset?".to_string(),
                        n => format!("Delete folder and {n} presets?"),
                    };
                    ui.label(egui::RichText::new(what).color(DANGER));
                } else if hovered && cx.dragging.is_none() {
                    if icon_button(ui, ICON_DELETE, "Delete this folder and everything in it") {
                        return Some(Action::AskDelete(Key::Folder(sub.clone())));
                    }
                } else {
                    ui.label(egui::RichText::new(count.to_string()).color(DIM).small());
                }
                None
            },
        );
        if toggle {
            cx.actions.push(Action::ToggleFolder(sub.clone()));
        }
        if resp.drag_started() {
            egui::DragAndDrop::set_payload(ui.ctx(), DragItem { rel: sub.clone(), is_folder: true, name: base_of(&sub).into() });
        }
        cx.drop_target(ui, rect, &sub);
        if let Some(a) = action {
            cx.actions.push(a);
        } else if resp.clicked() && !toggle {
            if resp.double_clicked() {
                cx.actions.push(Action::ToggleFolder(sub.clone()));
            }
            cx.actions.push(Action::Click { key: key.clone(), double: resp.double_clicked() });
        }
        if let Some(end) = end {
            cx.actions.push(Action::RenameDone { key, commit: match end { RenameEnd::Commit(s) => Some(s), RenameEnd::Cancel => None } });
        }
        if open {
            library_folder(ui, st, cx, &sub, depth + 1);
        }
    }
    let presets: Vec<Entry> = cx.lib.iter().filter(|e| parent_of(&e.file) == folder).cloned().collect();
    for e in &presets {
        library_preset_row(ui, st, cx, e, depth, false);
    }
}

/// After a folder or preset moves from `old` to `new`, keep references to it (and to anything inside it) valid.
fn remap(st: &mut UiState, shared: &Shared, old: &str, new: &str) {
    let fix = |p: &str| -> Option<String> {
        if p == old {
            Some(new.to_string())
        } else {
            p.strip_prefix(&format!("{old}/")).map(|rest| format!("{new}/{rest}"))
        }
    };
    {
        let mut p = shared.persist.write().unwrap();
        if p.loaded.source == "library" {
            if let Some(f) = fix(&p.loaded.file) {
                p.loaded.file = f;
            }
        }
    }
    st.expanded = st.expanded.iter().map(|e| fix(e).unwrap_or_else(|| e.clone())).collect();
    if let Some((k, _)) = &mut st.selected {
        match k {
            Key::Lib(p) | Key::Folder(p) => {
                if let Some(f) = fix(p) {
                    *p = f;
                }
            }
            Key::Test(_) => {}
        }
    }
}

fn result_msg(st: &mut UiState, r: std::io::Result<()>, what: &str) {
    match r {
        Ok(()) => st.message = None,
        Err(err) => st.message = Some(format!("{what} failed: {err}")),
    }
}

fn do_move(st: &mut UiState, shared: &Shared, item: &DragItem, dest: &str) {
    let r = protocol::move_in_library(&item.rel, dest, item.is_folder, &item.name).map(|new_rel| {
        remap(st, shared, &item.rel, &new_rel);
        if !dest.is_empty() {
            st.expanded.insert(dest.to_string());
        }
    });
    result_msg(st, r, "move");
}

fn do_save(st: &mut UiState, shared: &Shared, id: &str, file: &str, name: &str) {
    // saving the loaded preset keeps the knobs where the user put them
    let is_loaded = {
        let p = shared.persist.read().unwrap();
        p.loaded.source == "test" && p.loaded.file == file
    };
    if is_loaded && !shared.snapshot.lock().unwrap().macros.is_empty() {
        if let Ok(json) = protocol::set_macro_values(&protocol::test_dir(id).join(file), &shared.macro_values()) {
            shared.persist.write().unwrap().patch_json = json;
        }
    }
    let r = protocol::save_to_library(id, file, name).map(|new_rel| {
        let mut p = shared.persist.write().unwrap();
        if p.loaded.source == "test" && p.loaded.file == file {
            p.loaded = Loaded { name: name.into(), source: "library".into(), file: new_rel };
        }
    });
    result_msg(st, r, "save");
}

#[allow(clippy::too_many_arguments)]
fn loaded(st: &mut UiState, r: Result<Vec<f32>, String>) {
    match r {
        Ok(m) => {
            st.message = None;
            st.load_macros = Some(m);
        }
        Err(e) => st.message = Some(e),
    }
}

fn apply(st: &mut UiState, shared: &Shared, id: &str, lib: &[Entry], folders: &[String], test: &[Entry], now: f64, a: Action) {
    match a {
        Action::Click { key, double } => {
            if double {
                st.rename_at = None;
                return;
            }
            let reclick = matches!(&st.selected, Some((k, t)) if *k == key && now - t > DOUBLE_CLICK_S);
            st.selected = Some((key.clone(), now));
            if reclick && st.rename.is_none() {
                st.rename_at = Some((key, now + RENAME_DELAY_S));
                return;
            }
            st.rename_at = None;
            match &key {
                Key::Lib(rel) => {
                    if let Some(e) = lib.iter().find(|e| &e.file == rel) {
                        loaded(st, load(shared, "library", protocol::library_dir(), &e.file, &e.name));
                    }
                }
                Key::Test(file) => {
                    if let Some(e) = test.iter().find(|e| &e.file == file) {
                        loaded(st, load(shared, "test", protocol::test_dir(id), &e.file, &e.name));
                    }
                }
                Key::Folder(_) => {}
            }
        }
        Action::ToggleFolder(f) => {
            if !st.expanded.remove(&f) {
                st.expanded.insert(f);
            }
        }
        Action::SaveKnobs(rel) => {
            let r = protocol::set_macro_values(&protocol::library_dir().join(&rel), &shared.macro_values()).map(|json| {
                let mut p = shared.persist.write().unwrap();
                if p.loaded.source == "library" && p.loaded.file == rel {
                    p.patch_json = json; // same sound: the worker sees only start values changed and keeps playing
                }
                drop(p);
                st.notice = Some(format!("Saved the knob positions in {}", base_of(&rel)));
            });
            result_msg(st, r, "save the knobs");
        }
        Action::Export(rel) => export(protocol::library_dir().join(&rel), base_of(&rel).to_string(), st.export.clone()),
        Action::AskDelete(k) => st.pending = Some(Pending::Delete(k)),
        Action::CancelPending => st.pending = None,
        Action::ConfirmDelete => {
            let Some(Pending::Delete(key)) = st.pending.take() else { return };
            let (rel, label) = match &key {
                Key::Lib(rel) => (rel.clone(), lib.iter().find(|e| &e.file == rel).map(|e| e.name.clone()).unwrap_or_default()),
                Key::Folder(rel) => (rel.clone(), base_of(rel).to_string()),
                Key::Test(_) => return,
            };
            match protocol::delete_from_library(&rel) {
                Ok(()) => {
                    let mut p = shared.persist.write().unwrap();
                    let gone = p.loaded.source == "library" && (p.loaded.file == rel || p.loaded.file.starts_with(&format!("{rel}/")));
                    if gone {
                        // keep playing it; it now lives only in this instance / the DAW project
                        p.loaded.source = "project".into();
                    }
                    st.message = None;
                    st.notice = Some(format!("Deleted \"{label}\" (recoverable from library/.trash)"));
                }
                Err(err) => st.message = Some(format!("delete failed: {err}")),
            }
        }
        Action::Drop { item, dest } => {
            if !item.is_folder && name_taken(lib, &dest, &item.name, Some(&item.rel)) {
                st.pending = Some(Pending::Move { item, dest });
            } else {
                do_move(st, shared, &item, &dest);
            }
        }
        Action::MoveAnyway => {
            if let Some(Pending::Move { item, dest }) = st.pending.take() {
                do_move(st, shared, &item, &dest);
            }
        }
        Action::Save { file, name } => {
            if name_taken(lib, "", &name, None) {
                st.pending = Some(Pending::Save { file, name });
            } else {
                do_save(st, shared, id, &file, &name);
            }
        }
        Action::SaveAnyway => {
            if let Some(Pending::Save { file, name }) = st.pending.take() {
                do_save(st, shared, id, &file, &name);
            }
        }
        Action::Reject(file) => {
            let r = protocol::reject(id, &file);
            result_msg(st, r, "reject");
        }
        Action::NewFolder => {
            let parent = match &st.selected {
                Some((Key::Folder(f), _)) if folders.contains(f) => f.clone(),
                _ => String::new(),
            };
            match protocol::create_folder(&parent) {
                Ok(rel) => {
                    if !parent.is_empty() {
                        st.expanded.insert(parent);
                    }
                    st.search.clear();
                    st.selected = Some((Key::Folder(rel.clone()), now));
                    st.rename = Some(Rename { key: Key::Folder(rel.clone()), buf: base_of(&rel).to_string(), fresh: true });
                    st.message = None;
                }
                Err(err) => st.message = Some(format!("can't create folder: {err}")),
            }
        }
        Action::RenameDone { key, commit } => {
            st.rename = None;
            let Some(new_name) = commit else { return };
            let new_name = new_name.trim().to_string();
            match key {
                Key::Lib(rel) => {
                    if lib.iter().any(|e| e.file == rel && e.name == new_name) {
                        return;
                    }
                    let r = protocol::rename_library_preset(&rel, &new_name).map(|new_rel| {
                        remap(st, shared, &rel, &new_rel);
                        let mut p = shared.persist.write().unwrap();
                        if p.loaded.source == "library" && p.loaded.file == new_rel {
                            p.loaded.name = new_name.clone();
                        }
                    });
                    result_msg(st, r, "rename");
                }
                Key::Folder(rel) => {
                    let r = protocol::rename_folder(&rel, &new_name).map(|new_rel| remap(st, shared, &rel, &new_rel));
                    result_msg(st, r, "rename");
                }
                Key::Test(file) => {
                    if test.iter().any(|e| e.file == file && e.name == new_name) {
                        return;
                    }
                    let r = protocol::rename_test_preset(id, &file, &new_name).map(|()| {
                        let mut p = shared.persist.write().unwrap();
                        if p.loaded.source == "test" && p.loaded.file == file {
                            p.loaded.name = new_name.clone();
                        }
                    });
                    result_msg(st, r, "rename");
                }
            }
        }
    }
    shared.dirty.store(true, Ordering::Relaxed);
}

/// Name of the row a rename would start on.
enum CAction {
    Load(CEntry),
    Save(CEntry),
}

fn community_panel(ui: &mut egui::Ui, st: &mut UiState, shared: &Shared, cur: &Loaded) {
    let hint = |ui: &mut egui::Ui| {
        ui.separator();
        ui.label(egui::RichText::new("Made something good? Ask your agent to share it, or open a pull request:").color(DIM).small());
        ui.hyperlink(community::REPO_URL);
    };
    if !st.community.enabled {
        ui.add_space(6.0);
        ui.label("Presets shared by McpSynth users, free to use (CC0). Browsing downloads the list and the presets you click from GitHub; nothing else is sent.");
        ui.add_space(6.0);
        if ui.button("Allow network access").clicked() {
            st.community.set_enabled(true);
        }
        hint(ui);
        return;
    }
    st.community.ensure_index(ui.ctx());
    ui.horizontal(|ui| {
        ui.add(egui::TextEdit::singleline(&mut st.community.search).hint_text("search name, tags, description, category").desired_width(ui.available_width() - 90.0));
        if icon_button(ui, "⟳", "Reload the list") {
            st.community.refresh();
        }
        if ui.small_button("Offline").on_hover_text("Turn off network access").clicked() {
            st.community.set_enabled(false);
        }
    });
    let (index, loading, error) = {
        let f = st.community.state.lock().unwrap();
        (f.index.clone(), f.loading, f.error.clone())
    };
    if let Some(err) = error {
        ui.label(egui::RichText::new(err).color(WARN));
        if ui.button("Retry").clicked() {
            st.community.refresh();
        }
    }
    if loading {
        ui.spinner();
    }
    let words: Vec<String> = st.community.search.to_lowercase().split_whitespace().map(String::from).collect();
    let mut act = None;
    let list_h = (ui.available_height() - 50.0).max(60.0);
    egui::ScrollArea::vertical().id_salt("community_scroll").max_height(list_h).show(ui, |ui| {
        for e in index.iter().flatten() {
            let hay = format!("{} {} {} {}", e.name, e.description, e.category, e.tags.join(" ")).to_lowercase();
            if !words.iter().all(|w| hay.contains(w.as_str())) {
                continue;
            }
            ui.horizontal(|ui| {
                let is_loaded = cur.source == "community" && cur.name == e.name;
                let txt = if is_loaded { egui::RichText::new(&e.name).strong() } else { egui::RichText::new(&e.name) };
                let tip = format!("{}\n\n{}  ·  by {}", e.description, e.tags.join(", "), if e.author.is_empty() { "?" } else { &e.author });
                if ui.selectable_label(is_loaded, txt).on_hover_text(tip).clicked() {
                    act = Some(CAction::Load(e.clone()));
                }
                ui.label(egui::RichText::new(&e.category).color(DIM).small());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| match st.community.saved(e) {
                    Saved::No => {
                        if icon_button(ui, ICON_SAVE, "Save to my library (community folder)") {
                            act = Some(CAction::Save(e.clone()));
                        }
                    }
                    Saved::Current => {
                        ui.label(egui::RichText::new("✔").color(DIM)).on_hover_text("In your library (community folder)");
                    }
                    Saved::Outdated => {
                        if ui.small_button("⟳ update").on_hover_text("A newer version was shared: update your copy (keeps your knob positions)").clicked() {
                            act = Some(CAction::Save(e.clone()));
                        }
                    }
                });
            });
        }
    });
    hint(ui);
    match act {
        Some(CAction::Load(e)) => match community::download(&e) {
            Ok((dir, file)) => loaded(st, load(shared, "community", dir, &file, &e.name)),
            Err(err) => st.message = Some(err),
        },
        Some(CAction::Save(e)) => match community::save(&e) {
            Ok(rel) => {
                st.community.forget_saved();
                st.notice = Some(format!("Saved \"{}\" to your library ({rel})", e.name));
                shared.dirty.store(true, Ordering::Relaxed);
            }
            Err(err) => st.message = Some(err),
        },
        None => {}
    }
}

fn current_name(key: &Key, lib: &[Entry], test: &[Entry]) -> Option<String> {
    match key {
        Key::Lib(rel) => lib.iter().find(|e| &e.file == rel).map(|e| e.name.clone()),
        Key::Folder(rel) => Some(base_of(rel).to_string()),
        Key::Test(f) => test.iter().find(|e| &e.file == f).map(|e| e.name.clone()),
    }
}

pub fn create(params: Arc<SynthParams>, shared: Arc<Shared>) -> Option<Box<dyn Editor>> {
    let parent = Arc::new(AtomicU32::new(0));
    let state = UiState {
        load_macros: None,
        name_buf: String::new(),
        editing_name: false,
        search: String::new(),
        message: None,
        notice: None,
        pending: None,
        rename: None,
        selected: None,
        rename_at: None,
        expanded: HashSet::new(),
        export: Arc::new(ExportState::default()),
        keyboard: KeyboardGrab::new(parent.clone()),
        community: Community::new(),
        tab_community: false,
    };
    let editor_state = params.editor_state.clone();
    let inner = create_egui_editor(
        editor_state,
        state,
        |ctx, _| {
            ctx.set_visuals(egui::Visuals::dark());
        },
        move |ctx, setter, st| {
            ctx.request_repaint_after(Duration::from_millis(300));
            let snap = shared.snapshot.lock().unwrap().clone();
            let (id, name, loaded) = {
                let p = shared.persist.read().unwrap();
                (p.instance_id.clone(), p.instance_name.clone(), p.loaded.clone())
            };
            let now = ctx.input(|i| i.time);
            if let Some(n) = st.export.result.lock().unwrap().take() {
                st.notice = Some(n);
            }
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                st.pending = None;
            }
            // slow second click -> rename, once no double click came
            if let Some((key, at)) = st.rename_at.clone() {
                if now >= at {
                    st.rename_at = None;
                    if let Some(buf) = current_name(&key, &snap.library, &snap.test) {
                        st.rename = Some(Rename { key, buf, fresh: true });
                    }
                } else {
                    ctx.request_repaint_after(Duration::from_secs_f64(at - now));
                }
            }
            if !st.editing_name {
                st.name_buf = name.clone();
            }
            let mut actions: Vec<Action> = Vec::new();

            egui::TopBottomPanel::top("header").show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("McpSynth").strong());
                    ui.separator();
                    ui.label("instance");
                    let r = ui
                        .add(egui::TextEdit::singleline(&mut st.name_buf).desired_width(110.0))
                        .on_hover_text("Your agent addresses this instance by this name, e.g. \"make 5 pads in synth 13\".");
                    st.editing_name = r.has_focus();
                    if r.lost_focus() {
                        let n = st.name_buf.trim().to_string();
                        if !n.is_empty() && n != name {
                            shared.persist.write().unwrap().instance_name = n;
                            shared.dirty.store(true, Ordering::Relaxed);
                        }
                    }
                    ui.separator();
                    ui.label(egui::RichText::new(format!("▶ {}", loaded.name)).color(ACCENT).strong());
                    let src = match loaded.source.as_str() {
                        "test" => "test bin".to_string(),
                        "library" => match parent_of(&loaded.file) {
                            "" => "library".to_string(),
                            f => format!("library / {f}"),
                        },
                        _ => "project".to_string(),
                    };
                    ui.label(egui::RichText::new(format!("({src})")).color(DIM));
                });
                if !snap.macros.is_empty() {
                    // the preset's macro knobs (host parameters Macro 1..4, so they automate and MIDI-map)
                    ui.horizontal(|ui| {
                        for ((name, start), p) in snap.macros.iter().zip(params.macros()) {
                            ui.label(egui::RichText::new(name).color(ACCENT))
                                .on_hover_text("Double-click or Ctrl+click the slider to return to the preset's setting");
                            let r = ui.add(nih_plug_egui::widgets::ParamSlider::for_param(p, setter).with_width(100.0));
                            // the slider resets to the parameter's fixed default (50%); send it to the preset's value
                            let ctrl_click = r.is_pointer_button_down_on() && ui.input(|i| i.modifiers.command);
                            if r.double_clicked() || ctrl_click {
                                setter.begin_set_parameter(p);
                                setter.set_parameter(p, *start);
                                setter.end_set_parameter(p);
                            }
                            ui.add_space(8.0);
                        }
                    });
                }
                if !snap.unsupported.is_empty() {
                    ui.label(
                        egui::RichText::new(format!("Not in the plugin engine yet (ignored): {}", snap.unsupported.join(", ")))
                            .color(WARN)
                            .small(),
                    );
                }
                if let Some(e) = snap.error.as_ref().or(st.message.as_ref()) {
                    ui.label(egui::RichText::new(e).color(DANGER).small());
                } else if let Some(n) = &st.notice {
                    ui.label(egui::RichText::new(n).color(DIM).small());
                }
                ui.add_space(2.0);
            });

            egui::SidePanel::left("library").resizable(true).default_width(370.0).show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.heading("Library");
                    ui.label(egui::RichText::new(format!("{}", snap.library.len())).color(DIM));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(err) = reveal_button(ui, protocol::library_dir(), "library") {
                            st.message = Some(err);
                        }
                        if ui
                            .button(format!("{ICON_FOLDER} New folder"))
                            .on_hover_text("Inside the selected folder, or at the top level")
                            .clicked()
                        {
                            actions.push(Action::NewFolder);
                        }
                    });
                });
                ui.add(
                    egui::TextEdit::singleline(&mut st.search)
                        .hint_text("search name, tags, description, folder")
                        .desired_width(f32::INFINITY),
                );
                if let Some(Pending::Move { item, dest }) = &st.pending {
                    let msg = format!("{ICON_WARN} {} already has a preset named \"{}\".", folder_label(dest), item.name);
                    egui::Frame::new().fill(WARN.gamma_multiply(0.15)).corner_radius(3.0).inner_margin(6.0).show(ui, |ui| {
                        ui.label(egui::RichText::new(msg).color(WARN));
                        ui.horizontal(|ui| {
                            if ui.button("Move anyway").clicked() {
                                actions.push(Action::MoveAnyway);
                            }
                            if ui.button("Cancel").clicked() {
                                actions.push(Action::CancelPending);
                            }
                        });
                    });
                }
                ui.separator();

                let dragging = egui::DragAndDrop::payload::<DragItem>(ctx);
                let released = ctx.input(|i| i.pointer.any_released());
                let mut cx = LibCtx {
                    lib: &snap.library,
                    folders: &snap.folders,
                    loaded: &loaded,
                    has_macros: !snap.macros.is_empty(),
                    dragging: dragging.clone(),
                    released,
                    actions: Vec::new(),
                };
                let q = st.search.to_lowercase();
                egui::ScrollArea::vertical().id_salt("lib_scroll").show(ui, |ui| {
                    if q.is_empty() {
                        library_folder(ui, st, &mut cx, "", 0);
                    } else {
                        let hits: Vec<Entry> = snap
                            .library
                            .iter()
                            .filter(|e| {
                                e.name.to_lowercase().contains(&q)
                                    || e.description.to_lowercase().contains(&q)
                                    || e.tags.iter().any(|t| t.to_lowercase().contains(&q))
                                    || parent_of(&e.file).to_lowercase().contains(&q)
                            })
                            .cloned()
                            .collect();
                        for e in &hits {
                            library_preset_row(ui, st, &mut cx, e, 0, true);
                        }
                        if hits.is_empty() {
                            ui.label(egui::RichText::new("No matches.").color(DIM));
                        }
                    }
                    if snap.library.is_empty() && snap.folders.is_empty() {
                        ui.label(egui::RichText::new("No saved presets yet.").color(DIM));
                    }
                    // empty space below the list = drop target for the top level
                    let h = ui.available_height().max(28.0);
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), h), egui::Sense::hover());
                    if let Some(item) = &dragging {
                        if !parent_of(&item.rel).is_empty() {
                            ui.painter().text(
                                rect.left_top() + egui::vec2(6.0, 4.0),
                                egui::Align2::LEFT_TOP,
                                "drop here: move to the top level",
                                egui::FontId::proportional(12.0),
                                DIM,
                            );
                        }
                    }
                    cx.drop_target(ui, rect, "");
                });
                actions.append(&mut cx.actions);

                // drag ghost
                if let (Some(item), Some(pos)) = (&dragging, ctx.pointer_interact_pos()) {
                    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("mcpsynth_drag")));
                    let icon = if item.is_folder { ICON_FOLDER } else { "♪" };
                    painter.text(
                        pos + egui::vec2(14.0, 6.0),
                        egui::Align2::LEFT_TOP,
                        format!("{icon} {}", item.name),
                        egui::FontId::proportional(13.0),
                        ACCENT,
                    );
                }
                if released && dragging.is_some() {
                    egui::DragAndDrop::clear_payload(ctx);
                }
            });

            egui::CentralPanel::default().show(ctx, |ui| {
                ui.add_space(4.0);
                // auditioning: the agent's test bin, or presets shared by the community
                ui.horizontal(|ui| {
                    if ui.selectable_label(!st.tab_community, egui::RichText::new("Test bin").heading()).clicked() {
                        st.tab_community = false;
                    }
                    if ui.selectable_label(st.tab_community, egui::RichText::new("Community").heading()).clicked() {
                        st.tab_community = true;
                    }
                });
                if st.tab_community {
                    community_panel(ui, st, &shared, &loaded);
                    return;
                }
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("{} presets", snap.test.len())).color(DIM));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(err) = reveal_button(ui, protocol::test_dir(&id), "test bin") {
                            st.message = Some(err);
                        }
                    });
                });
                ui.label(
                    egui::RichText::new(format!(
                        "Click to audition · {ICON_SAVE} save to library (stays loaded) · {ICON_REJECT} reject"
                    ))
                    .color(DIM)
                    .small(),
                );
                ui.separator();
                egui::ScrollArea::vertical().id_salt("test_scroll").show(ui, |ui| {
                    if snap.test.is_empty() {
                        ui.label(egui::RichText::new(format!("Empty. Ask your agent to send presets to \"{name}\".")).color(DIM));
                    }
                    for e in &snap.test {
                        let key = Key::Test(e.file.clone());
                        let is_loaded = loaded.source == "test" && loaded.file == e.file;
                        let confirming = matches!(&st.pending, Some(Pending::Save { file, .. }) if *file == e.file);
                        let text = preset_text(e, is_loaded);
                        let (resp, action, end, _) = row(
                            ui,
                            &mut st.rename,
                            &key,
                            0.0,
                            if is_loaded { Look::Loaded } else { Look::Plain },
                            egui::Sense::click(),
                            |ui| name_label(ui, text),
                            |ui, _| {
                                if confirming {
                                    if ui.button("Cancel").clicked() {
                                        return Some(Action::CancelPending);
                                    }
                                    if ui.button("Save anyway").clicked() {
                                        return Some(Action::SaveAnyway);
                                    }
                                    ui.label(egui::RichText::new(format!("{ICON_WARN} name exists")).color(WARN))
                                        .on_hover_text("The library's top level already has a preset with this name.");
                                    return None;
                                }
                                if icon_button(ui, ICON_REJECT, "Reject (moved to rejected/, the agent can see it)") {
                                    return Some(Action::Reject(e.file.clone()));
                                }
                                if icon_button(ui, ICON_SAVE, "Save to the library (stays loaded)") {
                                    return Some(Action::Save { file: e.file.clone(), name: e.name.clone() });
                                }
                                None
                            },
                        );
                        let resp = preset_tip(resp.on_hover_cursor(egui::CursorIcon::PointingHand), e);
                        if let Some(a) = action {
                            actions.push(a);
                        } else if resp.clicked() {
                            actions.push(Action::Click { key: key.clone(), double: resp.double_clicked() });
                        }
                        if let Some(end) = end {
                            actions.push(Action::RenameDone {
                                key,
                                commit: match end {
                                    RenameEnd::Commit(s) => Some(s),
                                    RenameEnd::Cancel => None,
                                },
                            });
                        }
                    }
                });
            });

            for a in actions {
                apply(st, &shared, &id, &snap.library, &snap.folders, &snap.test, now, a);
            }
            // a preset was loaded: its knobs start where the preset says (the host records it like a knob turn)
            if let Some(m) = st.load_macros.take() {
                for (p, v) in params.macros().into_iter().zip(m) {
                    setter.begin_set_parameter(p);
                    setter.set_parameter(p, v);
                    setter.end_set_parameter(p);
                }
            }
            // a text field is being edited: take the keyboard from the host (see focus.rs)
            st.keyboard.update(ctx.wants_keyboard_input());
        },
    )?;
    Some(Box::new(ParentTracking { inner, parent }))
}
