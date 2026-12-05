//! Minimal UI: library (left, searchable) | test bin (right). Click = load, Save = move to library, ✕ = reject.

use crate::protocol::{self, Entry, Loaded};
use crate::{Shared, SynthParams};
use nih_plug::prelude::Editor;
use nih_plug_egui::{create_egui_editor, egui};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

struct UiState {
    name_buf: String,
    editing_name: bool,
    search: String,
    message: Option<String>,
}

const ACCENT: egui::Color32 = egui::Color32::from_rgb(110, 190, 255);
const DIM: egui::Color32 = egui::Color32::from_rgb(140, 140, 150);

fn load(shared: &Shared, source: &str, dir: std::path::PathBuf, e: &Entry) -> Result<(), String> {
    let json = std::fs::read_to_string(dir.join(&e.file)).map_err(|err| format!("can't read {}: {err}", e.file))?;
    mcpsynth_core::Patch::from_json(&json).map_err(|err| format!("{}: {err}", e.file))?;
    let mut p = shared.persist.write().unwrap();
    p.patch_json = json;
    p.loaded = Loaded { name: e.name.clone(), source: source.into(), file: e.file.clone() };
    drop(p);
    shared.dirty.store(true, Ordering::Relaxed);
    Ok(())
}

fn entry_row(ui: &mut egui::Ui, e: &Entry, is_loaded: bool) -> egui::Response {
    let text = if is_loaded {
        egui::RichText::new(format!("▶ {}", e.name)).color(ACCENT).strong()
    } else {
        egui::RichText::new(&e.name)
    };
    let mut r = ui.add(egui::Button::new(text).frame(false).wrap_mode(egui::TextWrapMode::Truncate));
    if !e.description.is_empty() || !e.tags.is_empty() {
        let tip = if e.tags.is_empty() { e.description.clone() } else { format!("{}\n\n{}", e.description, e.tags.join(", ")) };
        r = r.on_hover_text(tip);
    }
    r
}

pub fn create(params: Arc<SynthParams>, shared: Arc<Shared>) -> Option<Box<dyn Editor>> {
    let state = UiState { name_buf: String::new(), editing_name: false, search: String::new(), message: None };
    create_egui_editor(
        params.editor_state.clone(),
        state,
        |ctx, _| {
            ctx.set_visuals(egui::Visuals::dark());
        },
        move |ctx, _setter, st| {
            ctx.request_repaint_after(Duration::from_millis(300));
            let snap = shared.snapshot.lock().unwrap().clone();
            let (id, name, loaded) = {
                let p = shared.persist.read().unwrap();
                (p.instance_id.clone(), p.instance_name.clone(), p.loaded.clone())
            };
            if !st.editing_name {
                st.name_buf = name.clone();
            }

            egui::TopBottomPanel::top("header").show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("McpSynth").strong());
                    ui.separator();
                    ui.label("instance");
                    let r = ui.add(egui::TextEdit::singleline(&mut st.name_buf).desired_width(110.0))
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
                        "test" => "test bin",
                        "library" => "library",
                        _ => "project",
                    };
                    ui.label(egui::RichText::new(format!("({src})")).color(DIM));
                });
                if !snap.unsupported.is_empty() {
                    ui.label(
                        egui::RichText::new(format!("Not in the plugin engine yet (ignored): {}", snap.unsupported.join(", ")))
                            .color(egui::Color32::from_rgb(230, 180, 90))
                            .small(),
                    );
                }
                if let Some(e) = snap.error.as_ref().or(st.message.as_ref()) {
                    ui.label(egui::RichText::new(e).color(egui::Color32::from_rgb(240, 110, 110)).small());
                }
                ui.add_space(2.0);
            });

            egui::SidePanel::left("library").resizable(true).default_width(370.0).show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.heading("Library");
                    ui.label(egui::RichText::new(format!("{}", snap.library.len())).color(DIM));
                });
                ui.add(egui::TextEdit::singleline(&mut st.search).hint_text("search name, tags, description").desired_width(f32::INFINITY));
                ui.separator();
                let q = st.search.to_lowercase();
                egui::ScrollArea::vertical().id_salt("lib_scroll").show(ui, |ui| {
                    let mut shown = 0;
                    for e in snap.library.iter().filter(|e| {
                        q.is_empty()
                            || e.name.to_lowercase().contains(&q)
                            || e.description.to_lowercase().contains(&q)
                            || e.tags.iter().any(|t| t.to_lowercase().contains(&q))
                    }) {
                        shown += 1;
                        let is_loaded = loaded.source == "library" && loaded.file == e.file;
                        if entry_row(ui, e, is_loaded).clicked() {
                            st.message = load(&shared, "library", protocol::library_dir(), e).err();
                        }
                    }
                    if shown == 0 {
                        ui.label(egui::RichText::new(if snap.library.is_empty() { "No saved presets yet." } else { "No matches." }).color(DIM));
                    }
                });
            });

            egui::CentralPanel::default().show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.heading("Test bin");
                    ui.label(egui::RichText::new(format!("{}", snap.test.len())).color(DIM));
                });
                ui.label(egui::RichText::new("Click to audition · Save keeps it in the library · ✕ rejects").color(DIM).small());
                ui.separator();
                egui::ScrollArea::vertical().id_salt("test_scroll").show(ui, |ui| {
                    if snap.test.is_empty() {
                        ui.label(egui::RichText::new(format!("Empty. Ask your agent to send presets to \"{name}\".")).color(DIM));
                    }
                    for e in &snap.test {
                        let is_loaded = loaded.source == "test" && loaded.file == e.file;
                        ui.horizontal(|ui| {
                            if ui.small_button("✕").on_hover_text("Reject (moved to rejected/, the agent can see it)").clicked() {
                                st.message = protocol::reject(&id, &e.file).err().map(|err| format!("reject failed: {err}"));
                                shared.dirty.store(true, Ordering::Relaxed);
                            }
                            if ui.small_button("Save").on_hover_text("Move to the library (stays loaded)").clicked() {
                                match protocol::save_to_library(&id, &e.file, &e.name) {
                                    Ok(new_file) => {
                                        if is_loaded {
                                            let mut p = shared.persist.write().unwrap();
                                            p.loaded = Loaded { name: e.name.clone(), source: "library".into(), file: new_file };
                                        }
                                        st.message = None;
                                    }
                                    Err(err) => st.message = Some(format!("save failed: {err}")),
                                }
                                shared.dirty.store(true, Ordering::Relaxed);
                            }
                            if entry_row(ui, e, is_loaded).clicked() {
                                st.message = load(&shared, "test", protocol::test_dir(&id), e).err();
                            }
                        });
                    }
                });
            });
        },
    )
}
