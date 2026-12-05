//! Keyboard focus for the plugin's text fields.
//!
//! On Linux, hosts such as Ardour handle key presses in their own window and treat letters as shortcuts, so
//! typing a preset name would trigger host commands. baseview (under nih_plug_egui) can't take keyboard focus
//! on X11 (`Window::focus` is unimplemented there), so while one of our text fields is being edited we ask the
//! X server directly to send key presses to the plugin's window, and give focus back afterwards.
//! On other platforms this does nothing (their hosts forward keys to a focused plugin window).

use nih_plug::prelude::{Editor, GuiContext, ParentWindowHandle};
use std::any::Any;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// Wraps an editor to remember the host's parent window (an X11 window id on Linux).
pub struct ParentTracking {
    pub inner: Box<dyn Editor>,
    pub parent: Arc<AtomicU32>,
}

impl Editor for ParentTracking {
    fn spawn(&self, parent: ParentWindowHandle, context: Arc<dyn GuiContext>) -> Box<dyn Any + Send> {
        if let ParentWindowHandle::X11Window(id) = parent {
            self.parent.store(id, Ordering::Relaxed);
        }
        self.inner.spawn(parent, context)
    }
    fn size(&self) -> (u32, u32) {
        self.inner.size()
    }
    fn set_scale_factor(&self, factor: f32) -> bool {
        self.inner.set_scale_factor(factor)
    }
    fn param_value_changed(&self, id: &str, normalized_value: f32) {
        self.inner.param_value_changed(id, normalized_value)
    }
    fn param_modulation_changed(&self, id: &str, modulation_offset: f32) {
        self.inner.param_modulation_changed(id, modulation_offset)
    }
    fn param_values_changed(&self) {
        self.inner.param_values_changed()
    }
}

/// Call `update(ctx.wants_keyboard_input())` every frame.
pub struct KeyboardGrab {
    parent: Arc<AtomicU32>,
    /// `Some(previous focus)` while we hold the keyboard
    held: Option<u32>,
    #[cfg(target_os = "linux")]
    conn: Option<x11rb::rust_connection::RustConnection>,
}

impl KeyboardGrab {
    pub fn new(parent: Arc<AtomicU32>) -> Self {
        Self {
            parent,
            held: None,
            #[cfg(target_os = "linux")]
            conn: None,
        }
    }

    pub fn update(&mut self, wants_keyboard: bool) {
        match (wants_keyboard, self.held.is_some()) {
            // 0 = "nothing to restore" when grabbing failed (we still don't retry every frame)
            (true, false) => self.held = Some(self.grab().unwrap_or(0)),
            (false, true) => {
                let prev = self.held.take().unwrap();
                self.release(prev);
            }
            _ => {}
        }
    }

    #[cfg(target_os = "linux")]
    fn grab(&mut self) -> Option<u32> {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::{ConnectionExt, InputFocus};
        let parent = self.parent.load(Ordering::Relaxed);
        if parent == 0 {
            return None;
        }
        if self.conn.is_none() {
            self.conn = x11rb::connect(None).ok().map(|(c, _)| c);
        }
        let c = self.conn.as_ref()?;
        // baseview's window is the (last) child of the host's parent window
        let tree = c.query_tree(parent).ok()?.reply().ok()?;
        let target = *tree.children.last()?;
        let prev = c.get_input_focus().ok()?.reply().ok()?.focus;
        c.set_input_focus(InputFocus::PARENT, target, x11rb::CURRENT_TIME).ok()?.check().ok()?;
        c.flush().ok()?;
        Some(prev)
    }

    #[cfg(target_os = "linux")]
    fn release(&mut self, prev: u32) {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::{ConnectionExt, InputFocus};
        if prev == 0 {
            return;
        }
        if let Some(c) = &self.conn {
            // the previous window may be gone; nothing to do then
            if let Ok(cookie) = c.set_input_focus(InputFocus::PARENT, prev, x11rb::CURRENT_TIME) {
                let _ = cookie.check();
            }
            let _ = c.flush();
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn grab(&mut self) -> Option<u32> {
        None
    }

    #[cfg(not(target_os = "linux"))]
    fn release(&mut self, _prev: u32) {}
}
