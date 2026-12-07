//! McpSynth core: patch format and real-time engine. The Python renderer in `mcpsynth/` is the reference.
pub mod engine;
pub mod fx;
pub mod patch;
pub mod samples;
pub mod stream;
pub mod tables;

pub use engine::{compile, render, CompiledPatch, Controllers, Note, Synth};
pub use patch::Patch;
