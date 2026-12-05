# McpSynth

An agent-programmable synthesizer. This is the **v0.1 reference prototype**: a Python engine,
an offline renderer, audio analysis and an MCP server. Its purpose is to answer one question cheaply,
before any real-time C++/Rust work starts:

> Can a CLI agent turn "10 peaceful presets for a space scene" into sounds that are actually good?

## What's here

```
mcpsynth/
  schema.py    patch format (pydantic): units, ranges, defaults, mod matrix validation
  tables.py    band-limited wavetables, built per note (VA shapes are tables too)
  engine.py    offline renderer: oscillators (va, wavetable, fm, noise; optional fixed pitch and own envelope),
               unison, filters, envelopes, tempo-syncable LFOs, mod matrix, poly/mono/legato voices with glide
               → stereo float audio. Deterministic per seed.
  fx.py        eq, distortion (4x oversampled, 32-sample latency), chorus, tempo-syncable delay, 16-line modulated FDN reverb
  analysis.py  loudness (BS.1770), brightness, band energy, attack, movement, width, tail,
               plain-language descriptors and warnings
  plot.py      spectrogram + level image (the agent "looks" at sound), batch contact sheets
  studio.py    render / batch / presets / playback, shared by the CLI and MCP
  server.py    MCP server (stdio)
  cli.py       command line
docs/GUIDE.md  the agent's sound-design manual: workflow, reference, recipes, reading analysis
presets/examples/  six hand-made reference patches (pad, bell, choir, pluck, bass, wind texture)
tests/         DSP correctness tests (pitch, aliasing, filter response, RT60, delay, determinism…)
```

## Use it

```bash
python3 -m venv .venv && .venv/bin/pip install -e .   # already done here

.venv/bin/mcpsynth render presets/examples/glass-bell.json -p plucks --play
.venv/bin/mcpsynth batch presets/examples/*.json -p chord
.venv/bin/mcpsynth analyze some-reference.wav
.venv/bin/python -m pytest -q tests
```

Output goes to `renders/`: WAV (32-bit float, 48 kHz), PNG spectrogram, and JSON (patch + analysis).

### With Claude Code

`.mcp.json` registers the server for this project. Start Claude Code in this folder, approve the
`mcpsynth` server, and ask for sounds:

> Make me 10 presets for a peaceful but slightly unsettling space-exploration scene. Save them in a folder.

Tools: `synth_guide`, `validate_patch`, `render`, `render_batch`, `analyze_wav`, `play`,
`save_preset`, `list_presets`, `load_preset`.

## The plugin (rust/)

A VST3/CLAP plugin built with [nih-plug](https://github.com/robbert-vdh/nih-plug): a minimal UI with your
saved **library** on the left (searchable) and a **test bin** on the right that your agent fills. Click to
audition live in the DAW, 💾 to save, 👎 to reject. The library can have folders (drag presets onto them); a slow second click on a row renames it; hovering a library row reveals export and delete (deleted items go to `library/.trash/`). Each instance has a name (e.g. `synth 13`) that you
use when talking to the agent. Plan and protocol: [docs/PLUGIN_PLAN.md](docs/PLUGIN_PLAN.md).

```bash
cd rust
cargo xtask bundle mcpsynth-plugin --release        # -> target/bundled/McpSynth.vst3, McpSynth.clap
cp -r target/bundled/McpSynth.vst3 ~/.vst3/ && cp target/bundled/McpSynth.clap ~/.clap/
cargo build --release -p mcpsynth-core               # offline renderer used by tests/test_golden.py
MCPSYNTH_DATA=/tmp/x cargo run -p mcpsynth-plugin --example headless   # protocol check without a DAW
```

**Prebuilt bundles** for Linux, Windows and macOS come from GitHub Actions
([.github/workflows/build.yml](.github/workflows/build.yml)): every push uploads them as workflow artifacts, and a
`v*` tag publishes a release. Install locations: Windows `C:\Program Files\Common Files\VST3\` and `...\CLAP\`;
macOS `~/Library/Audio/Plug-Ins/VST3/` and `.../CLAP/`. The macOS build is unsigned: after copying, run
`xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/VST3/McpSynth.vst3` (same for the .clap), or the
DAW refuses to load it.

Status: milestone 4 done. The plugin plays every patch feature (all oscillator types, filters, envelopes, LFOs, the
mod matrix, mono/legato with glide, and all effects), matching the Python reference to about -100 dB (26 golden
tests). CPU: `cargo run --release -p mcpsynth-core --example bench` (voices) and `--example fxbench` (effects).

## Design decisions (from the brainstorm)

- **The synth exposes precise parameters; the LLM translates intent.** No "make it ethereal" endpoint.
  The sound-design knowledge lives in `docs/GUIDE.md` and the example presets.
- **Physical units everywhere** (Hz, s, dB, semitones, octaves for filter modulation), defaults for everything,
  validation errors that name the path and the allowed range.
- **Feedback loop first.** Agents can't hear, so every render returns a spectrogram image, numbers,
  and descriptors; `play` puts the human ear in the loop.
- **One engine, many oscillator types.** VA, wavetable and FM share an oscillator slot; noise too.
- **Offline render = reference.** The future real-time plugin must reproduce this engine's output.

## Known limitations

- Python, offline only (renders take ~0.2-1.5 s). No DAW plugin yet.
- Filter modulation is computed in 64-sample blocks (may zipper with extreme, fast sweeps).
- Wavetables are built per MIDI note; during glides and pitch modulation the voice uses the table of the current
  pitch rounded up (switching tables at semitone boundaries), so the formant table's vowels follow in steps.
- No cross-oscillator FM, FM feedback, oscillator sync, ring modulation, granular/sample or physical-modeling engines.
- Analysis is coarse and its thresholds are calibrated on a few dozen sounds. It judges shape and failures, not beauty.

## Next steps

1. **Run the experiment**: ask an agent for preset sets, listen, and note where it fails
   (wrong parameters? bad analysis readings? missing engine features?). Let that drive what comes next.
2. Optional text–audio scoring with a CLAP model as an extra "ear" (heavy dependency: torch).
3. Port the engine to Rust (`nih-plug`, VST3 + CLAP), checked against this renderer's output;
   the plugin loads patch JSON files, e.g. by watching the presets folder.
4. More engines once the experiment shows a need: granular (with a sample library), physical modeling.
