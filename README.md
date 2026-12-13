# McpSynth

[![build](https://github.com/MomoPewpew/McpSynth/actions/workflows/build.yml/badge.svg)](https://github.com/MomoPewpew/McpSynth/actions/workflows/build.yml)

**A synthesizer you program by talking to an AI agent.** Load McpSynth in your DAW and ask your agent (e.g. Claude
Code) for *"five dreamy ambient pads with a long reverb in synth 1"*. A moment later the presets show up in the
plugin, ready to audition on your own keyboard. Keep what you like, reject the rest, and ask for variations.

Agents can't hear, so McpSynth gives them the next best thing. Every sound they design is rendered offline and
returned as a spectrogram image, loudness and timbre numbers, and plain-language descriptors ("bright", "slow swell",
"long tail"). The agent iterates until the sound matches your request and sends it to your plugin. Then it tells you
in a sentence or two how it got there.

## How it works

```
 you ──"make me an acid bassline in synth 1"──▶ agent ──MCP──▶ McpSynth server (Python)
                                                                 renders, analyzes, iterates
                                                                         │ preset JSON
                                                                         ▼
 your DAW ◀── plays live ── McpSynth plugin (VST3/CLAP)  ◀── test bin (~/.mcpsynth/instances/…)
```

- **The plugin** (Rust, [nih-plug](https://github.com/robbert-vdh/nih-plug)) is a full real-time synth with a
  minimal UI. Your saved **library** is on the left (searchable, with folders), and a **test bin** that the agent
  fills is on the right. Click a preset to audition it (hold a chord and click through them: the held notes switch to each new sound), 💾 to
  save it to the library, 👎 to reject it. Each instance
  has a name (`synth 1`, `synth 2`, …) that you use when talking to the agent.
- **The MCP server** (Python) holds the reference engine, the renderer and the analysis. Its tools let the agent
  render sounds, look at them, play them to you, save presets and send them to a plugin instance.
- **Both engines produce the same sound.** The plugin matches the Python reference to about -100 dB, checked by
  101 golden cases, each at 48, 44.1 and 96 kHz, on every build.

## The synth

- **Oscillators** (up to 4):
  - Virtual analog: saw, square, pulse with PWM, triangle, sine.
  - Wavetables: basic shapes, pulse width, harmonic sweep, formant vowels, odd/even, digital, or your own: drawn
    as harmonics by the agent, or imported from single-cycle and Serum/Vital-style WAVs (stored in the preset).
  - 2-operator FM, with feedback.
  - Physical models: plucked, struck or bowed strings (with a real friction bow, string stiffness and instrument bodies), struck
    or bowed bars, bells, glass, drums and plates, and blown tubes: clarinet, flute and brass.
  - Granular: clouds of grains from a wavetable, any sample (scrub through a recording, stretch it, freeze
    it) or the live Sidechain input (a rolling buffer you can scrub back through and freeze from a knob), scattered in pitch (optionally snapped to octaves and fifths for a shimmer), position, stereo and time.
  - Sampler: recorded samples mapped to keys and velocities, with loops, round robin and random variations;
    imports SFZ instruments (multi-sampled pianos, drums…) and single files, with release samples (key-up noises)
    and disk streaming, so big instruments cost little memory. Samples stay in a local store, so presets stay small,
    and a preset carries a recipe (the pack's own download link) that rebuilds its instrument on another computer.
  - White, pink or brown noise.

  Each has unison (detune, stereo spread), its own pitch and pan, and optionally a fixed frequency and its own
  envelope. Oscillators can interact: hard sync (band-limited), ring modulation and cross FM.
- **Filters**: up to 2, in series or parallel (blendable). Lowpass, highpass, bandpass or notch at 12 or 24 dB,
  a self-oscillating transistor-ladder lowpass, a tuned comb and a vowel (formant) filter, with resonance, drive,
  key tracking and audio-rate filter FM.
- **Modulation**:
  - Sources: the amp envelope plus 2 free envelopes (with delay, hold, attack curve and looping); 4 LFOs; velocity,
    key tracking and per-note random.
  - LFO shapes: sine, triangle, saw, square, sample & hold, smooth random. LFOs can sync to tempo (locked to your
    song's bars), retrigger per note and fade in.
  - A mod matrix routes the sources to pitch, oscillator levels and pans, wavetable position, pulse width, FM index,
    filter cutoff and resonance, and overall level and pan. A route can be scaled by a second source
    (`via`), e.g. an LFO's vibrato depth by the mod wheel.
- **Macro knobs**: each preset gets up to 4 knobs that the agent names and wires for that sound (*Brightness*,
  *Space*, *Grit*…). One knob can move several settings at once, including effect mix, drive, delay feedback and
  reverb length. They're regular plugin parameters, so you can automate them and map them to a MIDI controller.
- **Plays like an instrument**: pitch-bend wheel (range set per preset), sustain pedal, and the mod wheel and
  aftertouch as modulation sources the agent wires per sound (vibrato on the wheel for leads, filter swells on
  pressure for pads…).
- **MPE and per-note expression**: on MPE controllers (Seaboard, LinnStrument, Osmose…) every finger has its own
  pressure, slide and pitch bend; polyphonic aftertouch and the host's per-note expressions (CLAP / VST3, MIDI 2.0)
  work too, including per-note volume and pan. Release velocity (how fast you let go) is a source too, and CLAP
  hosts with polyphonic modulation (Bitwig) can move the macro knobs per note.
- **Voices**: polyphonic, mono or legato, with glide; chord memory; a tempo-synced arpeggiator (up, down,
  up-down, as played, random, chord; 1-4 octaves; gate).
- **Community presets**: browse and audition presets shared by other users in the plugin's Community tab
  (opt-in network) or through your agent; share your own with a pull request to
  [McpSynth-presets](https://github.com/MomoPewpew/McpSynth-presets) (your agent can open it for you).
- **Microtuning**: any equal division or Scala-style scale (cents or ratios) per preset, plus per-note tuning from
  the host (CLAP / VST3 note expressions).
- **Effects**: EQ; distortion (soft, hard, fold, bitcrush; oversampled); chorus; phaser; flanger; tempo-synced
  delay with ping-pong; a lush 16-line reverb with optional shimmer (octave-climbing feedback); compressor/limiter with a sidechain input (route a kick to it for ducking and pumping); stereo widener. Effect parameters move with
  macro knobs or tempo-synced LFOs.
- **Lightweight**: a typical voice uses about 0.3% of one CPU core.

Patches are plain JSON in physical units (Hz, seconds, dB, semitones). The full format is the agent's manual,
[docs/GUIDE.md](docs/GUIDE.md), which also has sound-design recipes.

## Getting started

You need Python 3.11+ and an MCP-capable agent. These instructions use
[Claude Code](https://claude.com/claude-code).

1. **Install the plugin.** Download the zip for your system from the
   [latest build](https://github.com/MomoPewpew/McpSynth/actions/workflows/build.yml) or a
   [release](https://github.com/MomoPewpew/McpSynth/releases). Copy `McpSynth.vst3` and `McpSynth.clap` to:

   | | VST3 | CLAP |
   |---|---|---|
   | Linux | `~/.vst3/` | `~/.clap/` |
   | Windows | `C:\Program Files\Common Files\VST3\` | `C:\Program Files\Common Files\CLAP\` |
   | macOS | `~/Library/Audio/Plug-Ins/VST3/` | `~/Library/Audio/Plug-Ins/CLAP/` |

   The macOS build is unsigned, so your DAW will refuse to load it until you run this once for each bundle:

   ```bash
   xattr -dr com.apple.quarantine <path to the bundle>
   ```

2. **Install the MCP server.**

   ```bash
   git clone https://github.com/MomoPewpew/McpSynth && cd McpSynth
   python3 -m venv .venv && .venv/bin/pip install -e .
   ```

3. **Connect your agent.** If you start Claude Code inside the `McpSynth` folder, it picks up the server from
   `.mcp.json`; approve it when asked. To use it from any folder instead, register it once:

   ```bash
   claude mcp add --scope user mcpsynth -- /path/to/McpSynth/.venv/bin/python -m mcpsynth.server
   ```

   On Windows the interpreter is `.venv\Scripts\python.exe`.

4. **Make sounds.** Put McpSynth on an instrument track; its UI shows its name, e.g. `synth 1`. Then ask:

   > Make me 4 ambient pads with long reverb in synth 1.

   > The second one is great, make three variations that are darker.

   > Make me an acid bassline with lots of glide.

The plugin and the server talk through files in `~/.mcpsynth/`. Saved presets live in `library/`, and each plugin's
test bin lives in `instances/`. Set `MCPSYNTH_DATA` to move this folder. The 📂 buttons in the plugin open it.

### Without a DAW

The server can also render sounds and play them on its own, and there's a command line:

```bash
.venv/bin/mcpsynth render presets/examples/glass-bell.json -p plucks --play
.venv/bin/mcpsynth batch presets/space-scene/*.json -p chord     # writes a spectrogram contact sheet
.venv/bin/mcpsynth analyze some-reference.wav
```

Output goes to `renders/`: WAV (32-bit float, 48 kHz), PNG spectrogram, and JSON (patch + analysis).

### Demo presets

`presets/` holds:
- `space-scene/`: ten sounds the agent made for a peaceful, slightly unsettling space scene.
- `ambient-pads/`: four pads the agent made.
- `examples/`: hand-made reference patches.

Copy any of them into `~/.mcpsynth/library/` to see them in the plugin.

## MCP tools

| Tool | What it does |
|---|---|
| `synth_guide` | Returns the patch format, units, recipes and how to read the analysis. |
| `validate_patch` | Checks a patch; errors name the field and the allowed range. |
| `render`, `render_batch` | Render to WAV and return the analysis plus a spectrogram (a contact sheet for batches). |
| `analyze_wav` | Analyzes any audio file, such as a reference sound you want matched. |
| `match_audio` | Builds patches that sound like a recorded note (or a note picked from a phrase): analysis picks the layouts, a 2-minute search refines them, and you choose by ear. |
| `match_key_tracking` | Makes a patch change across the keyboard like a multisampled instrument: key routes for level, brightness, decay and inharmonicity. |
| `match_excitation` | Commuted excitation: shapes a hammered string's blow per key so its partials start at a multisampled instrument's levels (a piano's bass: strings, not a drum). Friction bows get a smooth tone curve and loudness per key (a violin). |
| `match_harmonics` | Fits a layer's own settings (a string's hammer, a filter, FM index) and the amp envelope to recorded notes' harmonics over time, returning a few different candidates to choose between by ear. |
| `match_partials` | Tunes, levels and fades a patch's layers to the partials of recorded hits of one note, adding a sine layer for a missing partial. |
| `match_round_robins` | Makes a patch vary from note to note the way recorded round robins of one note do: per-note random ranges on the parameters that matter. |
| `import_wavetable`, `import_sample`, `import_sfz` | Bring your own wavetables, samples and SFZ instruments in. |
| `fetch_samples` | Rebuild a sampler preset's instrument from its recipe (the pack's own download) on a new computer. |
| `play`, `stop` | Play renders on your speakers. |
| `save_preset`, `list_presets`, `load_preset` | Manage the shared preset library, with folders. |
| `list_instances`, `send_to_instance`, `get_instance` | Find the plugins open in your DAW, fill their test bins, and see what you saved or rejected. |

## Repository

```
mcpsynth/        Python: patch schema, reference engine, effects, analysis, plots, MCP server, CLI
rust/core/       real-time engine (allocation-free), checked against the Python reference
rust/plugin/     the VST3/CLAP plugin: UI, preset protocol, host integration
docs/GUIDE.md    the agent's sound-design manual
docs/PLUGIN_PLAN.md  plugin design, file protocol and milestones
presets/         demo preset sets
tests/           DSP tests and the Rust-vs-Python golden tests
```

### Building from source

```bash
.venv/bin/pip install pytest && .venv/bin/python -m pytest -q tests   # Python tests

cd rust
cargo test --release --workspace
cargo xtask bundle mcpsynth-plugin --release   # -> target/bundled/McpSynth.vst3, McpSynth.clap
cargo build --release -p mcpsynth-core          # the renderer the golden tests compare against
cargo run --release -p mcpsynth-core --example bench     # CPU per voice (fxbench: per effect)
```

On Linux the plugin needs the usual X11/ALSA/JACK development packages; the workflow file lists them. GitHub
Actions builds and tests all three platforms on every push, and a `v*` tag publishes a release.

## Design

- **The synth exposes precise parameters; the agent translates intent.** There is no "make it ethereal" knob. The
  sound-design knowledge lives in the guide and the example presets.
- **Physical units everywhere**, defaults for everything, and validation errors that say what to fix.
- **Feedback loop first.** Agents can't hear, so every render comes back as an image, numbers and words, and `play`
  puts your ears in the loop.
- **One reference engine.** The Python renderer defines the sound. The real-time plugin must reproduce it, and the
  golden tests hold it to that.
- **Presets stay yours.** They're plain JSON files in a folder you can open, back up and share.

## Known limitations

- Sampler presets travel only through their source: the pack must still be downloadable from its publisher (zip,
  tar, or 7z with 7-Zip installed). Presets with inline zones or sample-granular can't go to other computers or the
  community library. Live-input granular hears nothing offline unless the patch names an input_preview sample.
- Release samples ignore the sustain pedal's state at key-up, and SFZ controller conditions are fixed at import.
- Beyond its macro knobs, the plugin has no controls: for deeper changes, ask the agent or edit the JSON.
- Automation lanes show the macros as "Macro 1" to "Macro 4"; only the plugin's own UI shows their names.
- During glides and pitch modulation, wavetables switch at semitone boundaries, so formant vowels follow in steps.
- The analysis judges shape and obvious failures (too quiet, clipping, harsh, muddy), not beauty. Your ears are
  the final judge.
- The macOS build is unsigned.

## License

GPL-3.0, see [LICENSE](LICENSE).
