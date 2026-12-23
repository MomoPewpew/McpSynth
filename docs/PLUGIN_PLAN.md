# McpSynth plugin: plan

## The workflow it serves

> "We're doing something that sounds like Stranger Things. Make me 5 pads in synth 13, and 5 melodies in synth 14."

1. Every plugin instance in the DAW has a short, editable **name** (`synth 13`). The agent addresses instances by name.
2. The agent writes patches into that instance's **test bin**. They appear on the right side of the plugin UI.
3. Clicking a test preset loads it instantly; the user plays it live in the DAW.
4. The agent can see what's in each test bin and which preset is loaded, so "make 3 versions of the third melody
   with different filter levels" works: it reads that patch and writes variations back into the bin.
5. **Save** (💾) moves a test preset into the shared **library** (left side, with search) and keeps it loaded.
   **Reject** (👎) removes it from the test bin.

The plugin UI is deliberately minimal: library | test bin, a loaded-preset header, nothing else. Sound design
happens through the agent.

## Architecture

```
 Claude Code ──MCP──▶ mcpsynth server (Python)          DAW
                          │  writes/reads files            │
                          ▼                                ▼
                  ~/.mcpsynth/  ◀──── polls / writes ──── McpSynth plugin instance(s) (Rust, nih-plug)
                    library/*.json                         ├─ GUI thread: egui, library | test bin
                    instances/<id>/instance.json           ├─ worker thread: heartbeat, folder polling,
                    instances/<id>/test/*.json             │    patch compilation (tables)
                                                           └─ audio thread: voices, lock-free patch swap
```

**Why files, not sockets:** survives DAW restarts and plugin reloads, works with any number of instances,
needs no ports or discovery, is easy to inspect and debug, and the agent can read a patch the same way it reads
any file. Latency of a 250 ms poll is irrelevant for "click to audition".

### Protocol (data directory, `~/.mcpsynth`, override with `MCPSYNTH_DATA`)

| path | written by | content |
|---|---|---|
| `library/<slug>.json` | plugin (save), agent | saved patches (the left list) |
| `instances/<id>/instance.json` | plugin, every 2 s + on change | `{id, name, pid, heartbeat_unix, loaded: {name, source, file}, test: [{file, name, description}]}` |
| `instances/<id>/test/<NN>-<slug>.json` | agent | test-bin patches; `NN` keeps the agent's order |

- `<id>` is a random id stored in the DAW project, so an instance keeps its name and test bin across sessions.
- An instance counts as alive if its heartbeat is < 10 s old. New instances pick the lowest free `synth N`.
- Writers use write-to-temp + rename, so a reader never sees half a file.
- The DAW project also stores the loaded patch JSON itself: a project recalls its sound even if files change.

### Engine port

- `rust/core` (`mcpsynth-core`): patch structs (serde mirror of `schema.py`), DSP, and an offline `render` binary.
- `rust/plugin` (`mcpsynth-plugin`): nih-plug wrapper (VST3 + CLAP), egui UI, file protocol.
- **The Python renderer is the reference.** Golden tests render the same patch + notes with both engines and
  compare. Real-time constraints (no allocation, no locks on the audio thread) are met by compiling a patch
  (building wavetables etc.) on the worker thread and handing it to the audio thread through a lock-free queue.
- Python validates patches; Rust accepts anything that parses and reports unsupported features in the UI
  instead of failing.

## Milestones

1. **Skeleton (done).** Plugin builds as VST3 + CLAP and loads in Ardour. Full patch parsing.
   Engine subset: VA oscillators (band-limited tables, unison, pulse width), amp envelope, velocity, polyphony.
   Complete UX: instance name, library with search, test bin, click-to-load, save, reject. File protocol and
   MCP tools (`list_instances`, `send_to_instance`, `get_instance`). Golden test against Python for a VA patch.
   Unsupported patch features are listed in the UI.
2. **Full voice (done):** wavetable, FM, noise oscillators; filters; mod envelopes; LFOs; mod matrix;
   mono/legato/glide (held-note stack); fixed pitch; per-osc envelopes; host tempo for synced LFOs. Golden tests
   per feature (17 cases, Rust within -100 dB of Python). To make this possible the Python reference became
   causal: per-pitch wavetables, filter updates on an absolute 64-sample grid, event-driven mono voices, and
   shared hash randomness (`mcpsynth/rand.py`) for note_random and random LFOs.
3. **Effects (done):** EQ, distortion, chorus, delay (host-tempo sync), reverb; golden test per effect plus a
   full chain. The reference's distortion oversampling became causal (shared Kaiser-windowed sinc, 32 samples of
   latency, dry path delayed to match); delay and predelay lengths round to the nearest sample.
4. **Polish (done):** free-running synced LFOs lock to the host's song position while it plays;
   presets switch with a 10 ms fade of the old sound instead of a hard cut, then keys still held replay on the new
   preset (hold a chord and click through presets; a note played during the fade switches at once); CPU: free LFOs computed once per 64 samples for all voices, envelopes advance by one multiply per sample
   instead of an exp(), oscillator frequency cached while pitch holds still (about 1.6x faster on typical
   patches: 0.3% of a core per voice). Windows/macOS builds: GitHub Actions builds and tests all three platforms (macOS as a universal arm64/x86_64
   bundle, unsigned) and publishes releases on `v*` tags.
5. **Macros (done):** up to 4 knobs per preset (`macros`: name + start value), wired through the mod matrix as
   sources `macro1`..`macro4`, plus effect targets `fxN.mix/drive/feedback/decay` (macro sources only). Host
   parameters Macro 1-4, smoothed over 20 ms; the UI shows the preset's names and sets the knobs when a preset is
   clicked. Effects now run per 64-sample chunk inside the voice loop so knob changes reach them.
6. **Performance controls (done):** pitch bend (`voice.bend_range`, smoothed 5 ms), mod wheel and aftertouch as
   sources `mod_wheel` / `aftertouch` (channel or latest poly pressure), sustain pedal (CC64), all-notes-off
   (CC120/123). Routes can take a `via` source (amount x source x via). Offline renders take fixed `controllers`.
   `render` / `render_batch` run a knob check (each macro, and routed wheel/aftertouch, at 0 and 1, rendered with
   the Rust engine) and flag ends that clip, go silent, jump in loudness or turn harsh.
7. **Oscillator interactions (done):** FM feedback (carrier self-modulation, averaged over two samples), cross FM
   (`fm_from`), ring mod (`ring_with`), hard sync (`sync_to`) from an earlier oscillator, which can be silent
   (`audible: false`). Sync restarts with a 2-sample polyBLEP (the synced oscillator is one sample late) and lands
   1/harmonics of a cycle in, past the ripple of the table's own jump at phase 0: about 10 dB less aliasing than
   naive restarts. New targets `oscN.feedback/fm/ring`. Oscillators without interactions keep the old inner loop.
8. **Sound-design depth (done):** envelope delay/hold/attack curve/looping and envelope-time, LFO-rate,
   unison-detune and drive targets with semitone quantize; ladder (ZDF, self-oscillating), comb and formant filters,
   audio-rate filter FM, parallel filter routing with a blend; phaser, flanger, compressor/limiter and stereo
   widener with knob targets; chord memory and a tempo-synced arpeggiator (the plugin splits its buffers at arp
   steps, so arp notes land on the same samples as in the reference; the sustain pedal holds the arp's keys, a
   preset switch restarts the run on the new preset). The agent's renders use the Rust engine when its build is
   fresh.
9. **Microtuning (done):** `tuning` per patch (EDO or Scala-style steps in cents or ratios, root key and frequency)
   maps keys to fractional pitches in both engines (golden-tested); the plugin also applies the host's per-note
   tuning (nih-plug `PolyTuning`: CLAP / VST3 note expressions) on top.
10. **Robustness (done):** golden tests also run at 44.1 and 96 kHz (every case, reference rendered at that rate);
    the plugin reports its latency to the host (32 samples per distortion effect, from the oversampling filter) and
    updates it when a preset with a different count loads.
11. **Community library (done):** presets shared through the repo MomoPewpew/McpSynth-presets (CC0, PRs; CI
    validates and renders them and rebuilds `index.json`). MCP tools `search_community` and `share_preset` (fork +
    pull request via `gh`, only at the user's request); the plugin's Community tab (next to the test bin; opt-in network) searches the
    index, auditions a preset on click and saves it to the library.
12. **LFOs on effect parameters (done):** free-running LFOs (and macros) move every effect parameter target; LFO
    moves update the effects on an absolute 64-sample grid in both engines (the Python effects take stepped
    parameter arrays), so they golden-test like everything else.
13. **Physical modeling (done, first round):** oscillator type `physical`. A digital-waveguide string (allpass
    fractional delay + a one-pole loss filter solved per note, so the fundamental rings exactly `decay_s`,
    brightness sets the 4th harmonic's ring at every pitch, pitch within 0.1 cent) and modal resonator banks
    (marimba, vibraphone, bar, bell, glass, membrane, plate), excited by pluck, strike or noise bow (hash noise, so
    both engines match). Coefficients follow modulation on a 16-sample voice grid; per-voice delay lines are
    preallocated (no allocation on the audio thread). Tuned by ear against seven reference instruments.
    Then a built-in body resonator (`body` guitar | violin | cello | zither | box, `body_size`, `body_mix`): a
    fixed parallel bank of resonant bandpasses per voice, replacing the parallel-filter trick on guitar and koto.
    Then a friction bow (exciter `friction`): the string split at the bow, stick-slip by a friction curve, rosin
    jitter from hash noise. It is sensitive enough that f32 patch values (0.6 → 0.6000000238) changed its
    waveform, so the Rust patch format and string delay lines are f64 now, like Python; and the physical-model
    choices are strict enums, so a value from a newer version can't silently play as a pluck.
    Then blown tubes (model `tube`): reed (clarinet: a closed bore and reed valve, plus a faint square term for
    its warm 2nd harmonic), jet (flute: a jet delay through a cubic), lips (brass: a ~2.6-period open bore whose
    modes the lip resonator locks onto, radiated through a bell highpass). Breath is hash noise, lowpassed. Each
    exciter's pull on the pitch is measured and cancelled, so every note stays within ~10 cents at any setting.
    Then stiff strings (`stiffness`): four allpass stages in the loop, solved per note (bisection at a reference
    partial, cached on a 1/16-semitone grid so vibrato stays cheap) to follow f_n = n f0 sqrt(1 + B n^2), with B
    shaped like a piano's; a `soundboard` body; and `oscN.hardness` as a target (velocity → hammer, wheel → breath
    or bow pressure). A piano built from these still sounded plucked: it needs a physical hammer (below).
14. **Granular (done):** oscillator type `granular`, grains from the built-in wavetables (presets stay JSON).
    Grains start at the first held sample at or after their scheduled time; their parameters come from
    hash_uniform(seed, 32 + osc, note, 8 x grain + j), so both engines draw the same cloud. Each grain reads the
    band-limited table for its own pitch. At most 32 grains per voice and oscillator (preallocated; a 33rd is
    skipped in both engines), level normalized by the overlap that can sound. Rust runs the window by a rotating
    phasor and the phase by addition (Python evaluates both directly; same to ~1e-12).
15. **Shimmer reverb (done):** reverb `shimmer` / `shimmer_semitones` and target `fxN.shimmer`. The wet output,
    lowpassed at 5 kHz, is read back by two read heads crossfading over 80 ms (a delay-line pitch shifter) and
    injected into the FDN. The heads read at least the shortest line ago, so the Python reference (block-wise
    FDN) and Rust (per sample) compute the same loop. Feedback = 7 x shimmer x mean line length / decay: the
    measured runaway point is ~9x at every decay, size and interval.
16. **Compressor sidechain (done):** compressor `sidechain: true` keys the gain computer from a stereo aux input
    ("Sidechain"; a second layout without it for hosts that refuse aux ports), its peak taken per sample in the
    plugin and passed down with the buffer (no allocation: sized at initialize). Offline renders take
    `controllers.sidechain_kick` (a sync length): both engines synthesize the same ghost kick into the key, and
    mix it in at -6 dB unless `kick_audible` is false, so pumping golden-tests and can be auditioned.
17. **Custom wavetables (done):** a patch's own `wavetables` (up to 4), each 1-16 frames of up to 256 complex
    harmonics: hand-written amplitudes (sine phase) or `data` (base64 int16 re/im, written by the MCP tool
    `import_wavetable` from single-cycle or multi-frame WAVs). Presets stay self-contained JSON. Both engines
    build each note's frames from the harmonics below Nyquist, exactly like the built-ins; a single frame is
    doubled so every table morphs between at least two frames. Rust decodes base64 itself (no new dependency).
18. **Physical hammer (done, first round):** exciter `hammer`: one felt hammer (mass, force = K x
    compression^2.5) collides with up to 3 detuned strings per key (`strings`, `string_detune_cents`), each split at
    the hammer like the friction bow, with the stiffness allpasses on the bridge side. The strings' in-phase
    motion loses a little more per pass at the bridge (coupling) and they reach it unevenly, so the decay comes
    in two stages instead of beating to silence. Hardness = hammer speed (0.25-2, felt nonlinearity = brighter);
    level normalized by speed. Buffers: three PHYS_BUF lines per voice and oscillator (~25 MB per instance).
19. **Piano fitting (done, first round):** `tools/fit`: a fingerprint of a struck-string note (partial
    frequencies → inharmonicity, partial levels in the first 100 ms, per-partial decay rates, the decay curve, the
    attack's and the body's third-octave spectra) and a Powell search over Rust renders of C2/C4/C6 soft and loud
    (15-20 parameters: a preset's settings, key/velocity tracking, and the hammer's constants through the
    renderer's `tune` hook, which the Python schema rejects so presets can't carry it). 800 renders in 3.5 min
    took the distance from 17.3 to 5.4; that fit became the hammer's constants. It also showed the string's loss
    filter was far too dull in the treble (brightness range raised to 98%). Later rounds added a hammer knock and
    soundboard modes (`knock`, `board` via `tune`, off by default): they scored better and sounded worse.

20. **MPE and per-note expression (done):** channel 1 (0 internally) speaks for the whole keyboard, channels 2-16
    for the notes on them, so ordinary keyboards and MPE controllers both work with no mode switch. Per note:
    pressure (`aftertouch`, max of the note's and the keyboard's), slide (new source `slide`: CC74, the host's
    brightness expression) and pitch bend (`voice.mpe_bend_range`, default 48); poly aftertouch and the host's
    pressure / brightness / volume / pan expressions go to single keys. New values move along 5 ms straight lines.
    Offline, notes carry curves (`pressure`, `slide`, `bend`: [[s, value], ...]); the renderer hands each such note
    its own channel (1-15 in turn) and replays the curves as exact ramps, so the Python reference matches the
    plugin (3 golden cases, -113 dB). Per-note bend gets no extra band-limiting headroom (large upward bends on
    bright oscillators can alias a little). Raw MIDI 2.0 (UMP, profiles, property exchange) isn't exposed by nih-plug.

21. **Release velocity and polyphonic modulation (done):** source `release_velocity` = (key-up velocity - 0.5) x 2,
    0 while held (note-offs with velocity 0 count as 0.5: most keyboards send 0 or 64). Routes to an envelope's
    release are added at key-up (on top of the key-down value; envelopes recompute their release step then);
    other targets see it after key-up. Notes carry `release_vel` offline (2 golden cases). The four macro
    parameters carry CLAP poly modulation ids 0-3: per-voice offsets (5 ms ramps) on top of the shared knob, for
    every route of that macro except effects. Voices remember the host's voice id; stolen, finished, cut and
    mono-switched voices are reported back (VoiceTerminated) once per id, when no voice with that id sounds.

22. **Sampler (done):** oscillator `sampler`: zones (key / velocity ranges, root, tune, gain, pan, keytrack,
    offset, loop none / forward / sustain, random variations, round robin; up to 4 layers per note), either inline
    or as an imported instrument's zone map. Samples and zone maps live in `~/.mcpsynth/samples` named by sha256
    (first 32 hex digits), so presets stay small; the user chose this over embedding or original paths. WAV only
    in the store (PCM 8-32 / float, header rate respected: some packs retune by rate); FLAC etc. convert on import
    through the optional soundfile package. Playback: 4-point Catmull-Rom, unwrapped positions with loops wrapped
    by fmod, identical arithmetic in both engines (3 golden cases, ~-110 dB). The worker loads samples at compile
    time (shared between patches and instances by a weak cache); a missing sample drops its zones with a notice.
    `import_sfz` reads control/global/master/group/region with #define/#include, maps the common opcodes, keeps
    `max_layers` velocity layers (widened), evaluates locc/hicc at default controller values, and skips release
    triggers. serde_json now parses floats exactly (float_roundtrip), so note times agree to the sample.
    Not yet: release-triggered samples, disk streaming (a full 16-layer grand needs GBs of RAM), sample sharing.

23. **Granular from samples (done):** granular `sample` (store id) + `sample_root`; position = where in the
    sample, each grain reads from position x (frames - 1) at 2^((note - root) / 12) x (sample rate / output rate)
    frames per sample with the sampler's Catmull-Rom read (no masking: taps outside are zero), stereo kept. Rust
    computes the read position as start + inc x k like Python (2 golden cases). A missing sample falls back to the
    table in the plugin (with a notice) and is an error in Python.

24. **Granular from live input (done):** granular `live_input` reads the Sidechain port (shared with compressor
    keying) into a per-oscillator ring of input_seconds + 1 s + LIVE_GUARD frames (+ a chunk of room); position =
    how far back from the newest frame, each grain reading forward at 2^((note - sample_root) / 12) and kept
    clear of the write head. `freeze` (+ macro / mod wheel routes, evaluated per 64-sample chunk) stops recording.
    Offline, `input_preview` (a store sample) plays from the first note as the input, f32 like the plugin's
    (2 golden cases); a Rust test drives freeze through process_io.

25. **Sampler follow-ups (done):**
    - Release zones (`trigger: release`, `rt_decay`): at key-up, matched by key and note-on velocity, at a fixed
      speed from the key-up, past the voice's filters and envelopes (osc level, pan, velocity gain, rt_decay x hold
      time); each key-up replaces the voice's earlier release plays; the voice tail covers the longest one at its
      own speed (2 golden cases, poly and mono). SFZ trigger=release / release_key import as these; import_sfz
      `cc` overrides set_ccN (Salamander's Sampled Release / Hammer Noise).
    - Disk streaming (Rust): non-looping sampler zones load a 0.25 s head (samples::load_stream); a slot of 8 x 4096
      frame pages per playing zone, filled by one disk thread most-urgent-first, published with Release/Acquire
      and a claim generation; stale slots freed after 5 s. Offline renders wait for pages (1 golden case streams);
      a Rust test plays at host pace and matches the offline render with no late pages.
    - Rebuild recipes: sampler `source` {url, sfz, import settings, pack, license}; fetch_samples downloads (zip,
      tar, 7z via 7-Zip), imports and checks the id; share_preset refuses samples that wouldn't travel. Verified on
      the real Marble Machine (zip) and Glasses of Water (7z) packs: same ids as the local imports.

26. **Audio to patch (done):** `match_audio` (mcpsynth/audiomatch.py).
    - **Slicing:** onsets come from spectral flux, and each note runs to the next onset or -50 dB. The pick is the
      clearest note (periodicity x length x level) or the one at `at_s`, at most 4 s long.
    - **Analysis:** pitch by HPS, falling back to the lowest strong peak for struck glass and bars. Also read:
      harmonic frames over time (these become the wavetable), inharmonicity by energy and by count with a stiffness
      allowance, noise share, envelope (two-stage decays included), vibrato and width. A steady level pulse
      (1.5-12 Hz, sine-like) with symmetric sidebands is tremolo (an amp.level LFO in every layout, not searched);
      one side component is a detuned beat (the starting unison detune).
    - **Distance:** onset-aligned, RMS-normalised log-mel at 2048/512 and 512/128, plus the 10 ms loudness curve
      and the long-term mel spectrum.
    - **Search:** a coarse 5x5 grid over each variant's two main tone parameters, then numpy CMA-ES per variant.
      Successive halving runs at 25/50/75% of `time_s` (at least 10 generations first), and survivors get larger
      populations. Forked workers run with one BLAS thread each.
    - **Output:** the best per layout, with Brightness and Length macros centred on the fit, leveled to -16 LUFS,
      plus WAVs.
    - **Tests:** a subtractive patch's own render is matched back (distance < 0.6 in 2500 renders), along with slicing,
      analysis and the distance.

27. **Granular from another patch (done):** granular `source` = {patch, note, vel, hold_s, seconds}: the patch
    written out in full, played once (note held hold_s, recorded for seconds, scaled to peak 1) inside compile(),
    off the audio thread, at the host rate; grains read it like a sample, root = note. One level (a source's own
    granular can't have a source). Python engine.source_recording / Rust engine.rs source_recording; golden cases
    granular_source_pluck and granular_source_fx. Share checks look inside the source.

28. **Synthesis round robins (done, experimental):** sources `note_random2`, `note_random3` (independent draws,
    hash index 1 and 2 of TAG_NOTE_RANDOM), and MCP tool `match_round_robins` (mcpsynth/roundrobin.py): per-hit
    level, pitch, brightness (centroid, 0.2 s) and decay (energy centre in time over 1.5 s: a fitted decay time
    jumps between layers); principal directions in just-noticeable units, minus the patch's own spread; a
    Jacobian of candidate targets from nudged renders (bounded ranges, each target in the role it moves most);
    bounded least squares per direction; two corrections from a 24-note check. Since v0.23.0: attack (log2
    10-90% rise) and timbre (16 log bands re the strongest, floored -60, projected on the recorded hits' first
    principal component) as measures; level as LUFS over 1.5 s; check hits 3 s apart (tails bled into the next
    hit and squeezed the quiet side, so the fit overshot on loud hits: user heard it). Glass: timbre still not
    reached (2 of 14 dB), the user found the attack and layer variation more realistic. Then: timbre floored
    at -40 dB (masked bands the patch lacked dominated it), a joint ridge-penalised solve over all candidates
    (one target per feature left timbre without any), loudest layer ±6 dB / quiet layers ±12, 40-note checks,
    demos from the median-spread seed of 16 (seed 0's draws ramped quiet to loud in every demo: the user heard
    it as "stacking"). Matched Glass reworked: layer 2 (2340 Hz) -12 dB, the 14 kHz ting replaced by a 4253 Hz
    partial; timbre reached 6.9 of 10.2 dB; user: closer in tone, "much better". Then the user heard it out of
    tune at a steady pitch: partials were 21/-12.5/20 cents off (retuned) and the sine partials faded 3-4x slower
    than the recorded ones (level and decay fitted per partial from 80 ms frames); a per-band range limit (middle
    80% of notes within the recorded hits' span + 2 dB) shrinks spectral ranges. Timbre 7.3 of 10.2; user: "the
    best so far". Pitch drops out rightly: the recording varies 0.35 cents.

29. **Key tracking from recordings (done):** target `oscN.stiffness` (physical strings, read at key-down; Rust
    O_STIFF), and MCP tool `match_key_tracking` (mcpsynth/keytrack.py): level, brightness, decay and log2 B per
    sampled key, Theil-Sen slopes of instrument minus patch, nudged-render Jacobian averaged over the keys,
    bounded least squares, existing key routes adjusted, one correction. _stretch now follows partials upward
    (reads B up to ~0.005). Not yet: curves (the piano's V-shaped stretch, wound bass), B above the top octaves.

33. **Partials in round robins; a slot for a missing partial (done):** match_round_robins measures each strong
    recorded partial's level per hit (up to 4 after the strongest, within 40 dB, 1.5 dB steps) instead of the band
    timbre when the recording has clear partials. Glass: 2339 Hz 6.8 vs 6.9 dB, 4252 Hz 7.2 vs 9.4; user preferred
    it to the saved version (saved). match_partials replaces a near-silent pitched layer when all slots are full.

32. **Harmonics from recordings (done):** MCP tool `match_harmonics` (mcpsynth/harmonics.py): harmonic
    tables (1-16, stretch-tolerant windows, 4 time windows re the strike's strongest), mean clipped |dB| over
    harmonics within 45 dB; candidates per layer type plus filter and amp envelope; random draws then
    Nelder-Mead from the best few; up to 3 candidates at least 0.3 apart in scaled settings, each with a WAV.
    Salamander: fit 3 (saved) the user's best piano tone; the score is flat across very different settings.
    Two-layer layouts (noise knock) were tried and dropped: the gap was the string's harmonics over time.

31. **Partials from recordings (done):** MCP tool `match_partials` (mcpsynth/partials.py): the recording's
    peaks (averaged 0.3 s spectrum, prominence 6 dB, within 45 dB, up to 8, parabola-refined) tracked at 8 frames
    (window long enough to split the closest pair, read up to halfway to the neighbours); the patch's peak within
    60 cents of each; owners by soloed renders; cents, level_db and decay (amp_env sustain 0 or physical decay_s,
    scaled by the fade ratio) over 4 passes; missing partials as sine layers in free slots. Reproduces the hand
    fit of Matched Glass from its pre-retune state.

30. **Route curves (done):** modulation `curve` [[x, y], ...] (2-8 points; np.interp's formula, flat beyond
    the ends) reshapes any voice route's source (Rust Route::shaped); golden cases curves_key_velocity_lfo and
    curves_key_stiffness. match_key_tracking shape "curve" (default): 6 knots over the sampled keys, least squares
    on hat functions with a second-difference penalty, flat beyond each measure's readable keys, 0 at C4, a
    per-knot correction. On the Salamander the "V" of the stretch is only A0; the curve wins by ear on the top
    octave (level, decay).

34. **Patch checks (done):** mcpsynth/checks.py, from the DAW test of 2026-12-08 (granular from samples and live
    input, Matched Glass, the piano, Piano Cloud all worked; the piano's Hammer knob did nothing because the
    harmonics fit had saturated hardness, and Matched Glass peaked at 4x full scale behind loudness-matched demos).
    macro_reach: each macro at 0 vs 1 on a C4 at velocity 0.7 (strike, body, tail windows x 12 bands) must move
    some band 1.5 dB; velocity 0.3 is tried to tell a saturated target. levels: peak of a full-velocity chord and
    16 repeated hits (random ranges reach their extremes) under 0.98 with the macros as saved, all at 0 and all at
    1 (caught Piano Cloud at Drift 0, Marble Machine even as saved), and a C4 at 0.8 above -32 LUFS when there's
    3 dB of headroom. Warnings in send_to_instance, save_preset and the four match_* tools.

35. **Shaped layers in match_partials (done):** a layer owning 2+ recorded partials gets its own settings searched
    after the passes (harmonics.candidates without filters/amp envelope, plus a string's stiffness): 40 random
    draws then Nelder-Mead (300 renders per start; ~55 s on the piano), scored on its partials' levels over time re its strongest (clipped 30 dB)
    plus cents/10, plus the energy above the highest tracked partial (counted as 3 partials), then 2 more passes.
    The local search runs from the layer's own settings and, if a draw beat them, from the best draw; the better
    end wins (from a draw alone, a known string ended in another minimum; from its own settings it comes back
    exactly). Salamander C4 by ear: the shape got closer but buzzed (brightness pushed to 1.0; the score didn't
    see partials 9+); with the energy-above term brightness stayed ~0.4, and the final fit (hammer position 0.19,
    more body) was judged the best of recording-matched versions, over the current Matched Salamander Piano.

36. **Reverb from recordings (done):** mcpsynth/reverbmatch.py, tool match_reverb. Octave bands 125 Hz-8 kHz read
    at 13 times to 3.4 s (80 ms cells): level re the loudest cell and the channels' coherence; cells under -50 dB
    left out (floor, fades). Distance: |dB| clipped 20 plus 12 dB per unit of coherence. The patch's first reverb
    (or one added) searched over decay_s, mix, damping_hz, predelay_ms, size: 40 draws, Nelder-Mead from the best
    two (~30 s). A known reverb comes back in decay, mix and size (predelay under the cell length and damping
    above a lowpassed source can't be told). The sampled recordings (glass, marble: mono and cut to silence; Salamander:
    close-miked) are dry; a door slam in a stairwell (stereo, ~2.8 s) fitted to 2.85 s, mix 0.73, and the user
    judged it the same space. Rooms keep their lows correlated; this reverb doesn't (0.4 vs 0.9 at 125 Hz).

37. **Piano fullness (done, v0.25.0):** by ear against the Salamander grand, 2026-12-09/10. Measured at C4 (velocity
    0.6): the patch was mono (coherence ~1.0 vs 0.1-0.45 above 1 kHz), its tail fell 12-17 dB/s vs 6-9, and its
    strike had 5-10 dB less noise between the partials under 1.5 kHz. What fixed each, in order:
    - Decay: string decay_s 8.5 -> 18 matched the mids' fall (preferred). Uncapped match_reverb had covered the
      short decay with a 10.7 s hall ("2 in a big hall").
    - A short stereo space: match_reverb capped at decay 0.8 s, mix 0.4, predelay 20 ms (0.43 s, damped at 1.4
      kHz, mix 0.49): "the first time the fullness is returning". The caps became match_reverb's max_* options.
    - Width: a twin string (osc2 = osc1 with its routes, hammer at 0.12, the two panned hard L/R, -3 dB each):
      coherence above 1 kHz 0.45/0.51/0.43 vs 0.38/0.44/0.41, lows still shared; preferred over pan 0.8 and
      across C2-C6 (twice the CPU).
    - The strike: `thump` on hammered strings (the dormant soundboard modes at thump x 0.002, ring x 0.5): 0.5
      brought the floor to -26/-45 dB vs -27/-42 and sounded better; a direct knock (HAMMER_KNOCK) on top was
      masked by the attack.
    - C2's "very slow flanger": the 3 strings' detune beating (every partial beats in proportion: a comb sweep).
      `oscN.detune` on hammered strings (read at key-down) with a key curve, 0.8 cents at C2 and 2.35 from C4:
      gone, C3 "identical". Dropped by ear: reactive bridge coupling (steadied the measured wobble, the flanger
      stayed, C2's fundamental 37-50 cents sharp) and per-string stiffness spread (broke the sweep up, "doesn't
      sound like a piano anymore"); a global detune of 0.8 dulled C4.
    - Left alone: C2's fundamental is 31 dB too strong vs its 2nd partial on paper (a key-tracked highpass fixed
      the numbers, the ear didn't mind); its 8th partial (C5) rings audibly in the recording too.

38. **By-ear A/B rounds (done):** tools ab_test / ab_results (mcpsynth/abtest.py, abtest_page.html). ab_test copies
    2-40 WAVs (and reference recordings) into renders/ab/<round>/ at -23 LUFS with one shared peak gain, writes a
    tier-list page and serves it from a ThreadingHTTPServer on 127.0.0.1 inside the MCP process; the browser opens
    it. Cards are shuffled letters (blind by default); click plays, drag or keys 1-9 place, R plays the original.
    The page POSTs tiers, play counts and a comment to result.json (resend allowed, latest counts); ab_results maps
    the letters back to labels and paths, waiting up to wait_s. First round (8 piano C4s vs the Salamander): only
    the Hammer knob separated (0.75 saved > 1 > 0.4); thump 0-1 and the twin in mono all tied on a single note.

39. **Audio matching that agrees with the ear on pianos (done):** two terms in audiomatch.distance, both from
    ear-ranked sets the old distance got wrong. Stretch (pitched notes): the 12th partial's stretch in cents vs the
    target's, 5 c deadband, 20 c per unit; the mel bands are too wide up top to see a piano's stretched partials
    (~40 c at the 12th), which the ear hears missing as buzzy (the Grand matched the stretch; wavetable/FM/
    subtractive have none; the search's own string a quarter of it). Decay (decaying notes only: a held note's fit
    reads its release): each of 12 partials' dB/s over 0.1-2.5 s, mean |diff| clipped 30, 10 dB/s per unit, x0.5
    (Hammer 0.4's upper partials died 2x too fast: ranked last by ear, best by the old distance). Both sets now
    rank as the ear did; a distance costs ~30 ms vs 16 (the partial tracking vectorised). The hammered-string
    layout gets the piano's structure (3 strings, soundboard, early level drop; body_mix, detune, drop searched)
    and starts from the hand-fitted Grand (PIANO_START). Blind rounds on the D#4 Salamander note: the old and new
    distance from generic starts both reached only B tier; the seeded search (1.29) tied the Grand (1.46) in S.

40. **Stiff strings in tune up top (done):** a blind round (2026-12-10) put the recorded Salamander above the synth
    every time; the user heard fuzz on held notes, too little brightness, a floppy bass. Every way of brightening
    (brightness, high shelf, harder hammer) added "an irritating high pitch noise". Cause: the stretch came from 4
    first-order allpasses solved at ~1.5 kHz, and above that the partials fell flat (C4: the 20th -59 cents, the
    30th -167, the 40th -310), an out-of-tune cluster at 5-10 kHz. Now up to 32 stages (STIFF_M), solved at the
    partial nearest 3 kHz (at most the 20th: the bass's low partials stay within ~2 cents), halved until they take
    at most half the loop (high notes). C4 stays within 2 cents to 5 kHz, C5 to 10 kHz; the bass is still flat up
    top (first-order stages can't follow it; a high-order design, Abel/Valimaki/Smith 2010, would). By ear: the 32-stage
    piano preferred, "a tiny bit of brightness back, the high pitched sound barely audible". CPU: 16 sustained
    notes of the twin-string piano render 3.8x realtime on one core (6.8x with 4 stages). Not fixed by it: brightness
    +0.4 still noisy, and the real piano's "bell-like fullness". Ruled out by ear on held notes: the twin, the short
    room, detune, thump (all tied).
41. **The strike position counts the stiffness (done):** the hammer split only the delay line, while the stiffness
    stages (27-41% of the loop since milestone 40) all sat on the bridge side, so `position` 1/8 struck at 1/11 on
    C2 and 1/13.5 on C4 (the notch at the 11th partial). Now the stages are spread along the string: the
    hammer-to-bridge part holds round(position x stages) of them and the nut side the rest, its delay line shortened
    to match (C2 at 1/8: the notch back at the 8th, in tune). Golden case `phys_hammer_position_split`. By ear
    (blind, G1-C3 vs the Salamander) it tied the old engine on the matched piano; found while chasing the bass's
    "boom" (see 43).
42. **Commuted excitation (done):** blind transplants on the Salamander's bass traced the synth's "boom" to its
    partial-level pattern (43). Hammer oscillators take an `excitation` table (per listed key, [ratio,
    dB] points; keys between blend, beyond take the nearest): a minimum-phase filter per key (EXC_TAPS 1024 at 48
    kHz, real-cepstrum design, both engines; Rust designs all 128 keys at patch load) shapes the blow on its way
    into the strings, for EXC_TAPS samples after each contact. The hammer's contact feels its own unfiltered blow
    (fed back filtered, a boosted blow ran away within a millisecond). `match_excitation` measures the table from a
    sampled instrument (each key's curve keeps the note's energy: a median-normalised one boosted the treble's few
    partials by up to 30 dB and the hammer ran away on short strings; keys with under 6 partials stay flat).
    Golden case `phys_hammer_excitation`. On the Matched Salamander Piano the partial pattern's match went from
    0.49-0.97 to 0.95-1.0 on C2-C6 (C1 0.35 -> 0.44); by ear (blind) the bass lost its boom, "fuller"; a melody
    tied ("a better sound shape", the old one fuller in the upper partials). Then the top end: the table held its last level
    up to Nyquist, and F#5-C6's last partials sat at -24 dB, so the melody's 6-8 kHz fell 13 dB under the patch's
    own. Now past the last partial the curve returns to 0 dB (by 1.25x), and partials above 4 kHz more than 45 dB
    under the strongest are left out: blind, the melody beat v0.27's table (A vs B; no excitation C), though by the
    numbers v0.27 matched the recording at 6-8 kHz. The 45 dB floor at all frequencies dropped the bass's real
    notches and lost to v0.27 in the bass (C1-C3); above 4 kHz only, the bass is unchanged below 4 kHz.

43. **The piano's synthetic edge, diagnosed (done, v0.27.0-v0.28.0, 2026-12-10):** what separated the Matched
    Salamander Piano from the recording, found by ear. Every result below is a blind ab_test round against the
    Salamander (tiers S-D, the real piano as reference), G1-C3 unless noted. The scripts are in tools/diagnose
    (README there); they write to renders/diagnose.
    - **The method (rebuild and transplant):** split a note into its spectral peaks (each peak heterodyned to 0 Hz
      and lowpassed at 6 Hz: a slow complex envelope per peak, per channel), group the peaks into partials by a
      harmonic walk, and sum them back. The rebuild of the real piano from all its peaks, no residual, sounded
      like the real one ("like you're pulling my leg"). Then make hybrids: one ingredient of the real note on the
      synth, or the reverse, or one ingredient smoothed away. An ingredient that moves the rank when swapped is
      the cause. Things that sound plausible but move nothing are ruled out cheaply this way.
    - **What a real piano needs, and what it doesn't:**
      - Partial levels carry the "boom". The synth's partials with the real levels (0.05-0.3 s): A, the boom gone.
        The real partials with the synth's levels: C. Only the levels' smooth trend over k: B, tied the synth.
        The real neighbour note's pattern: A. A random pattern of the same spread (5-7 dB): D. So the pattern
        is structured and shared by neighbouring notes. It isn't a fixed EQ: frequency explains 25% of it across
        C1-C4, harmonic number 24%. Fixed by commuted excitation (42).
      - The envelope shapes need swings, but any piano-like ones do. Smoothing the real envelopes (one or two
        exponentials per partial) turned the real bass into the boom: D. Swapped either way they moved nothing:
        the real shapes on the synth B, the synth's on the real A. The real swings are 2-5 dB and irregular
        across partials; the synth's are 5-7 dB, its beat rate rising in step with k. Later, with the
        excitation, the real shapes on the synth were C (fast beating in the tail).
      - The peaks between the partials (about 2/3 of the peaks, -17 to -20 dB) matter a little: dropping them
        from the real piano cost one tier (B). With the excitation, swapping them either way tied (A).
      - "Depth" is the stereo image: each microphone hears its own partial pattern. The real partials in mono:
        S -> C. The synth's with the real per-partial left/right level and phase: B -> A. The real frequencies
        (tuning, stretch): tied (B). Fixed by fitting each panned hammer to its own channel (match_excitation):
        over one shared table, the bass A vs B and a melody S vs B; in Ardour "the depth is there".
    - **Ruled out by ear (tied or lost; don't retry without a new reason):**
      - The hammer: thump 0, amp attack 15 ms, or both. The real notes build up over 20-55 ms and the synth's
        peak within 2 ms, and its strike is ~10 dB brighter above 1 kHz, yet these "all the same".
      - The body: the real notes minus their partials (knock, board, body; -20 dB, front-loaded) mixed under the
        synth at 0.5x and 1x tied ("still artificial booms"). The strings driving the board modes ("hollow, like
        50% plastic tube"); body_mix 0.4 or 0 (a little better, same hollowness).
      - The strings: detune 1.0 (C); per-string stiffness spread 3% / 8% (D); a real grand's string counts (1 to
        C#1, 2 to F#2, then 3) or 1 string to F#2 (C vs 3 everywhere B; the preset was fitted with 3, a refit
        might differ); strike positions 1/8 and 1/9 (1/8 on both strings: C, after 41's fix); accurate bass
        dispersion (high-order allpass cascades, tools/diagnose/abel.py: 15 biquads at C2, 7 at G2, in tune
        within 9 cents to 5 kHz, tied the 32 stages: "more like a boom than a hammer hitting a string").
      - The loop: the stages' loop share 0.5 -> 0.85 ("tone not as good"); a 4th-order loop lowpass at 6-12 kHz
        with brightness +0.3-0.5 (8 kHz tied once then lost, 6 kHz worse).
      - The level: a low cut at 70/100/130 Hz ("plasticky boom"; the real bass's fundamental is 19-36 dB under
        its 2nd partial at G1-C2, the synth's the loudest, but the excitation now handles that); the amp
        envelope without its early drop, or a slow one ("like a very large drum").
      - The excitation filter at 4096 taps instead of 1024 (C1 unchanged).
    - **Fixed on the way:** the strike position (41); the excitation's top end (42); match_excitation's
      partial walk on C1 (its stretch fit ran away on weak peaks, B 0.08, partials 2-5 read at 2.24, 5.05, 7.07
      and 9.7 x f0; now fitted from partials within 30 dB of the strongest, B at most 0.002, a fit off the key's
      pitch by 3% ignored, the search +-0.2 f0: C1's match 0.24-0.53 -> 0.70, by ear a tie).
    - **Lessons for the next instrument:** the numbers and the ear disagree often. v0.27's table matched the
      recording better at 6-8 kHz and lost; a 45 dB floor everywhere tidied the bass's numbers and lost. A piano's
      flaws come from its pattern (levels per partial, per key, per channel), not from a broadband EQ or envelope.
      When a sound "isn't right" and the knobs tie, rebuild the reference and transplant before adding features.

44. **A matched arco violin (done, v0.29.0, 2026-12-13):** the friction bow fitted to a recorded solo violin
    (VSCO-2-CE, Arco Vib, CC0: 15 keys G3-C7, two dynamics). Eleven blind rounds; on a melody the Matched Violin
    ranked A, the library Violin B (nothing reached S). The method of 43; scripts tools/diagnose/violin*.py.
    - **Causes:**
      - The harmonics' levels per key: the real notes with the synth's levels sank to the synth's rank. Only each
        key's smooth trend helps (a quadratic in log2 harmonic number, per channel). The exact pattern held still
        was worse than none. Without the curves, the notes' balance alone ranked C.
      - The loudness balance between notes, on separate notes: the bow model plays G3 ~5 dB too quiet and A4 ~5 dB
        too loud; versions with that balance dropped a tier or two. On a melody it tied.
      - The rosin noise: at 0.4 it now and then knocked a note into another way of vibrating and let the twin
        strings drift apart (L/R correlation 0.01-0.88, against 0.75-1.0 without). Without it: B to A.
    - **Built:** `excitation` on friction bows (the string's sound through its key's 256-tap filter, switched at
      each key-down); match_excitation fits bows; `bow_noise` (default 0; was a fixed 0.4).
    - **Ruled out by ear:** the attack, the pitch vibrato, the noise between partials, fast level and phase wobble
      of the harmonics, one shared EQ curve, a plain tilt, the recording's off-centre image (tied with centred).
      match_harmonics on a held bow (it expects a decaying note: worse than the start). One fixed body curve does
      not predict the levels (10.6 dB error on a left-out note, a plain slope 13.2).
    - **Mistakes to not repeat:** the trend's fit weights (amplitude instead of its square root: lost to no table);
      round 6 changed the curve and the notes' balance together, and only the curve got the credit until round 10;
      filtering a note from its first sample without padding made an onset glitch that cost a tier.
    - **Open:** what separates A from S. Not tried: the recorded soft layer (only f is fitted; velocity changes
      loudness alone), the vibrato's growing depth (10 to 19 cents SD from E4 to C6, the preset a fixed 10).

45. **Does the match score agree with the ear? (done, unreleased, 2026-12-13):** `tools/eartest.py` replays the saved
    blind rounds against `audiomatch.distance` and counts the pairs of synth versions put in the user's order. At
    first: piano 74%, violin 47% (a coin flip). Two misreadings were behind it, both checked since against the sample
    store's known keys (`tools/pitchbench.py`):
    - **Pitch:** `_f0` (a harmonic product spectrum) took the hammer's knock or an octave for the note in 47 of 90
      Salamander samples, and a violin's G3 for G4. `samples.pitch_hz` (the fundamental whose harmonics explain the
      most peaks with the fewest gaps): 1 of 90 and 0 of 30 wrong.
    - **Stretch:** following the peaks one by one read 200-600 cents into vibrato notes, and drowned the other terms.
      `_stretch` now fits the whole series at once: held notes read 0 (1 of 108 didn't), the grand's curve stays.
      `follow_stretch` (the old one) stays for `match_key_tracking`: it reads lighter stiffness in dull strings. The
      term also grows as a logarithm past 1.
    - **Now:** piano 76%, violin 65%; with 0.1 per dB of note balance 78% and 70% (replay only: `match_audio` hears
      one note). The 90% ranges are still ~20 points wide. Skipping the stretch on held notes didn't help.
    - **Predictions are weaker than the replay looks:** with only the pitch fixed, the score predicted a fresh round
      17 of 17 and the next one 0 of 9. With both fixes those two read 14 of 17 and 5 of 9, but the second fix was made
      knowing them. Use the score to pick candidates, never instead of a blind round.
    - **The violin:** in two blind rounds on new tunes every version with some bow_noise (0.15-0.3) ranked A and the
      Matched Violin as released B; 0.15 with a -4 dB high shelf and -3 dB per octave up the keyboard became the
      preset. The shelf and key route alone ranked B. 0.4 had been heard as hiss (44).

46. **Matching held notes (done, unreleased, 2026-12-13):** `match_audio` had no bow, and it misheard held notes
    before any layout was tried. Checked on the stored violin (15 keys) and grand (30):
    - **Notes cut up:** a vibrato's swells read as new onsets: 3-15 "notes" per held violin note, now 1 (13 of 15
      keys). `note_starts` keeps an onset only when the pitch changes, the level passes the loudest of the 0.25 s
      before by 3 dB, or there was a 12 dB gap.
    - **Analysis:** the note was measured from its loudest moment (up to 3 s in), so vibrato was missed and 5 keys
      read as decaying; it now starts at the plateau. Held or struck: 14 of 15 violin notes held, 30 of 30 piano
      notes decaying. Noise share 0.9-1.0 -> ~0 (the floor window was narrower than a vibrato-smeared partial).
      `pitch_hz` reads the middle of the swing (it read an edge, 22 cents sharp).
    - **The bow:** `physical` races `string:friction:{violin,cello,none}` for held notes, its tone curve
      (`excitation.fit`) made before the search (fitted only afterwards it was never closer) and again at the end,
      a string per side in stereo. Blind (A4, G5, C6): A = the Violin - Vibrato
      preset and the wavetable, B = the bow, C = FM, D = the saw; nothing S. So from one note the wavetable is the
      closer copy; the bow is the one to build on with more notes (the preset is a bow with a curve per key).
    - **A dip:** that wavetable had "a weird dip in the attack, but very good tone": the search had followed the first
      vibrato dip with a 10 ms decay. A held note with a soft attack now decays over 0.4 s or more.
    - **Steady noise: the score is wrong.** It puts the wavetable with lasting noise at 1.3-1.8 and without at 2.2-3.0
      (G5, C6); blind, the same patch ranked B with the noise off and C with it (A: the Violin - Vibrato preset). So a
      held note's noise layer lasts only when the recording is audibly noisy (`NOISY`), else it stays under -30 dB at the attack. The dip's fix tied with
      the old wavetable (both B).
    - **`match_harmonics`:** held notes are compared over 0.15-1 s without a strike (a pad's filter at 1800 Hz comes
      back as 1799); a bow layer is refused with a pointer to `match_excitation`.

47. **A matched trumpet, and a diagnosis tool for held notes (done):** VSCO-2-CE trumpet, four blind rounds to an A
    (the violin took 13). Every round was predicted in advance, by the score and by hand.
    - **The tool:** `tools/diagnose/ingredients.py` takes any held-note recordings and a patch, and swaps one
      ingredient at a time.
    - **Round 1, the cause:** the recording with the synth's overtone levels: D, the bottom. With its pitch, noise,
      attack, steady loudness or in mono: S. The synth with the recorded levels alone: C, under the plain synth (B);
      with the recorded attack too: S. The preset's buzz left holes in the spectrum (the 7th harmonic on C4, the 9th on G4) that
      spike 17 dB at the onset; filling the hole raises the spike. Position 0 and hardness 0.3 have none.
    - **Round 2, the curve:** each harmonic's own level beat a smooth trend by a tier (a violin was the reverse:
      vibrato), the recorded onset added two.
    - **Round 3, the onset:** each harmonic's course read at six points in 0.6 s: S, as the full one. The loudness
      curve alone, one shared onset, five bands, or an exponential slide: no better than none. Another note's: worse.
    - **Built:** tubes take `excitation`, with `vel` (a curve per loudness, up to 4) and `onset` (5 rows); 1024 taps,
      two filters crossfaded while the note blooms, then one. ~0.1 s at patch load, ~1% of a core per voice.
      `match_excitation` fits it (`excitation.fit_blown`). Golden cases `phys_tube_excitation`, `_chord`.
    - **Round 4, the engine itself:** A (the recording S). Without onsets, with the loud curves only, or fitted to
      other keys and blended: B. The old preset: C.
    - **Missed by the rounds:** every note was trimmed to its onset, which hid that soft breath takes ~100 ms to
      speak. `tongue` (lips) starts the breath at pressure: within ~15 ms. Time a model from the key-down, too.
    - **Round 5, a melody** (loud, then soft; the reference is the recorded samples in a sampler): S = the matched
      trumpet, tied with the samples themselves; without onsets B; the old preset C; without `tongue` D ("no
      sustain, fully staccato": the late start ate the notes).
    - **Not tested:** fast passages, vibrato, mutes, reeds and flutes.

48. **The matcher learns from the trumpet; a clarinet in one round (done):** 58 blind rounds replayed against the
    score (`tools/eartest.py`) showed what to change.
    - **Blown candidates:** `match_audio` races lips, reed and jet on held notes (over ~1 s), each with its exact tone
      curve and onsets. From one note each, lips came first for the trumpet, the reed for a loud clarinet D4 (for a
      softer A#4, lips ahead of the reed).
    - **How the harmonics enter** (`bloom`) counts in the score: trumpet rounds 81% -> 87%, violin 61% -> 63%, piano 75% as
      before. Nearly all of the evidence is the trumpet's five rounds. Refitting all the terms' weights did worse on held-out rounds.
    - **Too close to call:** within 1.6x of the best score the closer sound was the user's better one only ~70% of the
      time, beyond it 97%. Such candidates are flagged, up to 5 returned, with a pointer to `ab_test`.
    - **Late starts cost** (`late`, `speaks_ms`); `match_excitation` names keys over 50 ms. `tongue` now works on
      reeds (45-135 ms without it) and flutes too.
    - **Fixed:** a fitted brightness near 0 rounded to -0.0001 and stopped the search.
    - **The clarinet** (VSCO-2-CE, 10 keys x 3 layers, `tools/diagnose/melody.py`): first round, on a melody: S, tied with
      the samples, for the fit with any of the attacks tried (20 ms, 150 ms, each note's own) and with more breath; without onsets A;
      made from one note B; the old preset C. The score ordered all 18 ranked pairs as the user did.
    - **Not tested:** a flute; the violin, where the score is still a weak guide (63%).

49. **Back to the violin: how a bowed note starts, and the room (done):** twelve blind melody rounds
    (`tools/diagnose/melody.py`; history in renders/diagnose/violin/predictions.md).
    - **Ruled out by ear:**
      - The noise: its colour, real or shaped, made no difference (`melody_swaps.py`).
      - Fitted starts: each harmonic's colour, the loudness course or both, at full or half strength, ranked a tier or
        two under the string's own start. Boosting the start sounded worse still.
      - Repeating the bow's jitter at every key-down so starts can be fitted: rumble under 2 kHz.
    - **`tongue` for bows** (both engines): at the key-down the string already has tongue x velocity of its steady
      sawtooth (a Helmholtz motion seeded into the delay lines). It sounded even and synthetic at every strength tried
      ("fast attack and release, homogenous tone"); the default 0 (the slow, uneven build-up) won every time.
    - **What that comment meant, measured:** the recording's held harmonics swing 6.0 dB, the best patch's 1.9, the tongue
      versions' 0.5. 250/400 ms after the bow leaves, the recording is at -29/-40 dB, the synth -41/-65. A short dense
      room (reverb size 0, decay 0.5 s, no predelay) gives both on paper: the vibrato sweeps harmonics over its narrow
      resonances. By ear it did not prove itself (below).
    - **How much room:** among heavy rooms (50-80 %) the most won and tied the recording. Beside lighter ones (0-65 % in
      ten steps, the recording hidden once) the order flipped: 0-22 % A, 29-36 % B, 43-50 % C, 58-65 % D ("very
      reverby"); 7-22 % hard to tell apart, and none at all ranked with them. Sweep a parameter's whole range in one round.
    - **The same sound, two tiers:** the no-room version of round 12 is byte-identical to round 10's v-exact-no-onset
      (the same fit). It ranked C beside heavy rooms and A beside light ones. A tier is a place in its round, not a
      grade: compare across rounds only through a version both share.
    - **The score can't hear it yet:** replayed on all 26 violin rounds (`tools/eartest.py`), the score orders 65% of pairs
      as the user did. How much the held harmonics swing agreed 66% on its own (nearly every pair from round 6 on, few
      before), but added to the score at any weight it did no better; nor did penalising only a steadier synth. The
      level after the note's held part (a legato melody rarely leaves one to read) was a coin flip. Neither was kept.
    - **Matcher:** `match_excitation` now fits bows with `fit_blown`: held levels per key and velocity layer, no onsets
      (bows read the table through the tube path when entries have `vel` or `onset`). Measured with `bow_noise` 0.
      `match_audio`'s bow does the same on a note held over ~1 s (shorter: the smooth curve, as before).
    - **Preset:** Matched Violin refitted at an 18 % room. Its Space macro sets 0-45 % (0.4 = as matched).
    - **Not tested:** fast passages, other bowed strings. The room is not added by the matcher: none and ~20 % tied.

50. **A pretrained audio embedding as the score? (tried, not kept, 2026-12-23):** `tools/embedtest.py` replays the same
    72 blind rounds as `eartest.py`, with the same notes and the same placement in each example. It embeds every note
    and the whole clip with PANNs Cnn14 (every conv block and the embedding), CLAP (`laion/larger_clap_music`), AST
    (AudioSet, every second layer) and MERT-v1-95M (every layer). Each is compared to the recording by cosine distance of
    the time average, the average plus spread, and the aligned frames one by one: 156 terms. The models live in their
    own venv (`~/.cache/mcpsynth-embed`; see the script's docstring), not in the project's.
    - **Synth against synth, the current score:** piano 75%, violin 65%, trumpet 87%, clarinet 100% (15 pairs).
    - **Best embedding on the violin: 68%** (AST layer 0, the patch projection: little more than a spectrogram), with
      piano 80% but trumpet 69% and clarinet 47%. PANNs' embedding 67% (piano 65%), MERT's frames 61-65%. All inside
      the score's 90% range (56-73%), and the best of 156 terms is expected to look that good by chance. Whole clips
      did worse than notes. CLAP was among the weakest (violin 48-61%).
    - **Added to the score** (ranked within each round, weights 0.25-1): violin 64-68%, and every gain cost the
      clarinet or the trumpet.
    - **Round by round** the embeddings win violin rounds the score loses and lose rounds it wins, with no model
      doing that consistently. The bow-noise round (20 pairs) is a coin flip for all of them.
    - **What that says:** what the user hears in the violin isn't in a general-purpose embedding either. These models
      tell instruments apart, not one violin take from a slightly different one. A metric trained on the saved rounds
      themselves is the remaining route, but at ~300 violin pairs from one tune it would overfit. More rounds of new
      instruments are the better use of listening time.
    - **Two traps found on the way:** panns_inference leaves Cnn14 in training mode (SpecAugment drops random stripes,
      so every run differs), and CLAP's default `fusion` crops clips over 10 s at random. The script fixes both.

51. **The melody round as a tool (done, unreleased, 2026-12-23):** `mcpsynth/melody.py`. Late starts, note balance
    and note ends were all heard first in melodies (milestones 47-49), so the match tools now render one.
    - **`match_excitation`** returns `melody_instrument_wav` and `melody_patch_wav`: the default tune (the violin
      and clarinet rounds' shape: a loud slurred phrase, a soft low one, a quick high one, 27 keys) across the
      instrument's sampled keys, played by its own samples and by the fitted patch, each phrase at the same
      loudness in both, -20 LUFS. Ready for `ab_test`.
    - **`match_audio`** gives each candidate a `melody_wav`. On a phrase the candidate plays the phrase's own notes
      beside `melody_reference_wav` (the phrase, from its first note, up to 30 s), each note levelled to the
      recording's over its first 1.5 s, since a velocity read from a recording would be a guess. On one note: the
      tune around it, no reference.
    - **Transcribing a phrase:** `find_notes` splits on loudness, so slurred notes merged (the violin tune's soft
      phrase read as one note: 10 of 20 found). Now each note is split again where the pitch settles over 0.7
      semitones away for 75 ms (vibrato and single misread frames don't); notes too short to follow get one pitch.
      On the violin and clarinet sample melodies: 20 of 20 and 18 of 19 notes, none spurious. The miss is a 0.12 s
      slurred clarinet note.
    - **Not done:** velocity from the recording (levelled instead), legato between transcribed notes (each is
      lifted before the next), and `match_key_tracking` still returns only its octave run.
    - `tools/diagnose/melody.py` now uses the module and plays the default tune when the config has no `notes`.

52. **Swap rounds in one call (done, unreleased, 2026-12-23):** MCP tool `swap_round` and `mcpsynth/swaps.py`
    (`tools/diagnose/ingredients.py`'s code, moved unchanged: same scores and byte-identical WAVs on the trumpet
    config). From a store instrument it picks 4 keys over the range in the loudest layer plus the middle one in the
    softest (or `keys`; or WAV `paths`). It builds the 11 variants (or `swaps`, always with the rebuild as the
    control and the patch as it is as an anchor) and opens the blind round with the recording as the reference.
    About 20 s for the Matched Violin.
    - **The prediction is kept:** the score of each variant goes into the round's `predictions.json`, and
      `ab_results` reports how many cross-tier pairs it put in the user's order (ties half, as in eartest). Read
      only after the user has sent, so the round stays blind.
    - **Notes that don't hold** are refused: the level just before `dur_s` must be within 20 dB of the held level.
      The old length check passed any file long enough, ringing tails included.
    - New swaps go into `SWAPS` and `variants`; the fitted violin body (idea 2) is the first candidate.

53. **An anchor across rounds (done, unreleased, 2026-12-23):** `ab_test(series=..., anchor=...)`. A tier is a
    place in its round: milestone 49's byte-identical render went C -> A with different company. The first round of
    a series takes the anchor WAV (copied into renders/ab/series/, so re-rendering its source can't change it), and
    every later round of the series adds it as one more blind example. An anchor already among the examples (the
    same bytes) isn't doubled; an anchor of another length than the examples is flagged.
    - **`ab_results`:** each example's `vs_anchor` (tiers above the anchor: +2, level: 0, below: -1) and a
      `series_table`: every version from every sent round of the series, one row per file (by content, so a
      version repeated in several rounds is one row with each round's place and the mean), best first, plus the
      anchor's own tier per round (its moving is the company changing, not the sound).
    - **Not done:** `swap_round` has no series (its rounds have their own anchor, the patch as it is), and rounds
      from before this have none: eartest still compares only within rounds.

## Next (todo)

- The Matched Violin in a DAW. Last DAW test (2026-12-10, Ardour, v0.28.0's Matched Salamander Piano): "the best modelled piano
  we've had so far", "the depth is there".
- Measured differences that weren't heard as faults:
  - The 3-6 kHz partials on C4-C6 die 1.3-1.8x faster than the real piano's. The excitation sets the start
    levels, not the decay. Measured before the excitation; not measured since.
  - The bass's upper partials still run flat (the stages can't follow its stretch); a high-order design tied.
  - Bright settings ring more partials above 3 kHz (98 peaks vs the real's 69).
  If the piano's top end or treble sustain is ever called synthetic, start with the first one.
- Ideas after milestone 49 (2026-12-22), roughly in order:
  1. ~~Score from a pretrained audio embedding~~: tried in milestone 50, no better than the score.
  2. A fitted violin body: a dense per-microphone body filter estimated from the recording, so vibrato sweeps the
     harmonics over narrow resonances and makes the ~6 dB swings itself ("homogeneous tone"; the room only faked it).
     **Probably already answered (found 2026-12-23):** round b1 (2026-12-13, renders/diagnose/violin/predictions.md,
     `tools/diagnose/violin_body_swings.py`) put the real violin with its swings removed in S beside the recording,
     and the synth with each harmonic's level following its own note's vibrato (per-note body slopes, more exact
     than one shared body) in B, under the plain synth's A. A shared fitted body would be a smoothed version of
     that. Only worth a round if the "homogeneous tone" comment returns on a patch whose starts are already right
     (b1's S versions all had the recorded onset).
  3. ~~The melody round as a tool~~: done in milestone 51.
  - Engine:
    - Legato and transitions: slurs, glides, bow changes with the string still sounding. No round has tested any.
    - A living vibrato: rate and depth varying note to note and starting late, the spread fitted from the recording.
    - Swells within a note (bows, winds), fitted from recordings with crescendos, on aftertouch or the mod wheel.
    - A bow with pressure and position as continuous controls, so the uneven start is set, not an accident.
  - Matcher and process:
    - ~~An anchor version kept in every blind round~~: done in milestone 53 (`ab_test` series).
    - `match_reverb` as a capped last step (heavy rooms lost).
    - New instruments to find new gaps: a flute (jet untested), a cello, a plucked guitar.
    - ~~A swap-round tool~~: done in milestone 52.
