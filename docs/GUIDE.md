# McpSynth sound design guide (for agents)

You are programming a synthesizer you cannot hear. You have three substitutes for ears:
the **spectrogram image** returned by `render`, the **analysis numbers**, and **the user**
(`play` a file, then ask). Use all three. Numbers catch failures; only listening judges beauty.

## Workflow

1. Read this guide once. Look at `presets/examples/*` (`list_presets`, `load_preset`): they are known-good starting points.
2. Translate the request into concrete sonic properties before touching parameters:
   attack (percussive / soft / swell), brightness (dark … bright), movement (static … evolving),
   width, tail length, tonal vs. noisy, harmonic vs. inharmonic (bells/metal), register.
3. Write a patch. Start small: the engine fills in defaults.
4. `render` it with a preview that matches the sound's role (pads → `chord` or `drone`, basses → `low` or
   `bassline`, plucks/bells → `plucks`, leads → `melody`, timbre check → `single`).
5. Check: `warnings` empty? `descriptors` match your intent? Spectrogram shows the shape you meant?
   Loudness near -16 LUFS (apply `level_hint_db` to `master.level_db`)?
6. Change one or two things per iteration and re-render. Stop when it matches the intent; don't polish forever.
7. For a set of N sounds: use `render_batch` and compare them on the contact sheet. Then `save_preset`
   into one folder per request, with a `description` that says what the sound is for.
8. Offer to `play` the results to the user (pass several paths to play them in sequence; `stop` ends playback)
   Whenever the user compares candidates (to zero in on a sound, matched or imagined; before vs after a change),
   use `ab_test` instead: a page where they rank them in tiers by ear, then `ab_results`. It is always blind
   (shuffled letters, loudness-matched, the original playable when matching); keep it blind in what you say:
   don't name which letter is new, saved or your pick until they've sent. Knowing biases the ear.
   A tier is a place in its round, not a grade (one render went from C to A with different company): for rounds
   you'll compare, give them one `series` name and, in the first, an `anchor` (the saved version of the same
   notes). Every round of the series then holds the anchor as one more blind example, and `ab_results` places
   each version against it (`vs_anchor`) and lists every version of the series (`series_table`).
   Ask which directions to pursue.
9. **Tell the user, briefly, how you got the sound** (at most 3 sentences per reply, not per preset). Name the
   one or two decisions that matter, in plain synth terms, so they learn what the knobs do:
   - "For the spacey feel I stacked detuned saws with a slowly sweeping lowpass and put a 9 s dark reverb on it."
   - "I made the bells quieter by lowering master level 4 dB and shortened the FM envelope so the attack is
     less sharp."
   - "The acid squelch is a resonant 24 dB lowpass whose envelope sweeps the cutoff up 3 octaves on every note;
     velocity opens it further for accents."
   Skip the parameter dump: say what a value does ("a long attack so it swells in"), not just its number.

### Matching a recording (`match_audio`)

When the user wants "this sound" from an audio file, run `match_audio(path)` rather than guessing. It takes about
`time_s` seconds (default 120, every CPU core), so say so first.
- **Input:** one note, or a phrase. In a phrase it matches the clearest note; pass `at_s` to choose the note
  sounding at that time.
- **What it does:** it analyses the note (pitch, harmonics over time, inharmonicity, noise, envelope) to pick
  layouts and a starting point. Then it searches each layout's few main parameters against a perceptual distance
  (log-mel spectrograms, the loudness curve and the long-term spectrum; level doesn't count). Pitched notes add
  the partials' stretch (a piano's upper partials run sharp; without it the ear hears buzzy, saw-like), and
  decaying notes each partial's decay rate.
- **Layouts:**
  - `subtractive`: VA through an enveloped lowpass.
  - `wavetable`: a table made from the recording's own harmonics at moments from the attack on, swept by an
    envelope. Often the closest for harmonic sounds.
  - `fm`: two operators with an index envelope, ratios suggested by the partials.
  - `physical`: strings, and modal bars, bells and plates; for a held note a real bow on a string, with a tone
    curve over its harmonics taken from the recording (a string per side when it's stereo) and Brightness and
    Vibrato macros. With the instrument's other notes at hand, follow with `match_excitation`.
  - `noise`: filtered noise, for unpitched sounds.
- **Pulsing:** a steady pulse in the level is measured, not searched. Copies of the note just above and below
  it mean tremolo (a vibraphone's fans), which every candidate gets as an LFO on `amp.level`; one extra note
  beside it means detuned strings or bars beating, which becomes the starting unison detune.
- **What you get back:** the best candidate per layout, closest first. Each has:
  - its `distance`: under ~0.3 is near-identical (a synth matching its own render), 0.5-0.7 a good match for a
    real instrument, around 1 the same family, over ~1.5 a different sound;
  - its `terms`: spectrum, envelope, timbre, stretch (pitched), decay (decaying notes). The largest says what's
    off: a large stretch on a piano means unstretched partials (wavetable, FM, subtractive can't stretch);
  - a WAV, plus a finished patch with Brightness and Length macros (the fit sits at 0.5);
  - a `melody_wav`. When the file holds a phrase, the candidate plays the phrase's own notes, found by onset and by
    pitch (slurred notes have no onset of their own), each note levelled to the recording's. Rank these blind
    beside `melody_reference_wav`, the phrase itself. A file of one note has no phrase to copy: `melody_wav` plays a
    tune around it, and `melody_reference_wav` is null.
- **Then:** let the user rank the candidates blind (`ab_test`): the notes against `target_wav`, and the melodies
  against `melody_reference_wav` when there is one. Late starts, note ends and the balance of soft and loud were
  each heard first in melodies. Refine the choice by hand:
  effects, velocity, key tracking (only one note was matched), space. The result is a starting point.
- **Limits:**
  - One note is matched, so the result can't capture what changes across the keyboard.
  - Reverb in the recording is heard as a long tail.
  - Very complex sources (a full mix, several voices at once) don't match well.

### Harmonics from recordings (`match_harmonics`)

For a layer that makes many partials (a physical string, a filtered saw, FM), `match_harmonics(patch,
instrument=..., keys=[...])` (or `paths` + `key`) fits that layer's own settings and the amp envelope to the
recording's harmonics 1-16 in four windows (strike, early drop, body, tail) at a few keys (default 5 over the
middle of the sampled range). It returns the best-scoring patch and up to 3 clearly different `candidates`, each
with a WAV. Play them: equally scored settings sound different, and the score misjudges pianos. On the Salamander
piano the fitted string (harder hammer at ~1/7, less soundboard, quicker early drop) gave the user's "best piano
tone so far"; in a second run the user heard a lower-scoring candidate as equal to it and the best-scoring one as
worse. What it can't copy: a real instrument's note-to-note differences in harmonic balance (6-10 dB per key on
the piano). A noise "knock" layer for the piano was tried and failed by ear (unfiltered: a hi-hat; lowpassed at
the measured level: inaudible).
Held notes (a pad, an organ, winds) are compared over 0.15-1 s instead, without a strike (the report says
`held`). A bow layer (exciter `friction`) is refused: no setting of it makes a violin's harmonics; its tone curve
per key (`match_excitation`) does.

### Reverb from recordings (`match_reverb`)

`match_reverb(patch, path=...)` (or `instrument=..., key=...`) fits a reverb so the patch sounds like it's in the
recording's room: how each octave band's tail falls over time, and how uncorrelated the two channels become (the
room's diffuse sound; this keeps a source's own long decay from being read as room). Match the source first with
the other tools, then the room. A mono recording is judged by its tail alone (the notes say so); a dry one gets
no reverb. Play the three WAVs (recording, dry, fitted) and let the user judge the space, not the source.
For a close-miked instrument (a sampled piano): if the dry patch's bands fall much faster than the recording's
(`fall_db_s`), lengthen the source's own decay first; then fit a short stereo space with `max_decay_s=0.8,
max_mix=0.4, max_predelay_ms=20`. Uncapped, the reverb becomes a hall covering a too short decay; the width two
spaced mics hear comes from a short space (this brought the Salamander piano's fullness back, by ear).

### Partials from recordings (`match_partials`)

`match_partials(patch, key, instrument=...)` (or `paths=[...]`) makes a patch's partials match a recorded note's:
the recording's strongest partials (up to 8) are tracked for frequency, level re the strongest and fade (dB per
second); the patch's partial near each is traced to the layer that makes it, and that layer is retuned, re-levelled
and its fade set (amp_env decay_s with sustain 0, or a physical decay_s). A partial the patch lacks gets a sine
layer in a free oscillator slot, or in place of a near-silent layer (40 dB under the strongest partial; noise
layers and layers that modulate others are kept). Run it before `match_round_robins`, on a patch that already has the main layers
(e.g. from `match_audio`). Read `extra_partials` (loud partials the recording lacks) and `notes`. Ear-tested on the
glass: it reproduces the hand fit that the user called the best so far (partials 11-22 cents off, upper partials
fading 3-4x too slowly: heard as out of tune).

### Round robins from recordings (`match_round_robins`)

Real instruments never play a note the same way twice. `match_round_robins(patch, key, instrument=...)` (a sampler
instrument's round robins at that key; or `paths=[...]` of WAVs with repeated hits) measures each hit (loudness,
pitch, brightness, decay, attack time, and each strong partial's level, up to 4, or for sounds without clear
partials timbre: the main way the hits' spectra differ), finds the independent ways they differ (often just one: a harder hit is louder,
rings longer and is darker or brighter), and gives the patch one per-note random source per way
(`note_random`, `note_random2`, `note_random3`) on the parameters that produce it. It works out which parameters
those are by rendering the patch with small nudges, subtracts what the patch already varies by itself (free LFOs,
noise), solves for all of them at once (a small penalty prefers fewer, smaller ranges), and checks the result
twice with 40 rendered notes (rendered 3 s apart: a ringing tail under the next
note would make quiet notes read louder). Candidates include the levels of a layered patch's oscillators (they
shift the timbre; the loudest layer ±6 dB, quieter ones ±12), strike and wavetable positions, filter resonance
and the amp attack. Timbre ignores bands more than 40 dB under the strongest (mostly masked). After the fit, the ranges that
change the balance across the spectrum shrink until no band's middle 80% of notes spans more than the recorded
hits (else a patch missing some recorded bands over-drives the ones it has: a partial swinging past the
fundamental sounds out of tune). Before fitting, tune the patch's partials and match how fast each fades: an
inharmonic partial that rings longer than the recording's sounds out of tune even at the right pitch. A random range can
only vary what the patch has: if the recording's hits differ in a partial the patch lacks (or plays far louder
than any hit), timbre ends up in `not_reached`; add or re-level that layer first, then fit. The demo plays a
typical take of 8 notes (the median loudness spread of 16 seeds), not one seed's luck. The report gives the spreads (recorded, before, after); a
measure in `not_reached` has no parameter in the patch to drive it (e.g. brightness without a filter on a modal
bar: add one if it matters). Play `recording_wav` and `patch_wav` (8 repeated hits each) to the user. Feed it one
velocity layer: hits at different strengths count as variation. Example: Glasses of Water, key 80 → Matched
Glass: ±4.9 dB level with ±0.6 octave of ring time on one source, a quieter second source on level (the user
heard the hits vary like the recording's with an earlier version of the fit).

### Key tracking from a multisampled instrument (`match_key_tracking`)

`match_key_tracking(patch, instrument)` measures a sampler instrument from the store at its sampled keys (each at
its own root, one velocity layer) and the patch at the same keys: level, brightness, decay and a stiff string's
inharmonicity. The per-octave trend of their difference becomes `key` routes on the parameters that move those
measures (an existing key route is adjusted, `was` shows the old amount). Lines only: per_key in the report shows
where a measure bends (a piano's wound bass is stretched like its treble, a V the line can't follow; the median of
pairwise slopes keeps it from flattening the trend). Default `shape: "curve"`: key routes with 6-point curves
over the sampled keys, smoothed, held flat beyond the keys where a measure was readable. Play `instrument_wav` and
`patch_wav` (an octave run). Ear-tested on Salamander → Matched Salamander Piano: lines were better than none,
curves (all 30 sampled keys) better than lines (user), mostly in the top octave's level and decay.

### Commuted excitation (`match_excitation`)

A hammered string's partials start at levels its hammer model sets: a smooth pattern. A real piano's is uneven
(which partials are strong or weak changes note by note, gradually along the keyboard), and blind tests on the
Salamander's bass found that pattern is what separates "piano strings" from "a large drum": with the synth's own
pattern every bass note boomed; with the recording's (or the neighbouring note's) it didn't; no hardness,
position, brightness or low cut reached it. `match_excitation(patch, instrument)` measures each partial's level
0.05-0.3 s after the onset at the instrument's sampled keys and in the patch, and writes their difference (each
key's curve keeping the note's energy, within ±24 dB) as every hammer oscillator's `excitation` table: the blow is
filtered per key on its way into the strings (the decay and beating stay the model's). Keys with fewer than 6
measurable partials (the top octaves) get a flat curve; past a key's last partial the curve returns to the
model's own level, and faint partials above 4 kHz (45 dB under the strongest) are skipped (a melody sounded closer
to the recording without them). A hammer panned past halfway (left or right) is fitted to that channel of the recording:
with the twin-string recipe (two hammers panned hard left and right) each side gets its microphone's own
partial pattern, the recording's stereo image, which is what a piano's "depth" turned out to be (blind: the real
partials in mono lost it; both bass and melody preferred per-channel tables to one shared table). Run it last, after match_key_tracking and any hand tuning:
the table is relative to the patch's own pattern, so change hardness, position or brightness and run it again.
Ear-tested (Matched Salamander Piano, blind): the bass lost its boom and "feels fuller"; a melody tied (a better
"sound shape", a little less fullness up top).

**Bowed strings** (friction): the same call fits a violin the way it fits a tube: each harmonic's held level (0.6-2 s)
per key and velocity layer, but no fitted start. Use two identical friction strings panned hard left and right and
`tongue` 0: the string then builds up over ~0.3 s, some keys settling into an uneven, rougher motion, and that
beat every cleaner start tried (`tongue` 0.15-1, alone or with each harmonic's recorded start fitted on top: "fast
attack and release, homogeneous tone"). A recorded violin's held harmonics swing ~6 dB as the vibrato sweeps them
over the body's resonances, and its notes ring on after the bow leaves; a short dense reverb (size 0, decay 0.5 s,
predelay 0) adds both, and the fit measures through it. By ear, up to ~22 % mix ranked with none (all A) and more
was heard as reverb; keep it light or leave it out. Ear-tested (Matched Violin): A, the recording alone in S. A tier
is a place in its round: the same render went from C to A with different company.

**Blown tubes** (brass, reeds, flutes; model 'tube'): the same call keeps each harmonic's exact level, for every
velocity layer of the instrument, plus how each harmonic enters over the first 0.6 s (a trumpet's high overtones
bloom late, each note its own way). Start from a tube that leaves no holes to fill: brightness 1 and, for lips,
position 0 (no extra buzz), hardness 0.3, `tongue` 1 (soft breath alone takes ~100 ms to speak). Notes must be held
for over a second; sample every third or fourth key or closer. Ear-tested on a trumpet (blind, single notes): A against the old
preset's C; without the onsets, without the soft curves, or on keys between the sampled ones: B.
On a melody it tied with the recorded samples themselves (S), and so did a clarinet (reed: position 0.4, hardness
0.3, `tongue` 1), in its first round.

**The melody round:** besides the octave run, `match_excitation` returns `melody_instrument_wav` and
`melody_patch_wav`: the instrument's own samples and the fitted patch playing one tune, each phrase at the same
loudness in both. The tune is a loud slurred phrase, a soft low one and a quick high one, across the sampled keys.
Give the patch's melody (and any alternatives fitted the same way) to `ab_test` with `melody_instrument_wav` as the
reference, early: single notes hide a late start (the trumpet's fourth round was an A with notes that took 100 ms
to speak). For more versions, or your own notes, use `tools/diagnose/melody.py`; without `notes` it plays the same
tune.

### When a model "isn't right" and every knob ties

For a held note (blown, bowed, sung), start with `swap_round(patch, instrument)`: it splits a few of the
instrument's notes into ingredients (each harmonic's held level, its onset, the pitch course, the noise, the stereo
image), swaps them one at a time with the patch's, and opens the blind round, with the recording as the reference,
in about 20 s. The rebuild (the control) and the patch as it is (an anchor) are always in; `swaps` picks the rest.
The score's prediction is saved with the round, and `ab_results` reports how often it agreed with the user. The
trumpet took four rounds this way. For loose WAV files, `paths` + `keys`, or `tools/diagnose/ingredients.py`.

Rebuild the reference and transplant before adding features. tools/diagnose (see its README) splits a recorded
note into its spectral peaks and sums them back. If that rebuild sounds like the recording, build hybrids: one
ingredient of the real note on the synth, the reverse, or one ingredient smoothed away. Rank them blind with
`ab_test`. An ingredient that moves the rank is the cause; one that ties is ruled out.

This is how the piano's flaws were found (PLUGIN_PLAN milestone 43). Lessons that carry over:
- **Partial levels per key decide the instrument's character.** The synth's "boom" was its smooth partial-level
  pattern, and the real pattern removed it. The real pattern is uneven and shared by neighbouring keys, not a
  fixed EQ. A random pattern of the same spread was worse than none.
- **Envelope shapes need swings, but any natural ones do.** Smoothed envelopes sound synthetic. Swapping real and
  synth shapes changed nothing.
- **"Depth" is the stereo image.** Each microphone hears its own partial pattern. The same partials in mono lost
  the depth, and the synth gained it with the real per-channel pattern.
- **Change one thing per version.** A violin hybrid won with a new tone curve and, unnoticed, a better loudness
  balance between its notes; telling them apart took four more rounds. Compare the notes' levels too.
- **The numbers and the ear disagree often.** Two fits that matched the recording better by the numbers lost by
  ear. Keep the version the ear prefers.
- **Ruled out for the piano:** the hammer's attack time, the body or soundboard residual, string counts, detune,
  stiffness spread, strike position, accurate bass dispersion, loop lowpasses, low cuts and the amp envelope's
  shape. Milestone 43 gives each result.

### Working with the plugin in the user's DAW

The user runs McpSynth plugin instances in their DAW, each with a name shown in its header ("synth 13").
Each instance has a **test bin** (right side) and shows the shared **library** (left side).

- "Make 5 pads in synth 13": design and render them as usual, then `send_to_instance("synth 13", [patches])`.
  They appear in that instance's test bin, numbered in the order you send them. The user clicks to audition live.
- `send_to_instance`, `save_preset` and the match_* tools return `warnings` when a patch fails a check: a macro
  that barely changes the sound (a fit can push its target to the end of its range: move the base value so the
  macro has room, keeping the default sound), clipping at a full-velocity chord or repeated hits (previews are
  loudness-matched and hide it: lower master.level_db as suggested), or far too quiet. Fix them before the user plays.
- `list_instances` shows which instances are running. If the named one isn't there, say so (DAW closed? renamed?).
- "Make 3 versions of the third melody": `get_instance("synth 14")` returns the test bin in the order the user
  sees it (`index` 1, 2, 3…) with full patches; base the variations on that patch and send them back.
- `loaded` says what the user currently has loaded; `rejected` lists presets they dismissed: learn from it.
- The **user** saves keepers from the plugin (moves them to the library). Only use `save_preset` when asked;
  it takes an optional `folder` ("stranger things", "pads/dark"). The library can have user-made folders, so
  `list_presets` paths may look like `library/pads/dark-pad.json`. The user can also rename presets in the
  plugin (test bin too), so match by `get_instance` index, not by the name you gave.
- **The plugin plays everything, live, exactly as in your renders** (oscillators, filters, envelopes, LFOs, mod
  matrix, voice modes, effects, macros). Effects run on the plugin's whole output, after all voices. Delays and synced
  LFOs follow the song tempo in the DAW. Clicking a preset sets its macro knobs to their `value`s. `unsupported_in_plugin` would list anything the plugin can't play.

### Community library
`search_community` searches presets shared by McpSynth users (github.com/MomoPewpew/McpSynth-presets): good starting
points when the user asks for sounds; render, adapt and send them like your own, and say which ones came from the
community. `share_preset` opens a pull request adding a preset, **only when the user asks to share**: never offer,
suggest or ask about sharing. Shared presets are CC0 (public domain): mention it if the user may not know. The
plugin's Community tab lets the user browse the same library.

### Making N variations that belong together

Vary the **architecture**, not just knob values: one FM bell, one formant wavetable choir, one noise-based
wind texture, one detuned-saw pad. Ten pads that differ only in cutoff are not ten presets.
Tie the set together with shared choices: the same reverb character, a similar tonal center of gravity
(e.g. all dark-to-warm), similar movement speed, related tunings (e.g. +7/+12 semitone layers throughout).

## Patch structure

```json
{
  "schema": "mcpsynth/0.1",
  "name": "Nebula Drift", "description": "slow dark pad for space scenes", "tags": ["pad", "space"],
  "seed": 0,
  "voice":       {"mode": "poly", "glide_s": 0, "glide_mode": "legato"},
  "oscillators": [ {…}, … ],        // 1-4, summed
  "filters":     [ {…}, … ],        // 0-2, in series, per note
  "envelopes":   {"amp": {…}, "env1": {…}, "env2": {…}},
  "lfos":        [ {…}, … ],        // 0-4, named lfo1..lfo4 by position
  "macros":      [ {"name": "Space", "value": 0.4}, … ],   // 0-4 knobs in the plugin: sources macro1..macro4
  "modulation":  [ {"source": "lfo1", "target": "filter1.cutoff", "amount": 1.0}, … ],
  "fx":          [ {…}, … ],        // applied in order to the summed output
  "master":      {"level_db": -6, "velocity_sensitivity": 0.5, "width": 1.0}
}
```

Minimal valid patch: `{"oscillators": [{"type": "va"}]}`.
Signal flow per note: oscillators → filters → amp envelope → (sum of all notes) → fx → master.
Use `synth_guide(section="schema")` for the exact JSON Schema.

## Reference (units, ranges, defaults)

### Oscillators: all types share
| field | unit / range | default |
|---|---|---|
| level_db | -60..6 dB | -6 (noise: -18) |
| semitones | -48..48 | 0 |
| cents | -100..100 | 0 |
| pan | -1..1 | 0 |
| unison.voices | 1..8 | 1 |
| unison.detune_cents | 0..100 total spread | 10 |
| unison.spread | 0..1 stereo | 0.5 |
| random_phase | bool | true |
| fixed_hz | 1..20000 Hz, optional | none (follows the note) |
| amp_env | envelope, optional | none |

- `fixed_hz`: the oscillator ignores the played note (drum bodies, fixed resonances). semitones/cents/pitch mods still apply on top.
- `amp_env`: the oscillator's own level envelope, multiplied with `envelopes.amp`. Use it for layers that must decay at
  a different speed, e.g. a 80 ms snare body under a 250 ms noise tail, or a short click on a long pad.

- **va**: `wave` saw | square | triangle | sine | pulse; `pulse_width` 0.05..0.95 (pulse only).
- **wavetable**: `table` + `position` 0..1. Tables:
  - `basic`: sine (0) → triangle (0.33) → saw (0.67) → square (1)
  - `pwm`: square (0) → thin pulse (1): nasal, reedy
  - `harmonic_sweep`: dark (0) → bright (1): a "filter sweep" with no filter; smooth, clean
  - `formant`: vowels A (0) → E → I → O → U (1): vocal, choir-like; great slowly modulated
  - `odd_even`: hollow, clarinet-like (0) → full, saw-like (1)
  - `sparse`: organ/bell-ish sparse partials that shift with position: glassy
  - `digital`: random harsh spectra: aggressive, glitchy; use with care
  - **Your own tables** (wavetable and granular oscillators): the patch's `wavetables` list (up to 4), each
    `{"name": "...", "harmonics": [[...], ...]}` or `{"name": "...", "data": "..."}`; use with `table: "<name>"`.
    - `harmonics`: 1-16 frames, each the harmonic amplitudes from the fundamental up (up to 256, sine phase);
      `position` morphs through the frames. Design spectra directly: [[1, 0, 0.33, 0, 0.2]] = soft square;
      odd-only = hollow; a bump around harmonics 8-12 = a vocal/brass formant; skipped harmonics = bell/organ.
      Ear-tested: mellow [1, 0.3, 0.1] → [1, 0.6, 0.5, 0.2, 0.3, 0.1] → odd bell [1, 0, 0.7, 0, 0.5, 0, 0.4, 0,
      0.3] → bright formant (bump at harmonics 7-12), swept by a 0.25 Hz LFO: a clean, evolving pad.
    - `data`: from `import_wavetable(path, name)`: a single-cycle WAV, or a Serum/Vital-style table of whole
      2048-sample frames (up to 16 picked evenly; default 8). Each frame costs ~1.4 KB of JSON. Cycles cut from a
      rendered sound also work: 8 cycles from a sustained Violin note kept audible "violin DNA" as a pad.
    - Band-limited per note like the built-ins (clean at any pitch); each frame is peak-normalized.
- **fm**: `carrier_ratio` (default 1), `mod_ratio` (2), `mod_fixed_hz` (0), `index` 0..20 (1).
  Integer mod_ratio = harmonic (1 → saw-ish, 2 → square-ish/hollow). Non-integer (1.41, 3.5, 7.13) =
  inharmonic: bells, metal, glass. index = brightness; >6 gets harsh fast. The classic recipe is
  index driven by a decaying envelope (`env1 → oscN.index`), so the sound starts bright and mellows.
  `feedback` 0..1 (0): the carrier modulates itself. 0.3 = warm, 0.5-0.8 = saw-like (index 0 + feedback 0.6 is a
  cheap, clean saw), above ~0.9 = gritty noise. Target `oscN.feedback`: an envelope on it = a growl that settles.
- **noise**: `color` white | pink | brown; `stereo` bool. Through a resonant bandpass = wind, breath, ocean.
- **physical**: a physical model, computed per note (no samples). An exciter sets a resonator ringing; the result
  is a real decaying instrument tone, in tune and velocity-free (use velocity → `oscN.decay` or `amp.level`).
  - `model` string | modal | tube. **string** = a plucked, struck or bowed string (guitar, harp, koto, cello).
    **modal** = the tuned modes of a `material`: marimba | vibraphone | bar | bell | glass | membrane | plate
    (mallets, bells, drums, bowls). **tube** = a blown bore (winds and brass): it sounds while the key is held and
    stops when the breath does (`decay_s` is unused).
  - `exciter` pluck (a short noise burst) | strike (a hammer or mallet pulse) | bow (noise for as long as the key
    is held: breathy, soft bowing, bowed glass and bowls) | friction (string only: a real bow. Stick-slip
    friction; `bow_noise` 0..1 (0) = rosin roughness, makes notes uneven; `hardness` = bow pressure, 0 = light and airy, 0.7 = biting, 1 = pressed and raspy;
    `position` = the bow point, 0.07 = near the bridge, edgy). Friction makes the bow's own attack: no noise
    layers or brightness envelopes needed. The string rings on when the key comes up.
    Tubes only, and a tube needs one of them: reed (clarinet: a reed valve on a closed bore, hollow odd harmonics)
    | jet (flute, recorder, pan pipe: an air jet across an open bore, breathy and pure) | lips (trumpet and brass:
    buzzing lips locking onto the bore's modes, radiated through a bell). On tubes `hardness` = breath pressure
    (louder, and fuller for reed/lips), `brightness` = the bore's tone (lips: the bell's), and `position` =
    reed stiffness (reed: brighter, louder) | jet length (jet: 0 = short, edgy; 1 = long, soft) | buzz (lips: how
    hard the lips snap shut, brassier). All are kept in tune by the model. `breath_noise` 0..1 (0.2): air in the
    breath (flutes 0.4+; brass 0.1).
  - `decay_s` 0.02..30 (2): how long the fundamental rings (60 dB). It is exact; also set the amp envelope's
    decay/release at least this long, or the envelope cuts the ring short (S 0, D ≥ decay_s, R 1-3 s for plucks).
  - `brightness` 0..1 (0.6): how long the upper partials ring compared with the fundamental (string: the 4th
    harmonic rings 7%..90% as long). It feels the same at every pitch. Long rings can't get fully dull (the
    string must stay stable): below that, add a lowpass. Too dull + long = a kalimba, not a guitar.
  - `position` 0..1 (0.2): where it is plucked/struck. Near 0 = at the end: thin, twangy (koto at 0.08 is thin;
    0.14 is fuller). 0.5 = the middle: round, hollow (odd partials); on a membrane, the centre = boomy.
    On a stiff hammered string it counts the whole string: 1/8 puts the strike's notch at the 8th partial.
  - `hardness` 0..1 (0.6): the exciter's brightness. 0.2-0.4 = finger, felt, soft bow; 0.8+ = pick, metal hammer.
    It is the "pluck noise" knob: lower it for less hiss at the attack (0.3 takes the click off a guitar pluck).
    Modulatable (`oscN.hardness`): pluck/strike/bow read it at key-down, so velocity → hardness = an exciter that
    hits brighter when played harder; on friction it is bow pressure and on tubes breath pressure, so mod wheel or
    aftertouch → hardness plays dynamics.
  - `stiffness` 0..1 (0): string only (pluck, strike, bow). A stiff string's overtones run sharp, as on a piano:
    0.5 = a piano's stretch (ear-tested), 1 = metallic. Like a real piano, stiffness is lowest around C3 and rises
    into the treble and the deep bass. The fundamental stays in tune.
  - `body` none | guitar | violin | cello | zither | box (none): the instrument body, fixed resonances that don't
    follow the note (guitar: air 100 Hz, top 205 Hz, plates 400-950 Hz, presence ~2.2 kHz; violin: 275/460/540 Hz
    and a bridge hill ~2.5 kHz; cello: 100/175/220 Hz; zither: 150/290/470/760 Hz; box: a plain wooden box;
    soundboard: broad, low-Q resonances from 95 Hz to 2.6 kHz).
    `body_size` 0.5..2 (1): 2 = twice as big, resonances an octave lower. `body_mix` 0..1 (0.8): how much
    comes through the body. Use the body instead of faking one with filters; keep filters for tone.
  - Targets: `oscN.brightness`, `oscN.decay` (time octaves), `oscN.position`, `oscN.hardness`, plus
    pitch/level/pan/ring. Unison
    must be 1 (layer a second physical osc ±4 cents for a doubled string). No fm_from or sync, but `ring_with`
    works. Modulation is followed every 16 samples.
- **granular**: a cloud of short grains read from a wavetable (`table`, `position` as on wavetable). Each grain
  gets its own pitch, table position, pan and timing, fixed for its life; grains start only while the key is held.
  - `density_hz` 0.5..1000 (20): grains per second. 3-10 = scattered droplets; 30-80 = a cloud; 200+ dense.
    `grain_ms` 2..1000 (80): grain length. Overlap = density x length; the level is normalized for it (at most
    32 grains sound at once per voice).
  - `jitter` 0..1 (0.5): timing randomness. 0 at audio-rate densities (100-1000 Hz) = a buzz at that pitch.
  - `pitch_spread` 0..24 semitones (0) + `pitch_snap` none | semitone | octave | fifth: random pitch per grain;
    octave/fifth snapping = a consonant shimmer around the chord. 0.1-0.3 unsnapped = a soft chorus.
  - `position_spread` 0..1 (0.1), `pan_spread` 0..1 (0.5): per-grain table position and stereo scatter.
  - `shape` 0..1 (0): grain envelope, 0 = smooth (Hann, pads), 1 = percussive (sharp attack, long fade).
  - **From a sample**: `sample` (an id from `import_sample`, in the sample store) instead of `table`: grains then
    read the recording, and `position` (0..1) is *where* in it (`position_spread` scatters around that). Each
    grain plays at the note's pitch relative to `sample_root` (the note at which it plays unchanged: the sample's
    own pitch from `root_estimate`, or 60 for unpitched sounds), so the keyboard plays the texture. A slow LFO or
    envelope on `oscN.position` walks through the sound at any speed (time-stretch, freeze with no movement);
    voices, field recordings and single notes make lush pads and clouds. Stereo samples stay stereo.
  - **From another patch**: `source: {patch: {...}, note: 60, vel: 0.8, hold_s: 1, seconds: 3}` writes out a
    whole patch (any preset's JSON, samplers included) and records it once when the patch loads: `note` held for
    `hold_s`, `seconds` long (up to 10), scaled to peak 1. Grains then read that recording as from a sample:
    `position` scrubs through it (the attack sits near 0, the release tail near the end) and the recording plays
    at its own pitch on `note` (no `sample_root`). One level only: the source's own granular oscillators can't
    have a source. It's self-contained, so sharing works whenever the source patch alone could be shared.
    Every edit to the patch records it again (macros don't), so keep `seconds` as short as the part you grain.
  - **From the live input**: `live_input: true` reads the plugin's **Sidechain** input (route any track to it,
    as for compressor ducking) instead of a table. The plugin keeps the last `input_seconds` (default 4, up to
    10) and `position` is *how far back* grains read: 0 = what just came in (an echoing, pitch-shifted halo of
    the track), 1 = the oldest. Grains play at the note's pitch relative to `sample_root`, so chords turn a
    vocal or guitar into a harmonised cloud. `freeze` (0..1; frozen at 0.5 and above) stops recording and the
    grains keep reading what the buffer holds: route a macro or `mod_wheel` to `oscN.freeze` (only those: the
    buffer is shared by all notes) to capture a moment and play it. Offline renders have no input:
    `input_preview` names a sample from the store that they feed in from the first note, so the patch can be
    heard and tuned; without it they are silent. Hosts that don't give the plugin its Sidechain input (the
    layout without one) feed silence.
  - Targets: `oscN.position`, `oscN.density` and `oscN.grain` (octaves), pitch, level, pan. Unison 1 (the spreads
    are the unison); no fixed_hz, fm_from, ring_with or sync, and it can't be their source.
  - Ear-tested: **cloud pad**: formant table, position 0.3 (slow triangle LFO 0.1 Hz → position 0.3), density 40,
    grain 120 ms, position_spread 0.3, pan_spread 0.8, pitch_spread 0.1; amp A 0.8, R 2; reverb 4 s, mix 0.3.
    **Shimmer**: basic table, position 0.15, density 80, grain 150 ms, pitch_spread 12 snapped to fifths,
    pan_spread 1; amp A 0.8, R 2; reverb 6 s, mix 0.4. Sparse random-semitone droplets sound unmusical: keep
    random pitches snapped to octaves/fifths, or small.
- **sampler**: plays recorded samples, mapped to keys and velocities, through the filters, envelopes and
  modulation like any oscillator. Samples live in the user's **sample store** (`~/.mcpsynth/samples`, by content
  id), so presets stay small. A sampler preset works on another computer through its **source** (below), never by
  copying the samples.
  - Get samples in: `import_sfz(path)` for an SFZ instrument (multi-sampled pianos, drums, orchestral: returns an
    `instrument` id, the zone count, `memory_mb`, notes and hints) or `import_sample(path)` for one file (returns a
    `sample` id, its length, a rough `root_estimate` and any loops in the file). WAV is built in; FLAC/OGG need
    the `soundfile` Python package. `max_layers` (default 4) keeps that many velocity layers; `max_seconds` trims
    long tails. In the plugin, zones that play straight through (no loop) **stream from disk**: only their first
    0.25 s stays in memory and the rest is read while the note plays, so even every layer of a grand piano costs
    little RAM (the sample store on disk still holds every layer imported). `controllers` switches on SFZ options
    the instrument labels on a CC (the result's `controls`): e.g. a piano's "Sampled Release" and "Hammer Noise"
    are release samples that are off at the SFZ's defaults.
  - **Release zones** (`"trigger": "release"`; SFZ `trigger=release` regions import as these): they play at key-up,
    once to their end, matched by the key and the note-on velocity: a piano's damper thump, key-off noise and string
    resonance. They skip the voice's filters and envelopes (a separate one-shot sound), take the oscillator's level
    and pan and the note's velocity gain, and fade by `rt_decay` dB per second the key was held. The voice lives on
    until they finish.
  - **Source** (the rebuild recipe): `"source": {"url": "<the pack's direct download from its publisher, a zip, tar
    or 7z>", "sfz": "<the .sfz inside it, or the end of its path>", "max_layers": 4, "cc": {...}, "pack": "<name>",
    "license": "<as stated>"}` next to `instrument`. `import_sfz` returns one ready to use (pass `source_url`, or
    ask the user where the pack came from). Imports are deterministic, so on another computer `fetch_samples(patch)`
    downloads the pack, imports it with the same settings and gets the same instrument id (or reports that the pack
    has changed since, and gives the new id). Only sampler presets whose instruments all have sources can go to the
    community library; inline zones and granular `sample` / `input_preview` can't (other people won't have those
    files). Before fetching a big pack the user didn't ask for, tell them its name and size.
  - Use: `{"type": "sampler", "instrument": "<id>"}`, or zones listed inline: `"zones": [{"sample": "<id>",
    "root": 60, "lo_key": 0, "hi_key": 127, "lo_vel": 0, "hi_vel": 1, ...}]`. Zone fields: `root` (MIDI note the
    sample sounds at), key range `lo_key`/`hi_key`, velocity range `lo_vel`/`hi_vel` (0..1), `tune_cents`,
    `gain_db`, `pan`, `keytrack` (1 = follows the keys, 0 = one pitch for every key: drums), `offset` (frames to
    skip), `loop` none | forward | sustain (loop while held, then play on to the end) with `loop_start` /
    `loop_end` (frames; end = first frame after the loop), random variations `rand_lo`/`rand_hi` (a note plays
    the zones whose range holds its random number), round robin `seq_length`/`seq_position`. A note plays up to 4
    matching zones (layers), in list order.
  - The amp envelope still shapes every note: for natural instruments use attack 0.001, sustain 1, and a release
    like the SFZ's hint (piano ~0.5-1 s; drums a long release so one-shots ring out). Velocity layers already
    carry the dynamics, so `master.velocity_sensitivity` 0.2-0.4 (the SFZ's `amp_veltrack` hint) rather than the
    default. Pitch modulation, bends, glide and filters work; level 0 dB is usually right (samples are recorded
    hot). Targets: level, pan, pitch. Unison 1; no fm_from, ring_with or sync, and it can't be their source.
  - Samples play back with 4-point interpolation: transposing far up from a zone's root dulls and aliases a
    little, so keep zones within a few semitones of their roots (SFZ instruments already are).

### Oscillator interactions (va, wavetable, fm)
One oscillator can shape another. The source is always an EARLIER oscillator (by number, from 1), never noise
(a physical oscillator can be a ring-mod or FM source, not a sync source).
`"audible": false` makes the source silent, so it only modulates (the classic setup).
- **Hard sync** `sync_to: N` (va/wavetable only; the source must not be synced itself): this oscillator restarts its
  cycle whenever oscillator N starts one, so the pitch you hear is N's. Tune this one higher (+5..+24 st) and SWEEP
  its pitch (`env1 → oscM.pitch` +12..+24, or an LFO, or a macro): the classic tearing sync lead. A fixed interval
  gives a formant-like, vocal or brassy tone. Band-limited, but sweeps of high notes still alias a little.
- **Ring mod** `ring_with: N`, `ring_amount` 0..1 (1): multiplies by oscillator N. You hear the sum and difference
  of the two frequencies instead of either: a sine source at a non-integer interval (2.71, 3.5 ×) = bells, metal,
  robot voices; at an integer interval = hollow but harmonic. Target `oscM.ring` (0.3-0.6 = a metallic edge).
- **Cross FM** `fm_from: N`, `fm_amount` 0..20 radians (1): oscillator N phase-modulates this one, like an FM index
  but for any wave (saw, wavetable). Sine sources keep it musical; saw sources get harsh fast. Target `oscM.fm`:
  an envelope on it = the bright attack of FM, on a wavetable's tone.
The source's own `amp_env` scales what it sends (a decaying modulator = a decaying effect), its `level_db` doesn't.

### Voice
`mode`: `poly` (default; every note is its own voice) · `mono` (one voice, last note wins, every note retriggers the
envelopes) · `legato` (one voice; a note that starts before the previous one ends does NOT retrigger: slides).
`glide_s` 0..5: portamento time (needs mono or legato). `glide_mode`: `legato` = glide only into overlapping notes
(acid / 808 slides, controlled by which notes overlap), `always` = glide into every note.
To make a slide in your own `notes`, let a note's `dur` extend past the next note's `start`.
Mono/legato keep a stack of held notes: releasing the newest note returns (with glide) to the newest one still held,
like a classic mono synth played live.
`bend_range` 0..24 semitones (default 2): how far the pitch-bend wheel bends all oscillators, up and down. Leads
and basses often use 2, guitar-like or dramatic dives 7-12. `mpe_bend_range` 0..96 (default 48, the MPE standard):
per-note bends from MPE controllers (see Performance controls); match the player's controller setting. The plugin also honours the sustain pedal.
`chord` (chord memory): semitone offsets every key plays, up to 8, e.g. `[0, 7]` (power fifth), `[0, 3, 7]` (minor),
`[0, 7, 12, 19]` (wide stack), `[0, -12]` (octave double). One finger plays the whole chord: the classic house stab.

### Tuning (`tuning`, absent = standard 12-tone equal temperament)
Either `edo` (equal divisions of `period_cents`, default 1200: 19, 22, 24 = quarter tones, 31; 13 with 1901.955 =
Bohlen-Pierce) or `steps` (a Scala-style scale: degrees above the root, rising, in cents `386.31` or ratios `"5/4"`,
the LAST entry being the period, usually `"2/1"`). `root` = the key playing degree 0 (default 60 = C4), `root_hz` its
frequency (default: that key's usual pitch). Consecutive keys play consecutive degrees, black keys included:
- 12-step scales keep the keyboard layout: just intonation (`["16/15","9/8","6/5","5/4","4/3","45/32","3/2","8/5",
  "5/3","9/5","15/8","2/1"]`), meantone, Werckmeister III; pure thirds and fifths, so pads and organs beat less.
- Other sizes (a 5-note slendro, 7-note pelog, 19-EDO) re-lay the keyboard: one period = n keys up. The arp's
  `octaves` and chord memory count in keys, so they move by periods/degrees of the tuning.
- Pitch modulation, bend and `semitones`/`cents` stay in 12-TET semitones; `key` and filter `key_track` follow the
  tuned pitch. In the plugin, hosts that send per-note tuning (CLAP / VST3 note expressions, MIDI 2.0 per-note
  pitch) retune individual notes on top.

### Arpeggiator (`arp`, absent = off)
`mode` up | down | updown | played (order the keys went down) | random | chord (all held keys on every step: a
rhythmic gate); `rate` a note length synced to the song tempo (`"1/16"`, `"1/8t"`, `"1/16d"`, ...); `octaves` 1-4
(chord mode: next octave each step); `gate` 0.05..1 (0.5; 1 = legato, so a `legato` voice with glide slides
between steps). The first key down starts the clock and plays at once; each step uses the keys held then, and
the arp stops when the last key goes up (the sustain pedal keeps it going). Works with chord memory, mono/legato and
every modulation (note_random gives every arp note its own value). Previews: `chord` (held chord, the
pattern's real shape) or your own notes. Short percussive amp envelopes (D 0.1-0.25 s, S 0-0.3) keep steps distinct.

### Filters
`type` lowpass | highpass | bandpass | notch; `slope_db` 12 | 24; `cutoff_hz` 20..20000 (2000);
`resonance` 0..1 (0.1; ≥0.7 is a pronounced whistle); `drive_db` 0..36 (pre-filter saturation; raises loudness);
`key_track` 0..1 (1 = cutoff follows the note relative to C4).
More types:
- `ladder`: a 4-pole transistor-ladder lowpass (always 24 dB). Rounder and fatter than `lowpass`, it loses a little
  bass as resonance rises, growls with `drive_db`, and self-oscillates (whistles at the cutoff) near resonance 1.
  The choice for acid, analog basses and leads.
- `comb`: peaks at the cutoff and all its multiples: a tuned, metallic or plucked-string resonance. With
  `key_track` 1 and cutoff 261.6 Hz (C4) it rings at the played note; resonance 0.8-0.95 = long ringing, noise into
  it = a plucked string or flute. An LFO of ±0.02 oct on the cutoff = flanger-like motion. Lowest cutoff 48 Hz.
- `formant`: a vowel filter: `vowel` 0..1 sweeps A → E → I → O → U (target `filterN.vowel`); `cutoff_hz` 2000 is the
  natural voice, higher = smaller/childlike, lower = bigger; resonance sharpens the vowel. Saws and pulses talk best.
- Filter FM (`ladder`, `comb`): `fm_from: N` lets oscillator N move the cutoff at audio rate, `fm_amount` octaves
  (1; target `filterN.fm`). A silent sine at a fifth or octave = growls and metallic sidebands; keep it 0.3-2.
Routing: `filter_routing` "series" (default: filter1 → filter2) or "parallel" (both hear the oscillators;
`filter_mix` 0..1 blends them, 0.5 = average; target `filter_mix`). Parallel lowpass + highpass = a hollow,
band-reject tone; formant + ladder with an LFO on `filter_mix` = a voice that morphs into a synth.

### Envelopes (`amp` hard-wired to volume; `env1`, `env2` free for modulation)
`attack_s` (0.005), `decay_s` (0.3), `sustain` 0..1 linear (0.8), `release_s` (0.3).
Decay and release are exponential; the stated time is when ~99% of the change is done.
Shape: `delay_s` 0..10 (wait before the attack: e.g. vibrato that arrives after 0.4 s), `hold_s` 0..10 (stay at
full level before decaying: punchier plucks and drums), `attack_curve` -1..1 (0 linear; +0.5..1 = fast start,
snappy; -0.5..-1 = slow start, a swell that blooms at the end), `loop` (while held, attack-hold-decay repeats,
each decay lasting `decay_s`: a per-note pulse or trill on `env1 → cutoff` that starts with every note, unlike an
LFO). Times can be modulated, read when the key goes down: see the targets.

### LFOs
`shape` sine | triangle | saw | square | sample_hold | smooth_random; `rate_hz` 0.01..50 (1);
`phase` 0..1; `fade_in_s`; `sync` (e.g. `"1/8"`, `"1/16"`, `"1/8d"` dotted, `"1/4t"` triplet, `"2/1"` = two bars;
overrides rate_hz, follows the song tempo; in the plugin, a free-running synced LFO also locks to the bars while the
song plays, so it lands identically on every pass); `retrigger` (false = one free LFO shared by all notes, true = per note, which
also makes `smooth_random` differ per note: organic). The jumps of `square`, `saw` and `sample_hold` ramp over 4 ms
(at most a quarter cycle), so gates and auto-pans don't click.

### Modulation
Sources: `lfo1`..`lfo4` (bipolar -1..1), `amp_env`, `env1`, `env2` (0..1), `velocity` (0..1),
`key` (octaves from C4, bipolar), `note_random` (fixed random -1..1 per note: per-note variation; `note_random2`
and `note_random3` are drawn independently, for things that should vary separately, e.g. level and pitch),
`macro1`..`macro4` (the knob positions, 0..1; see Macros), `mod_wheel`, `aftertouch` and `slide` (the player's
keyboard, 0..1; `aftertouch` and `slide` are per note on MPE controllers; see Performance controls),
`release_velocity` (how fast the key came up: -1 slow .. +1 fast, 0 while held and on keyboards that don't measure
it).

**Curves**: a route's `curve` reshapes its source before `amount`: `[[x, y], ...]` (2-8 points, x increasing),
straight lines between points, flat beyond the ends; the route adds amount x y (x via). On `key`, x is octaves
from C4: `{"source": "key", "target": "osc1.stiffness", "amount": 1, "curve": [[-4, 0.3], [-1.5, 0], [3, 0.4]]}`
= stiffer at both ends of the keyboard, like a piano. On `velocity`: a velocity curve (`[[0, -1], [0.6, -0.2],
[1, 0]]` on amp.level 12 = soft notes drop off fast). Voice targets only (not effects), not from release_velocity.

Targets and the unit of `amount`:
| target | amount unit |
|---|---|
| `pitch` | semitones, all oscillators (vibrato: lfo 4-5 Hz, 0.1-0.3; faster sounds nervous) |
| `oscN.pitch` | semitones |
| `oscN.level` | dB |
| `oscN.pan` | pan units |
| `oscN.pulse_width` | 0..1 (va pulse) |
| `oscN.position` | 0..1 (wavetable; physical: pluck/strike point, bow point, reed stiffness, jet length, buzz) |
| `oscN.brightness` | 0..1 (physical) |
| `oscN.hardness` | 0..1 (physical: exciter hardness at key-down; bow or breath pressure) |
| `oscN.stiffness` | 0..1 (physical string: read at key-down; `key → stiffness` steepens or flattens the stretch up the keyboard) |
| `oscN.decay` | time octaves, +1 = rings twice as long (physical) |
| `oscN.density` | octaves, +1 = twice the grains per second (granular) |
| `oscN.grain` | octaves, +1 = grains twice as long (granular) |
| `oscN.index` | FM index (fm) |
| `oscN.feedback` | FM feedback 0..1 (fm) |
| `oscN.fm` | cross-FM depth, radians (needs `fm_from`) |
| `oscN.ring` | ring-mod amount 0..1 (needs `ring_with`) |
| `oscN.detune` | unison detune cents, added to `unison.detune_cents`; physical hammer: cents added to `string_detune_cents`, read at key-down (`key → detune` with a curve: less beating in the bass, where equal detune sounds like a slow flanger) |
| `filterN.cutoff` | **octaves** (1.0 = doubles cutoff at full source) |
| `filterN.resonance` | 0..1 units |
| `filterN.drive` | dB, added to `drive_db` |
| `filterN.vowel` | 0..1 (formant) |
| `filterN.fm` | filter-FM depth, octaves (needs `fm_from`) |
| `filter_mix` | 0..1 (parallel routing) |
| `amp_env.attack`, `.decay`, `.release` (and `env1.*`, `env2.*`) | time **octaves**: +1 = twice as long, -1 = half. Read at key-down; not from envelope sources. `velocity → amp_env.attack -2` = hard notes snap, soft ones swell; `key → amp_env.decay -1` = high notes ring shorter, like a piano |
| `lfoN.rate` | **octaves**: +1 = twice as fast. Retriggered LFOs: any non-LFO source (`env1 → lfo1.rate` = a wobble that speeds up); free LFOs: macros, mod_wheel, aftertouch, slide only (a *Speed* knob) |
| `amp.level` | dB (tremolo: lfo, -3..-6) |
| `amp.pan` | pan units (auto-pan) |
| `fxN.mix` | mix units, any effect but eq (all `fxN` targets: **macros and free-running LFOs** only, `via` a macro; LFO moves update every 64 samples) |
| `fxN.drive` | dB (distortion) |
| `fxN.output` | dB (distortion output level: pair with drive so a *Grit* knob doesn't get louder) |
| `fxN.feedback` | feedback units (delay, phaser, flanger) |
| `fxN.decay` | seconds (reverb) |
| `fxN.shimmer` | shimmer amount 0..1 (reverb) |
| `fxN.width` | stereo width (widener, 0..2) |
| `fxN.threshold` | dB (compressor: a *Squash* knob; pair with `fxN.mix` or makeup for level) |

Effects with motion (free LFOs, `retrigger` false; synced ones lock to the song): synced sine → `fxN.feedback`
±0.3 on a delay = echoes that swell and fade each bar; square 1/8 → delay or reverb `mix` = gated sends (dub
throws); slow triangle → `fxN.decay` ±2 s = a space that breathes; sine → `fxN.drive` +8..12 with `fxN.output`
-4..-6 = grit that pulses without jumping in level; slow sine → widener `width` ±0.6 = a mix that opens and closes.
Sidechain-style pumping is a synced 1/4 saw LFO on `amp.level` (6-10 dB; render and check the dip lands on the beat), not an effect.

Several mods on one target add up. `"quantize": true` rounds a route's contribution to whole units: an
S&H LFO → `oscN.pitch` 12 quantized = random semitone steps; a macro → pitch 12 quantized = an octave/transpose knob
in semitone steps. An envelope with amount 4 on cutoff opens the filter by 4 octaves at its peak.
`via` (optional): a second source that scales the route, amount × source × via. LFO → pitch via `mod_wheel` =
vibrato depth on the wheel; LFO → cutoff via `macro2` = a *Movement* knob for the LFO's depth; LFO → level via
`env1` = tremolo that fades with an envelope. Effect targets need macro `source` and (if any) macro `via`.
Effect targets are clamped to the effect's range (mix 0..1, drive 0..48 dB, output -24..12 dB, feedback 0..0.95,
decay 0.2..30 s).

### Macros (knobs for the user)
Up to 4 `macros`, each `{"name": "Space", "value": 0.4}`: a knob in the plugin, labelled with `name` (max 16
characters), starting at `value` (0..1) when the preset loads. Wire each with ordinary `modulation` routes from
`macroN`, as many as it needs; the knob adds `amount × position` to each target. Offline renders use `value`.

Give **every preset you send to the plugin 2-4 macros**: they let the user shape the sound without asking you,
and automate it in their DAW. Good macros:
- Are named for what the user hears, in their words: *Brightness*, *Space*, *Grit*, *Movement*, *Wobble*,
  *Air*, *Body*, *Bite*. Not parameter names ("Cutoff").
- Move several parameters together so the whole range sounds good: *Space* = reverb mix +0.4 and decay +6 s;
  *Brightness* = cutoff +2 oct and a little resonance; *Grit* = drive +18 dB and distortion mix +0.5;
  *Movement* = LFO-driven depth via a second route (e.g. macro → `osc1.position` alongside the LFO).
- Start where the designed sound is (`value` 0.3-0.6 usually), so the knob goes both ways from there; set the
  base parameters so that `value` reproduces exactly the sound you rendered.
- Stay musical at both ends. `render` / `render_batch` check this for you: `knob_check` lists each knob at 0
  and at 1 against the designed sound (loudness change, brightness, peak). Fix every line flagged with `<<`:
  e.g. a *Grit* knob that gets 8 dB louder needs a compensating macro → `fxN.output` route (negative dB). Not
  `amp.level`: that acts before the effects, so it just feeds the distortion less and gets squashed back up.
When the user asks for "Space at 80%", set that macro's `value` to 0.8 (and re-render) rather than rewiring it.
`get_instance` shows the loaded preset's knobs: `macros: [{name, value, preset_value}]`, where `value` is where the
user has the knob now. "Variations of this, with the knobs where I have them": copy those `value`s into the
patch's `macros` before varying it. Saving from the test bin (💾) keeps the user's knob positions, and the 💾 on the
loaded library preset writes them in as its new starting positions.
The plugin's knobs are host parameters "Macro 1".."Macro 4" (automation lanes keep those generic names).
CLAP hosts with polyphonic modulation (Bitwig) can move a macro per note (e.g. a per-note random or envelope on
*Brightness*); every route from that macro follows, per voice (effects stay on the shared knob).

### Performance controls (mod wheel, aftertouch, pitch bend, MPE)
The player's mod wheel and aftertouch (key pressure) are sources `mod_wheel` and `aftertouch`, 0..1, at rest at 0.
Wire them to what a player reaches for while playing, so the preset feels alive live. Use `via` to make them
scale another modulation instead of adding to a target:
- Leads: vibrato on the wheel: `{"source": "lfo1", "target": "pitch", "amount": 0.3, "via": "mod_wheel"}` with a
  ~4.5 Hz sine LFO (no vibrato at rest, full at the top); `aftertouch` → `filter1.cutoff` +1 oct for swells.
- Pads: `mod_wheel` → `filter1.cutoff` +1.5 oct or a wavetable `position`; `aftertouch` → `amp.level` +3 dB.
- Basses: `mod_wheel` → `filter1.cutoff` +1-2 oct, or LFO → cutoff via `mod_wheel` (wobble on the wheel).
`render(..., controllers={"mod_wheel": 1})` renders with the wheel up; `knob_check` covers routed wheel/aftertouch.

**MPE** (expressive controllers: Seaboard, LinnStrument, Osmose, Continuum; and per-note expression from MIDI 2.0
and CLAP/VST3 hosts). Each finger controls its own note: **pressure** (`aftertouch`, per note), **slide** (`slide`,
moving the finger along the key: MPE's CC74, the host's "brightness" expression) and **pitch bend** (per note,
`voice.mpe_bend_range` semitones, default 48: glides and per-finger vibrato with no routing). The plugin follows
them on its own; for sound design, route `aftertouch` and `slide` per sound. The sources are 0 at rest, so wire them
to add (an MPE player starts every note at 0 pressure). Good habits:
- `aftertouch` → `amp.level` (+6-12 dB: swell into notes; set the amp envelope's sustain lower so the swell has room)
  and → `filter1.cutoff` (+1-2 oct); on friction bows and blown tubes, → `oscN.hardness` (bow / breath pressure): the finger plays the bow.
- `slide` → `filter1.cutoff` (+2-3 oct), a wavetable `position`, or a second oscillator's `level`: the timbre axis.
- Vibrato needs no LFO on an MPE controller: the finger's wobble is the per-note bend.
Ordinary keyboards: `aftertouch` is channel pressure (all notes) or polyphonic aftertouch (per key); `slide` is CC74.
Hosts' per-note volume and pan expressions scale and pan the note directly.
**Release velocity**: `release_velocity` arrives at key-up. Route it to an envelope's `release` (octaves, read at
key-up: `{"source": "release_velocity", "target": "amp_env.release", "amount": -1.5}` = lift fast for a short
release, slowly for a long one) or to anything that should change after key-up (a release filter fall). It can't
change attack/decay times. Offline: `"release_vel": 0..1` per note (0.5 = normal). Pianos, plucks and pads benefit.

Hear it offline: give notes curves, `[[seconds from the note's start, value], ...]` (linear between points):
`{"note": "C4", "dur": 2, "pressure": [[0, 0], [0.6, 1], [2, 0.3]], "slide": [[0, 0.2], [1.5, 0.8]],
"bend": [[0, 0], [1, 0], [1.4, 2]]}` (bend in semitones). Curves follow the note's voice in mono/legato; the
arpeggiator ignores them. `controllers={"slide": 0.5}` holds slide still for the whole keyboard.

### Effects (in list order)
- `eq`: low_cut_hz (20 = off), high_cut_hz (20000 = off), low_shelf_db @200 Hz, high_shelf_db @5 kHz.
- `distortion`: mode soft | hard | fold | bitcrush; drive_db; bits (bitcrush); mix; output_db.
- `chorus`: rate_hz 0.4, depth_ms 3, delay_ms 12, voices 1-4, mix 0.4. Width and shimmer.
- `delay`: time_s or `sync` (e.g. `"1/8d"`, overrides time_s), feedback 0..0.95, ping_pong, tone_hz (darker repeats when lower), mix.
- `reverb`: decay_s (RT60), size 0..1, predelay_ms, damping_hz, width, mix.
  - `shimmer` 0..1 (0) + `shimmer_semitones` -24..24 (12): a pitch shifter inside the reverb's feedback, so the
    tail climbs by that interval each time round: a glassy halo over held chords. Ear-tested on a soft pad with a
    6 s reverb: 0.3 = a faint sparkle, 0.6 = a clear halo, 0.9 = a long rising wash; all three are useful. 12 =
    octaves (classic), 7 / 19 = fifths, -12 = a darkening fall. Stable at any decay and size (the feedback is
    scaled to the reverb's loss per pass). Target `fxN.shimmer` (macros, free LFOs): a *Halo* knob.
- `phaser`: rate_hz 0.3 or `sync` (one sweep per note length), stages 2/4/6/8/12 (6), center_hz 700, depth 0..1
  (1 = ±2 octaves), feedback -0.9..0.9 (0.4; higher = ringing, vocal notches), mix 0.5 (1 = deepest). Slow (0.1-0.3 Hz)
  on pads and strings; 4+ Hz synced on chords = a pulsing swirl.
- `flanger`: rate_hz 0.2 or `sync`, delay_ms 0.5-10 (2), depth_ms (1.5), feedback -0.95..0.95 (0.5; the jet sound
  is 0.6-0.9, negative = hollower), mix 0.5. Strongest on bright, noisy, sustained sounds.
- `compressor`: mode compressor | limiter, threshold_db (-18), ratio (4), attack_ms (10), release_ms (150),
  knee_db (6), makeup_db, mix (1; 0.5 = parallel compression). Evens out velocity and decays; attack 20-50 ms keeps a
  pluck's snap; a long release + low threshold on a pad = pumping. A `limiter` last in the chain (threshold -3..-1,
  attack 0.5 ms, knee 0) catches peaks from resonance and drive. Compression lowers the level: raise `makeup_db`.
  - `sidechain: true`: keyed from the plugin's sidechain input instead of the synth's own sound. The user routes a
    kick (or any track) to McpSynth's "Sidechain" input in the DAW; nothing connected = no compression. To hear it
    offline, render with `controllers: {"sidechain_kick": "1/4"}` (a ghost kick on that grid from bar 1, mixed in
    at -6 dB; `"kick_audible": false` leaves it out). Ear-tested on a wide saw pad at 120 bpm: **duck** = threshold
    -28, ratio 4, attack 3 ms, release 150 ms (the everyday dip); **pump** = threshold -40, ratio 20, attack 1 ms,
    release 300 ms (extreme breathing, for drops). Release sets the groove: 1/8 of a beat feels tight, close to the
    beat length breathes. Tell the user to route the kick: a preset can't do it for them.
- `widener`: width 0..2 (1.5; 0 = mono, 1 = unchanged), mono_below_hz (0 = off; 120-200 keeps the bass centered).
  Only widens what's already stereo (unison spread, chorus, ping-pong, reverb): a single centered oscillator stays put.

## Previews
`chord` (Cadd9, 4 s) · `single` (C4, 2.5 s) · `low` (C2, 2 s) · `drone` (C2+G2, 8 s) ·
`melody` (8 notes, 0.4 s) · `bassline` (16 eighths @120 bpm) · `slides` (16ths @120 bpm with overlapping notes and
accents: use for mono/legato/glide basses) · `plucks` (staccato arpeggio).
Or pass explicit `notes`. `render(..., tempo_bpm=…)` sets the tempo for synced LFOs/delays (default 120; previews are written at 120).
Drums: render with your own `notes`, e.g. four hits `[{"note": "C2", "start": 0, "dur": 0.1, "vel": 1}, …]`.

## Reading the analysis
- `loudness_lufs`: aim for about -16 for previews. `level_hint_db` says how far to move `master.level_db`;
  it is capped so peaks stay below -1 dBFS (short percussive sounds measure quiet in LUFS but peak high).
- `peak_dbfs` > 0 or `clipped_samples` > 0: lower master.level_db.
- `brightness_ratio`: spectral centroid divided by the (geometric mean) pitch played, so it doesn't depend on register.
  Calibration: sine ≈ 1.0, saw through a 500 Hz lowpass ≈ 1.2, through 1.5 kHz ≈ 1.7, raw square ≈ 2.4,
  raw saw ≈ 3.2, FM index 6 ≈ 3.8. Descriptor: <1.1 pure/very dark, <1.35 dark, <2.2 warm, <4.5 bright.
  Below 1.0 means energy sits under the played pitch (e.g. a -12 st sub layer).
- `spectral_centroid_hz`: absolute brightness in Hz; useful to compare iterations of the same patch and preview.
- `centroid_over_time_hz`: 8 snapshots. A filter/timbre sweep shows up here.
- `band_energy_pct`: where the energy sits. Pads usually have most of it in bass/low_mid/mid; >35% above 4 kHz is often harsh.
- `attack_ms`: time to 90% of the first note's peak. `transient_db`: how much the start pokes out over the sustain.
- `brightness_movement` (CV of centroid) and `level_movement_db`: how much the sound evolves.
- `tail_s`: time after the last note-off until -60 dB.
- `stereo_correlation`: 1 = mono, 0.3-0.7 = wide, <0 = phase problems.
- `noisiness`: spectral_flatness × (1 − periodicity): noise is flat AND non-repeating. Pads, keys, 808s, kicks < 0.01;
  distorted/acid basses 0.02-0.06; hats and noise textures 0.08-0.1; snare ~0.5. Descriptor: >0.07 noisy, >0.02 breathy/gritty.
  `spectral_flatness` (in the occupied band) and `periodicity` (median over 40 ms frames, ~1 = repeating waveform) are reported separately.
  `brightness_ratio` is only reported for pitched (non-noisy) sounds.
- `descriptors`: plain-language summary. Check them against your intent.

**In the spectrogram:** horizontal lines are partials (evenly spaced = harmonic; irregular = inharmonic/bell).
A bright top that fades = decaying brightness (good for plucks/bells). Fuzzy vertical smear = noise/transient.
The top panel shows level per channel; L and R lines that differ a lot = wide stereo.

## Recipes (starting points, not answers)
- **Arp pluck / trance arp**: va saw (unison 2, 8 cents), lowpass 24 dB 1-2 kHz with env1 (D 0.15, S 0) → cutoff +2 oct;
  amp D 0.2 S 0.1; arp up 1/16, octaves 2, gate 0.5; delay 1/8d; reverb 2 s. note_random → cutoff 0.3 oct = human.
- **House chord stab**: va saw ×2 (unison 3), `voice.chord` [0, 3, 7, 10] (minor 7th), lowpass 2 kHz, amp D 0.25
  S 0; one key = the chord. Arp mode chord at 1/8, gate 0.3 = a pumping stab rhythm.
- **Warm analog pad**: 2× va saw, unison 4-6 with 12-25 cents; lowpass 24 dB ~800-1500 Hz, res 0.1-0.3;
  amp A 0.8-2 s, R 2-4 s; slow sine LFO (0.1-0.3 Hz) → cutoff 0.5-1 oct; chorus; reverb 4-6 s, mix 0.3.
- **Ethereal choir**: wavetable formant, unison 3, 8 cents; smooth_random lfo (retrigger) → position 0.2-0.4;
  +12 st sine layer at -18 dB; lowpass ~3 kHz; long reverb, predelay 40 ms.
- **FM bell / glass**: fm mod_ratio 3.5 (or 1.41, 7), index 2-4, env1 (A 0, D 1.5, S 0) → index +4;
  amp A 1 ms, D 3-5 s, S 0, R 3 s; reverb. Add a second fm osc at +12/+19 st, low level, for shimmer.
- **Electric piano**: fm mod_ratio 1, index 1, env1 (D 0.6, S 0) → index +2.5; second fm ratio 14 tiny level for the tine "ping".
- **Sub/reese bass**: va saw unison 2-3 (10-20 cents) + va sine -12 st; lowpass 24 dB 300-600 Hz,
  env1 → cutoff +2 oct with short decay; slight soft distortion; little/no reverb. Keep it mono-ish (spread ≤0.3).
- **Pluck**: va saw or square; lowpass 24 dB 400 Hz, env1 (A 1 ms, D 0.15-0.3, S 0) → cutoff +4-5 oct;
  amp D 0.4-0.8, S 0; ping-pong delay + reverb.
- **Wind / ocean / breath**: noise pink/white; bandpass 12 dB res 0.4-0.7; smooth_random lfo 0.1-0.3 Hz → cutoff ±1.5 oct;
  amp A 2 s; wide reverb.
- **Drone**: 2-3 oscillators at 0, +7, +12/-12 st; very slow LFOs (0.02-0.1 Hz) on position/cutoff/level
  at different rates (non-multiples) so it never repeats; long reverb.
- **Sci-fi / unsettling**: inharmonic fm ratios (1.41, 2.76), mod_fixed_hz 20-200, slow pitch drift
  (smooth_random → pitch ±0.3), bandpass sweeps, ring-like `digital` table at low level.

- **Acid line**: `voice` legato + glide_s 0.06-0.1; va saw (or square); lowpass 24 dB 250-400 Hz, res 0.75-0.9, drive 6;
  env1 (D 0.15-0.25, S 0) → cutoff +3-4 oct; velocity → cutoff +1 oct (accents); soft distortion. Preview `slides`.
- **808 with slides**: va sine, `voice` legato + glide 0.08; env1 (D 0.05) → pitch +12 for the punch; amp D 1-2 s, S 0.3-0.5;
  soft distortion so it's audible on small speakers.
- **Wobble bass**: lfo with `sync` "1/8" or "1/16" (retrigger) → filter cutoff +1.5-2 oct and/or FM index; resonance 0.5;
  fold distortion. Sync makes it follow the song tempo.
- **Sync lead**: osc1 va saw (the pitch you hear, `audible` false or -12 dB under), osc2 va saw +7..+12 st with
  `sync_to: 1`; env1 (A 0, D 0.3-0.6, S 0.2) → osc2.pitch +12..+19, or a macro *Tear* → osc2.pitch +24; lowpass
  ~4 kHz, mono/legato with a little glide; delay. The pitch sweep IS the sound: don't leave osc2's pitch still.
- **Ring bells / robot**: osc1 va sine `audible` false at `semitones` 15.9 (a non-integer interval), osc2 va sine or
  triangle `ring_with: 1`; amp D 2 s, S 0; reverb. Vocal robot: osc2 = wavetable formant, osc1 at +7 st.
- **FM growl bass**: fm index 0.5, `feedback` 0.3, env1 (D 0.2, S 0.3) → osc1.feedback +0.4 and → index +2; a sine
  sub -12 st; lowpass 800 Hz; soft distortion.
- **Kick**: va sine, `fixed_hz` 50-60 (so every key gives the same kick), env1 (A 0, D 0.04-0.08) → pitch +24-36;
  amp D 0.3-0.5, S 0; soft clip. velocity_sensitivity 0 for a drum machine feel.
- **Snare**: triangle `fixed_hz` 180-200 with `amp_env` D 0.06-0.1 S 0, plus white noise; highpass 200-300 Hz on the
  whole voice; env (D 0.02) → pitch +5-7 for the snap; amp D 0.2-0.3, S 0; a little small reverb.
- **Physical: what we learned by ear.** A physical model is the instrument's core; the rest of the instrument
  (body, room, the player's attack) still comes from the patch:
  - **Nylon guitar**: string, pluck, decay 3, brightness 0.6, position 0.15, hardness 0.3, body guitar (mix 0.8);
    amp S 0, D 8, R 2.5. Sounds right around C3-E4. Without a body (or with brightness ≤0.2 and a long ring) it
    reads as a kalimba.
  - **Koto / steel**: string, pluck, decay 5, brightness 0.8, position 0.14, hardness 0.85, body zither (mix 0.8);
    a light reverb only: delays turn the tail into a train of quiet re-plucks.
  - **Violin** (the real bow): string, friction, decay 10, brightness 0.8, position 0.07, hardness 0.7, body violin
    (mix 0.65; more string = a fuller low end); amp A 0.05, S 0.9, R 0.4; vibrato lfo 4.8 Hz fade_in 0.5 s
    retrigger → pitch 0.15; reverb 2.5 s. NO lowpass (it makes it warm and fuzzy). Play it from C5 up.
  - **Bowed string** (the soft noise bow): string, bow, decay ~10 (long rings are smooth; short ones grainy), hardness 0.2, position
    0.12, body violin with mix 0.6 (fuller than 0.8: more of the string's fundamental); the bow's BITE: amp A ~0.12 and env1 (A 5 ms, D 0.3, S 0) → osc.brightness +0.35, plus a short pink noise
    layer (amp_env D 0.12, S 0, -24 dB) for the scratch; delayed vibrato (lfo 4.8 Hz, fade_in 0.5 s, retrigger);
    lowpass 4 kHz. A plain slow attack sounds like a synth swell, not a bow.
  - **Clarinet**: tube, reed, brightness 0.3 (warm and hollow; brighter = buzzy, square-wave-like), position
    0.5, hardness 0.5, breath_noise 0.2; amp A 0.03, R 0.15; delayed vibrato (5 Hz, fade_in 0.4 s) → pitch 0.06.
    Best D3-C6.
  - **Flute**: tube, jet, brightness 0.3, position 0.5, hardness 0.5, breath_noise 0.4; amp A 0.05, R 0.2;
    vibrato 5 Hz → pitch 0.1; reverb 2.2 s. Best C4-C7.
  - **Trumpet**: tube, lips, brightness 0.6, position 0 (soft buzz) .. 0.5, hardness 0.8; amp A 0.02, R 0.12;
    light vibrato (5.5 Hz, 0.05); a short reverb. Best E3-C6.
  - **Marimba**: modal marimba, strike, decay 1.8, hardness 0.3, position 0.25 (a soft mallet + a long fundamental
    = the resonator-tube warmth); amp D 3, R 1.
  - **Bells**: modal bell, strike, decay 6, brightness 0.95 (every mode rings), hardness 0.85; level_db ~ -9 (eight
    loud modes); long reverb. **Glass harmonica**: modal glass, bow, decay 3, hardness 0.3; amp A 0.4.
  - **Hand drum**: modal membrane, strike, position 0.5 (centre), hardness 0.4, decay 0.8; amp D 1.5. Low drums
    peak hot for their loudness: check `peak_dbfs`.
  - **Piano: exciter `hammer`** (string only): a felt hammer flies at the string and bounces off; the felt
    stiffens as it's squeezed, so hardness (= hammer speed; route velocity → hardness, amount 1, base 0) gives
    shorter contact and a brighter tone. `strings` 1-3 per key (`string_detune_cents` 1-2 tuned, 5+ honky-tonk),
    coupled at the bridge: 3 strings = the piano's fast first decay, then a long, shimmering aftersound (decay_s
    ~14-20 for it). `thump` (0..1, 0.5 = a grand) lets the hammer ring the soundboard's own modes: the weight under
    the strike. A piano's width comes from a twin: copy the string (and its routes) to a second oscillator struck
    elsewhere (position 0.12 vs ~0.19), pan the two hard left and right, each -3 dB (the Matched Salamander Piano). The hammer's constants were fitted to recorded grand-piano notes (tools/fit), then picked
    by ear against the recording ("very close"). Fitted settings: stiffness 0.52, position 0.145, strings 3,
    detune 2.35, decay 19.8, brightness 1, hardness 0.07 + velocity 0.37 + key -0.08, soundboard body_mix 0.97,
    amp attack 0.001 / release 0.25 (the damper). Ear-tested and rejected: an added knock (harsh), the soundboard
    modes the fit can add (less full), harder or softer felt (B stayed best). Library preset: Grand Piano.
  - Compare variants at matched loudness (A/B/C on brightness, hardness, decay): those three ARE the instrument.
- **Hi-hat**: white noise + fm (mod_ratio 7.13, index 8, `fixed_hz` ~ 3000-6000 for metal); highpass 24 dB 7-9 kHz;
  amp D 0.04-0.08 (closed) / 0.3-0.6 (open), S 0. Hats measure quiet in LUFS: judge by peak and level_hint.

## Pitfalls
- Levels add up: 4 chord notes × 3 oscillators × unison gets loud. Watch `peak_dbfs`; use `level_hint_db`.
- `drive_db` and high resonance raise loudness and harshness.
- Unison detune above ~40 cents sounds out of tune unless that's the point.
- Lots of reverb on a dark pad = mud. Add an `eq` low_cut 80-150 Hz before or after the reverb.
- FM index > 8 or the `digital` table → harsh highs. Check presence/air %. Same for feedback > 0.85, cross FM from
  a saw, and ring mod of two bright waves (use a sine on one side).
- Short notes (plucks preview) never reach the sustain of slow-attack patches: they will be quiet. That's expected.
- Same patch + same seed = identical audio. Change `seed` for a different random variant.
