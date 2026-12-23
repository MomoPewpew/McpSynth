# Diagnosis scripts: rebuild and transplant

These are the experiment scripts behind milestone 43 in docs/PLUGIN_PLAN.md, which found what made the Matched
Salamander Piano sound synthetic. They are kept as they ran, not as a library. Each one execs the part of the
previous script above its variant table, so they form a chain.

Run them from the repo root with `.venv/bin/python tools/diagnose/<name>.py`. Each takes several minutes and
writes WAVs to renders/diagnose, one note sequence per variant. Compare the variants with `ab_test`, blind and
at matched loudness, with the real one as the reference.

They read two presets from ~/.mcpsynth/library: matched/matched-salamander-piano.json (the synth) and
sampled/salamander-grand.json (the real piano, imported with `import_sfz`). For another instrument, change those
two paths and NOTES.

| Script | What it does |
| --- | --- |
| measure.py | Loads the presets. `note()` renders one note. `bands()` gives the band levels over time. |
| rebuild.py | Splits a note into spectral peaks (each heterodyned, 6 Hz lowpass), groups them into partials by a harmonic walk, sums them back, and smooths away one feature at a time. |
| rebuild2.py | The rebuild's partials-only and smoothed-envelope variants, refined. |
| transplant.py | `analyse()` (partials, the peaks between them, onset) and `swap()`: one note's partials with another's envelope shapes. |
| transplant2-4.py | The real partial levels on the synth, and the reverse; the levels' smooth trend only; a neighbour note's pattern; a random pattern. |
| depth.py | The excited synth with the real peaks between partials, or the real envelope shapes. |
| depth2.py | The real partials in mono; the synth with the real stereo image (`stereo_like`) or the real frequencies (`retune`). |
| commuted.py | The real notes minus their partials (body, knock) mixed under the synth. |
| abel.py | High-order allpass cascades for the bass's dispersion (tied the engine's stages). |
| envplot.py | Plots one note's partial envelopes, real against synth. |

The violin's scripts (milestone 44) need the VSCO-2-CE solo violin samples; set DIR in violin.py. They write to
renders/diagnose/violin.

| Script | What it does |
| --- | --- |
| violin.py | Loads the notes, tracks the pitch, splits a note into harmonics that follow the vibrato; swaps one ingredient at a time. |
| violin_body.py | Tests whether one fixed body curve explains the harmonics' levels (it doesn't). |
| violin_hybrids.py, violin_levels.py | The real levels on the synth: exact, a neighbour's, the smooth trend, a tilt, one shared EQ. |
| violin_noise.py, violin_fuzz.py | The rosin noise, and each harmonic's fast wobble, swapped both ways. |
| violin_engine.py, violin_tables.py, violin_gap.py | Why the engine's version trailed the offline one: the fit weights, the notes' balance, the rosin noise. |
| violin_body_swings.py | Milestone 49: are the harmonics' loudness swings (vibrato sweeping them over resonances) what the synth lacks? |

For held notes of any instrument, start here:

| Script | What it does |
| --- | --- |
| ingredients.py | Takes a JSON config (recordings, keys, velocities, a patch), splits every note into harmonics, noise, pitch and onset, and swaps one at a time with the synth's. Prints the differences and the match score's prediction. The work is in mcpsynth/swaps.py; the MCP tool `swap_round` does the same from a store instrument and opens the blind round. |
| melody.py | A blind melody round: patches against the recorded samples (an SFZ) playing the same notes. Do this early. Patches named in "wet" keep their reverb. |
| melody_swaps.py | The same melody with each note split into harmonics and noise and the halves swapped between the recording and a patch (the noise can also be none, or noise shaped like the recording's). Tells which half spoils a melody. |
| trumpet_curves.py, trumpet_attack.py, trumpet_engine.py | The trumpet's next three rounds (milestone 47): which tone curve, which part of the onset, and the engine's own version. They need the VSCO-2-CE trumpet and renders/diagnose/trumpet/config.json. |

The method: if the rebuild of the reference from all its peaks sounds like the reference, every hybrid built
from those parts is a fair test. An ingredient that changes the rank when you swap it is a cause. One that
doesn't can be ruled out, however plausible it looks on paper.
