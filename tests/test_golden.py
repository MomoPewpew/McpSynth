"""Golden tests: the Rust real-time engine must reproduce the Python reference renderer.

Requires `cargo build --release -p mcpsynth-core` in rust/ (skipped otherwise). Patches use fixed phases
(random_phase false) and no noise, since those are random by design and differ between engines. Modulation
randomness (note_random, random LFO shapes) is shared bit-for-bit (mcpsynth/rand.py), so it is tested.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from mcpsynth import engine, tables
from mcpsynth.notes import resolve_notes
from mcpsynth.schema import Controllers, Patch

BIN = Path(__file__).resolve().parent.parent / "rust" / "target" / "release" / "mcpsynth-render"
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="build rust/ first: cargo build --release -p mcpsynth-core")

FP = {"random_phase": False}
# an "imported" table: three frames from a waveshaped sine, encoded as import_wavetable does
_t = np.arange(2048) / 2048
_IMPORTED = tables.encode_cycles([np.tanh(d * np.sin(2 * np.pi * _t)) + 0.3 * np.sin(6 * np.pi * _t + d)
                                  for d in (1, 3, 9)])


def _make_samples() -> dict:
    """Synthetic samples in a private sample store (both engines read MCPSYNTH_SAMPLE_DIR): stereo 24-bit at
    44.1 kHz, mono 16-bit at 48 kHz, mono 24-bit at an off-standard 47 kHz."""
    import tempfile
    from mcpsynth import samples
    d = Path(tempfile.mkdtemp(prefix="mcpsynth-golden-samples-"))
    os.environ["MCPSYNTH_SAMPLE_DIR"] = str(d)

    def tone(sr, secs, f0, chans, decay):
        t = np.arange(int(sr * secs)) / sr
        x = sum(np.sin(2 * np.pi * f0 * k * t + 0.3 * k) / k ** 1.3 for k in range(1, 12)) * np.exp(-decay * t) * 0.4
        return np.stack([x, np.roll(x, 7) * 0.9][:chans])
    out = {}
    for name, (sr, secs, f0, ch, dec, bits) in {"a": (44100, 1.5, 220.0, 2, 1.5, 24), "b": (48000, 0.8, 440.0, 1, 0.3, 16),
                                               "c": (47000, 1.0, 330.0, 1, 3.0, 24),
                                               # long enough to stream past its head in the plugin engine
                                               "long": (44100, 3.0, 196.0, 2, 0.4, 24)}.items():
        p = d / f"{name}.wav"
        p.write_bytes(samples.write_wav_bytes(tone(sr, secs, f0, ch, dec), sr, bits))
        out[name] = samples.import_file(p)[0]
    return out


SMP = _make_samples()

CASES = {
    "va_saw_unison": ({"oscillators": [{"type": "va", "wave": "saw", **FP, "unison": {"voices": 3, "detune_cents": 20, "spread": 0.7}}]}, "chord"),
    "va_square_tri": ({"oscillators": [{"type": "va", "wave": "square", **FP}, {"type": "va", "wave": "triangle", "semitones": 12, "level_db": -12, **FP}]}, "melody"),
    "va_pulse": ({"oscillators": [{"type": "va", "wave": "pulse", "pulse_width": 0.2, **FP}]}, "single"),
    "wt_formant": ({"oscillators": [{"type": "wavetable", "table": "formant", "position": 0.6, **FP}]}, "chord"),
    "wt_digital_sparse": ({"oscillators": [{"type": "wavetable", "table": "digital", "position": 0.3, **FP},
                                           {"type": "wavetable", "table": "sparse", "position": 0.7, "level_db": -10, **FP}]}, "single"),
    "fm_bell": ({"oscillators": [{"type": "fm", "mod_ratio": 3.5, "index": 2.5, "carrier_ratio": 1.0, **FP}],
                 "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 1.5, "sustain": 0, "release_s": 1.0}}}, "plucks"),
    "fixed_hz_amp_env": ({"oscillators": [{"type": "va", "wave": "triangle", "fixed_hz": 190, **FP,
                                           "amp_env": {"attack_s": 0.0005, "decay_s": 0.09, "sustain": 0, "release_s": 0.05}},
                                          {"type": "va", "wave": "sine", **FP}],
                          "envelopes": {"amp": {"attack_s": 0.002, "decay_s": 0.25, "sustain": 0.2, "release_s": 0.1}}}, "melody"),
    "env_vel_master": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                        "envelopes": {"amp": {"attack_s": 0.4, "decay_s": 0.6, "sustain": 0.5, "release_s": 0.8}},
                        "master": {"level_db": -3, "velocity_sensitivity": 0.9, "width": 1.6}}, "bassline"),

    # ---- milestone 2: filters, mod envelopes, LFOs, mod matrix, voice modes
    "filter_lp24_res_drive": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                               "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 800, "resonance": 0.6,
                                            "drive_db": 6, "key_track": 0.5}]}, "chord"),
    "filter_env_sweep": ({"oscillators": [{"type": "va", "wave": "saw", **FP, "unison": {"voices": 2, "detune_cents": 12}}],
                          "filters": [{"type": "lowpass", "slope_db": 12, "cutoff_hz": 300, "resonance": 0.35},
                                      {"type": "highpass", "slope_db": 12, "cutoff_hz": 80}],
                          "envelopes": {"amp": {"attack_s": 0.002, "decay_s": 0.5, "sustain": 0.3, "release_s": 0.3},
                                        "env1": {"attack_s": 0.001, "decay_s": 0.25, "sustain": 0.1, "release_s": 0.2}},
                          "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": 4},
                                         {"source": "velocity", "target": "filter2.cutoff", "amount": 1.5}]}, "plucks"),
    "filter_band_notch_lfo": ({"oscillators": [{"type": "wavetable", "table": "harmonic_sweep", "position": 0.8, **FP}],
                               "filters": [{"type": "bandpass", "slope_db": 24, "cutoff_hz": 900, "resonance": 0.4},
                                           {"type": "notch", "slope_db": 12, "cutoff_hz": 1800, "resonance": 0.2}],
                               "lfos": [{"shape": "sine", "rate_hz": 0.7, "phase": 0.25}],
                               "modulation": [{"source": "lfo1", "target": "filter1.cutoff", "amount": 1.5},
                                              {"source": "lfo1", "target": "filter2.resonance", "amount": 0.3}]}, "drone"),
    "lfo_shapes_fade": ({"oscillators": [{"type": "va", "wave": "saw", **FP}, {"type": "va", "wave": "square", "semitones": -12, **FP}],
                         "lfos": [{"shape": "triangle", "rate_hz": 5.5, "retrigger": True, "fade_in_s": 0.4},
                                  {"shape": "square", "rate_hz": 3, "phase": 0.1},
                                  {"shape": "saw", "sync": "1/4t"}],
                         "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.4},
                                        {"source": "lfo2", "target": "osc2.level", "amount": -9},
                                        {"source": "lfo3", "target": "amp.pan", "amount": 0.6},
                                        {"source": "key", "target": "amp.level", "amount": -3}]}, "chord"),
    "lfo_random_note_random": ({"oscillators": [{"type": "wavetable", "table": "formant", "position": 0.3, **FP},
                                                {"type": "va", "wave": "triangle", "semitones": 7, "level_db": -14, **FP}],
                                "filters": [{"type": "lowpass", "slope_db": 12, "cutoff_hz": 1500, "resonance": 0.2}],
                                "seed": 7,
                                "lfos": [{"shape": "sample_hold", "sync": "1/16"},
                                         {"shape": "smooth_random", "rate_hz": 2.5, "retrigger": True}],
                                "modulation": [{"source": "lfo1", "target": "filter1.cutoff", "amount": 1.2},
                                               {"source": "lfo2", "target": "osc1.position", "amount": 0.3},
                                               {"source": "note_random", "target": "osc2.pitch", "amount": 0.3},
                                               {"source": "note_random", "target": "osc1.pan", "amount": 0.5},
                                               {"source": "note_random2", "target": "osc1.level", "amount": 4},
                                               {"source": "note_random3", "target": "amp_env.decay", "amount": 0.5}]},
                               "melody"),
    "pwm_fm_index": ({"oscillators": [{"type": "va", "wave": "pulse", "pulse_width": 0.4, **FP},
                                      {"type": "fm", "mod_ratio": 2, "index": 0.5, "level_db": -9, **FP}],
                      "envelopes": {"env2": {"attack_s": 0.001, "decay_s": 0.4, "sustain": 0.2, "release_s": 0.3}},
                      "lfos": [{"shape": "sine", "rate_hz": 0.9}],
                      "modulation": [{"source": "lfo1", "target": "osc1.pulse_width", "amount": 0.3},
                                     {"source": "env2", "target": "osc2.index", "amount": 4},
                                     {"source": "velocity", "target": "amp.level", "amount": 6},
                                     {"source": "lfo1", "target": "osc2.pan", "amount": -0.8}]}, "plucks"),
    "mono_glide_always": ({"oscillators": [{"type": "va", "wave": "saw", **FP}, {"type": "va", "wave": "square", "semitones": -12, "level_db": -10, **FP}],
                           "voice": {"mode": "mono", "glide_s": 0.08, "glide_mode": "always"},
                           "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 400, "resonance": 0.5}],
                           "envelopes": {"amp": {"attack_s": 0.003, "decay_s": 0.2, "sustain": 0.6, "release_s": 0.08}},
                           "modulation": [{"source": "amp_env", "target": "filter1.cutoff", "amount": 2.5}]}, "bassline"),
    "legato_slides_acid": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                            "voice": {"mode": "legato", "glide_s": 0.06},
                            "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 250, "resonance": 0.75, "drive_db": 9}],
                            "envelopes": {"amp": {"attack_s": 0.002, "decay_s": 0.3, "sustain": 0.7, "release_s": 0.05},
                                          "env1": {"attack_s": 0.001, "decay_s": 0.18, "sustain": 0.0, "release_s": 0.1}},
                            "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": 3.5},
                                           {"source": "velocity", "target": "filter1.cutoff", "amount": 1.0}]}, "slides"),
    # held-note stack: release the top note -> back to the held one; long gap -> the voice dies and restarts
    "mono_stack_restart": ({"oscillators": [{"type": "wavetable", "table": "pwm", "position": 0.5, **FP}],
                            "voice": {"mode": "mono", "glide_s": 0.05},
                            "lfos": [{"shape": "smooth_random", "rate_hz": 4, "retrigger": True}],
                            "envelopes": {"amp": {"attack_s": 0.01, "decay_s": 0.3, "sustain": 0.5, "release_s": 0.1}},
                            "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 0.4},
                                           {"source": "note_random", "target": "pitch", "amount": 0.2}]},
                           [{"note": "C3", "start": 0.0, "dur": 1.5, "vel": 0.8}, {"note": "G3", "start": 0.4, "dur": 0.4, "vel": 0.6},
                            {"note": "Eb3", "start": 0.6, "dur": 0.5, "vel": 0.9}, {"note": "F2", "start": 2.2, "dur": 0.5, "vel": 0.7},
                            {"note": "F3", "start": 2.45, "dur": 0.3, "vel": 0.7}]),

    # ---- milestone 3: effects
    "fx_eq": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
               "fx": [{"type": "eq", "low_cut_hz": 150, "high_cut_hz": 4000, "low_shelf_db": 6, "high_shelf_db": -6}]}, "chord"),
    "fx_dist_soft": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                      "fx": [{"type": "distortion", "mode": "soft", "drive_db": 18, "mix": 0.7, "output_db": -6}]}, "bassline"),
    "fx_dist_hard_fold": ({"oscillators": [{"type": "va", "wave": "triangle", **FP}],
                           "fx": [{"type": "distortion", "mode": "hard", "drive_db": 12},
                                  {"type": "distortion", "mode": "fold", "drive_db": 6, "mix": 0.5}]}, "melody"),
    "fx_bitcrush": ({"oscillators": [{"type": "va", "wave": "sine", **FP}],
                     "fx": [{"type": "distortion", "mode": "bitcrush", "drive_db": 3, "bits": 5, "mix": 0.8}]}, "single"),
    "fx_chorus": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                   "fx": [{"type": "chorus", "rate_hz": 0.8, "depth_ms": 4, "delay_ms": 10, "voices": 3, "mix": 0.6}]}, "chord"),
    "fx_delay_pingpong_sync": ({"oscillators": [{"type": "va", "wave": "square", **FP}],
                                "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 0.15, "sustain": 0, "release_s": 0.1}},
                                "fx": [{"type": "delay", "sync": "1/8d", "feedback": 0.55, "tone_hz": 3000, "mix": 0.4}]}, "plucks"),
    "fx_delay_plain": ({"oscillators": [{"type": "fm", "mod_ratio": 2, "index": 1.5, **FP}],
                        "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 0.2, "sustain": 0, "release_s": 0.1}},
                        "fx": [{"type": "delay", "time_s": 0.3, "feedback": 0.3, "ping_pong": False, "mix": 0.5}]}, "plucks"),
    "fx_reverb": ({"oscillators": [{"type": "va", "wave": "triangle", **FP}],
                   "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 0.3, "sustain": 0, "release_s": 0.2}},
                   "fx": [{"type": "reverb", "decay_s": 2.5, "size": 0.6, "predelay_ms": 30, "damping_hz": 5000,
                           "width": 0.8, "mix": 0.4}]}, "plucks"),
    "fx_reverb_shimmer": ({"oscillators": [{"type": "va", "wave": "triangle", **FP}],
                           "envelopes": {"amp": {"attack_s": 0.01, "decay_s": 0.3, "sustain": 0.5, "release_s": 0.3}},
                           "fx": [{"type": "reverb", "decay_s": 5, "size": 0.8, "mix": 0.5, "shimmer": 0.8}]}, "chord"),
    "fx_reverb_shimmer_fifth_lfo": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                                     "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 0.3, "sustain": 0, "release_s": 0.2}},
                                     "lfos": [{"shape": "sine", "rate_hz": 0.7}],
                                     "modulation": [{"source": "lfo1", "target": "fx1.shimmer", "amount": 0.4},
                                                    {"source": "lfo1", "target": "fx1.decay", "amount": 2}],
                                     "fx": [{"type": "reverb", "decay_s": 4, "size": 0.3, "mix": 0.6, "shimmer": 0.4,
                                             "shimmer_semitones": 7}]}, "plucks"),
    "fx_sidechain_pump": ({"oscillators": [{"type": "va", "wave": "saw", **FP, "unison": {"voices": 3, "detune_cents": 10}}],
                           "filters": [{"type": "lowpass", "cutoff_hz": 2000}],
                           "envelopes": {"amp": {"attack_s": 0.05, "sustain": 1, "release_s": 0.4}},
                           "fx": [{"type": "compressor", "sidechain": True, "threshold_db": -30, "ratio": 8,
                                   "attack_ms": 2, "release_ms": 180}]}, "chord", {"sidechain_kick": "1/4"}),
    "fx_sidechain_silent_kick_chain": ({"oscillators": [{"type": "wavetable", "table": "formant", **FP}],
                                        "envelopes": {"amp": {"attack_s": 0.2, "sustain": 0.8, "release_s": 0.5}},
                                        "lfos": [{"shape": "sine", "rate_hz": 0.5}],
                                        "modulation": [{"source": "lfo1", "target": "fx1.threshold", "amount": 6}],
                                        "fx": [{"type": "compressor", "sidechain": True, "threshold_db": -24,
                                                "ratio": 20, "knee_db": 0, "attack_ms": 0.5, "release_ms": 90, "mix": 0.8},
                                               {"type": "reverb", "decay_s": 2, "mix": 0.2},
                                               {"type": "compressor", "mode": "limiter", "threshold_db": -6}]},
                                       "melody", {"sidechain_kick": "1/8d", "kick_audible": False}),
    "wavetable_custom_harmonics_morph": ({"oscillators": [{"type": "wavetable", "table": "organ_to_bell", "position": 0.2, **FP,
                                                           "unison": {"voices": 2, "detune_cents": 8}}],
                                          "wavetables": [{"name": "organ_to_bell",
                                                          "harmonics": [[1, 0.5, 0.33, 0.25], [1, 0, 0.6, 0, 0, 0.4],
                                                                        [0.3, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0.7]]}],
                                          "lfos": [{"shape": "triangle", "rate_hz": 0.8}],
                                          "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 0.4}]},
                                         "melody"),
    "wavetable_custom_imported": ({"oscillators": [{"type": "wavetable", "table": "growl", "position": 0.5, **FP},
                                                   {"type": "granular", "table": "growl", "density_hz": 30, "level_db": -6}],
                                   "wavetables": [{"name": "growl", "data": _IMPORTED}],
                                   "envelopes": {"amp": {"attack_s": 0.02, "sustain": 0.8, "release_s": 0.3}}}, "chord"),
    "phys_hammer_velocity": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 3,
                                                "position": 0.12, "hardness": 0.1}],
                              "modulation": [{"source": "velocity", "target": "osc1.hardness", "amount": 0.9}]}, "melody"),
    # stiffness read at key-down: key tracking on a hammer, velocity and a retriggered mono string on a pluck
    "phys_stiffness_key_hammer": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer",
                                                    "decay_s": 4, "stiffness": 0.3, "position": 0.12, "strings": 2}],
                                   "modulation": [{"source": "key", "target": "osc1.stiffness", "amount": 0.25},
                                                  {"source": "lfo1", "target": "osc1.stiffness", "amount": 0.5}],
                                   "lfos": [{"shape": "sine", "rate_hz": 3}]}, "chord"),
    "phys_stiffness_mono_pluck": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "pluck",
                                                    "decay_s": 2, "stiffness": 0.2}],
                                   "voice": {"mode": "mono"},
                                   "modulation": [{"source": "velocity", "target": "osc1.stiffness", "amount": 0.7},
                                                  {"source": "key", "target": "osc1.stiffness", "amount": -0.2}]},
                                  "melody"),
    # route curves: the source reshaped by points (flat beyond the ends) before amount, via and quantize
    "curves_key_velocity_lfo": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                                 "filters": [{"type": "lowpass", "cutoff_hz": 900, "resonance": 0.2}],
                                 "lfos": [{"shape": "triangle", "rate_hz": 3}],
                                 "macros": [{"name": "Depth", "value": 0.7}],
                                 "modulation": [
                                     {"source": "key", "target": "filter1.cutoff", "amount": 1,
                                      "curve": [[-2, 1.5], [-0.5, 0], [1, 0.3], [2.5, 2]]},
                                     {"source": "velocity", "target": "amp.level", "amount": 12,
                                      "curve": [[0, -1], [0.6, -0.2], [1, 0]]},
                                     {"source": "lfo1", "target": "pitch", "amount": 2, "via": "macro1",
                                      "quantize": True, "curve": [[-1, -1], [0, 0], [0.5, 0], [1, 1]]}]},
                                "melody"),
    "curves_key_stiffness": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer",
                                               "decay_s": 4, "stiffness": 0.3, "position": 0.12}],
                              "modulation": [{"source": "key", "target": "osc1.stiffness", "amount": 1,
                                              "curve": [[-3, 0.3], [-1, -0.1], [2, 0.4]]}]}, "chord"),
    "phys_hammer_thump": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 8,
                                             "stiffness": 0.45, "position": 0.14, "hardness": 0.5, "strings": 2,
                                             "string_detune_cents": 1.5, "thump": 0.6}]}, "chord"),
    "curves_key_string_detune": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer",
                                                   "decay_s": 6, "stiffness": 0.4, "position": 0.12, "strings": 3,
                                                   "string_detune_cents": 2.4}],
                                  "modulation": [{"source": "key", "target": "osc1.detune", "amount": 1,
                                                  "curve": [[-2, -1.6], [0, 0], [2, 3.0]]}]}, "chord"),
    # the stiffness stages split at the hammer (bridge side beta's share), wide-ranging positions
    "phys_hammer_position_split": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 6,
                                                      "stiffness": 0.7, "position": 0.3, "strings": 2},
                                                     {"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 6,
                                                      "stiffness": 0.4, "position": 0.06}]}, "chord"),
    # commuted excitation: two table keys blended between, the nearest beyond; with stiffness and thump
    "phys_hammer_excitation": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 6,
                                                  "stiffness": 0.5, "position": 0.12, "strings": 3, "thump": 0.5,
                                                  "excitation": [{"key": 48, "points": [[1, -12], [2, 0], [3, -4], [8, -30], [9.5, -8]]},
                                                                 {"key": 64, "points": [[1, 3], [4, -6], [20, -20]]}]}]}, "chord"),
    "phys_hammer_three_strings": ({"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 10,
                                                     "stiffness": 0.5, "position": 0.12, "hardness": 0.6, "strings": 3,
                                                     "string_detune_cents": 1.5, "body": "soundboard", "body_mix": 0.5}],
                                   "lfos": [{"shape": "sine", "rate_hz": 4}],
                                   "modulation": [{"source": "lfo1", "target": "osc1.pitch", "amount": 0.1}]}, "chord"),
    "fx_chain_pad": ({"oscillators": [{"type": "wavetable", "table": "formant", "position": 0.4, **FP,
                                       "unison": {"voices": 3, "detune_cents": 14, "spread": 0.6}}],
                      "filters": [{"type": "lowpass", "slope_db": 12, "cutoff_hz": 2500}],
                      "envelopes": {"amp": {"attack_s": 0.6, "decay_s": 1.0, "sustain": 0.8, "release_s": 1.5}},
                      "lfos": [{"shape": "sine", "rate_hz": 0.2}],
                      "modulation": [{"source": "lfo1", "target": "filter1.cutoff", "amount": 0.8}],
                      "fx": [{"type": "eq", "low_cut_hz": 80},
                             {"type": "chorus", "voices": 2, "mix": 0.4},
                             {"type": "delay", "sync": "1/4", "feedback": 0.35, "mix": 0.2},
                             {"type": "reverb", "decay_s": 6, "size": 0.9, "predelay_ms": 45, "mix": 0.5}]}, "chord"),

    # ---- macros: knob positions as modulation sources, on voice targets and effect parameters
    "macros_voice": ({"oscillators": [{"type": "va", "wave": "saw", **FP}, {"type": "va", "wave": "square", "semitones": -12, **FP}],
                      "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 500, "resonance": 0.3}],
                      "macros": [{"name": "Bright", "value": 0.7}, {"name": "Sub", "value": 0.25}, {"name": "Pan", "value": 0.9}],
                      "modulation": [{"source": "macro1", "target": "filter1.cutoff", "amount": 3},
                                     {"source": "macro1", "target": "filter1.resonance", "amount": 0.3},
                                     {"source": "macro2", "target": "osc2.level", "amount": -12},
                                     {"source": "macro3", "target": "amp.pan", "amount": -0.8}]}, "bassline"),
    "macros_fx": ({"oscillators": [{"type": "va", "wave": "saw", **FP, "unison": {"voices": 2, "detune_cents": 10}}],
                   "envelopes": {"amp": {"attack_s": 0.01, "decay_s": 0.3, "sustain": 0.6, "release_s": 0.3}},
                   "macros": [{"name": "Grit", "value": 0.6}, {"name": "Space", "value": 0.8}],
                   "fx": [{"type": "distortion", "mode": "soft", "drive_db": 6, "mix": 0.5},
                          {"type": "chorus", "mix": 0.2},
                          {"type": "delay", "sync": "1/8", "feedback": 0.2, "mix": 0.15},
                          {"type": "reverb", "decay_s": 2, "mix": 0.2}],
                   "modulation": [{"source": "macro1", "target": "fx1.drive", "amount": 18},
                                  {"source": "macro1", "target": "fx1.output", "amount": -9},
                                  {"source": "macro1", "target": "fx1.mix", "amount": 0.5},
                                  {"source": "macro2", "target": "fx2.mix", "amount": 0.3},
                                  {"source": "macro2", "target": "fx3.feedback", "amount": 0.5},
                                  {"source": "macro2", "target": "fx4.decay", "amount": 6},
                                  {"source": "macro2", "target": "fx4.mix", "amount": 0.4}]}, "melody"),

    # ---- performance controls (held still for the render): mod wheel, aftertouch, pitch bend
    "controllers_wheel_at_bend": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                                   "filters": [{"type": "lowpass", "slope_db": 12, "cutoff_hz": 600, "resonance": 0.2}],
                                   "voice": {"bend_range": 7},
                                   "lfos": [{"shape": "sine", "rate_hz": 5}],
                                   "modulation": [{"source": "mod_wheel", "target": "filter1.cutoff", "amount": 2.5},
                                                  {"source": "aftertouch", "target": "amp.level", "amount": -6},
                                                  {"source": "mod_wheel", "target": "osc1.pan", "amount": 0.5}]},
                                  "melody", {"mod_wheel": 0.6, "aftertouch": 0.3, "pitch_bend": -0.5}),
    "controllers_bend_wavetable": ({"oscillators": [{"type": "wavetable", "table": "harmonic_sweep", "position": 0.9, **FP}],
                                    "voice": {"bend_range": 12}}, "chord", {"pitch_bend": 0.25}),
    "via_scaled_routes": ({"oscillators": [{"type": "wavetable", "table": "harmonic_sweep", "position": 0.8, **FP},
                                           {"type": "va", "wave": "saw", "level_db": -8, **FP}],
                           "filters": [{"type": "lowpass", "slope_db": 12, "cutoff_hz": 900, "resonance": 0.3}],
                           "lfos": [{"shape": "sine", "rate_hz": 5.5}, {"shape": "triangle", "rate_hz": 0.8}],
                           "macros": [{"name": "Movement", "value": 0.7}, {"name": "Space", "value": 0.6}],
                           "fx": [{"type": "reverb", "decay_s": 2, "mix": 0.1}],
                           "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.4, "via": "mod_wheel"},
                                          {"source": "lfo2", "target": "filter1.cutoff", "amount": 2, "via": "macro1"},
                                          {"source": "macro2", "target": "fx1.mix", "amount": 0.5, "via": "macro2"},
                                          {"source": "lfo1", "target": "osc1.pitch", "amount": 0.1, "via": "key"}]},
                          "melody", {"mod_wheel": 0.8}),

    # ---- oscillator interactions
    "fm_feedback": ({"oscillators": [{"type": "fm", "index": 0.5, "feedback": 0.4, "unison": {"voices": 2, "detune_cents": 8}, **FP}],
                     "envelopes": {"env1": {"attack_s": 0.01, "decay_s": 0.4, "sustain": 0.2}},
                     "modulation": [{"source": "env1", "target": "osc1.feedback", "amount": 0.3}]}, "melody"),
    "cross_fm": ({"oscillators": [{"type": "va", "wave": "sine", "semitones": 12, "audible": False, **FP,
                                   "amp_env": {"attack_s": 0.001, "decay_s": 0.3, "sustain": 0.3}},
                                  {"type": "wavetable", "table": "formant", "position": 0.4, "fm_from": 1, "fm_amount": 1.5, **FP},
                                  {"type": "fm", "index": 1, "fm_from": 1, "fm_amount": 0.5, "level_db": -10, **FP}],
                  "lfos": [{"shape": "triangle", "rate_hz": 0.7}],
                  "modulation": [{"source": "lfo1", "target": "osc2.fm", "amount": 1.0}]}, "chord"),
    "ring_mod": ({"oscillators": [{"type": "fm", "index": 0, "carrier_ratio": 2.71, "audible": False, **FP},
                                  {"type": "va", "wave": "saw", "ring_with": 1, "ring_amount": 0.8, **FP}],
                  "modulation": [{"source": "velocity", "target": "osc2.ring", "amount": -0.5}]}, "melody"),
    "hard_sync_sweep": ({"oscillators": [{"type": "va", "wave": "saw", "level_db": -12, **FP},
                                         {"type": "va", "wave": "saw", "semitones": 7, "sync_to": 1, "unison": {"voices": 2, "detune_cents": 10}, **FP},
                                         {"type": "wavetable", "table": "harmonic_sweep", "position": 0.5, "sync_to": 1, "level_db": -14, **FP}],
                         "envelopes": {"env1": {"attack_s": 0.001, "decay_s": 0.6, "sustain": 0.1}},
                         "modulation": [{"source": "env1", "target": "osc2.pitch", "amount": 19},
                                        {"source": "env1", "target": "osc3.pitch", "amount": 12}]}, "melody"),
    "sync_mono_glide": ({"oscillators": [{"type": "fm", "index": 0.3, "audible": False, **FP},
                                         {"type": "va", "wave": "square", "semitones": 5.5, "sync_to": 1, "ring_with": 1, "ring_amount": 0.3,
                                          "fm_from": 1, "fm_amount": 0.6, **FP}],
                         "voice": {"mode": "legato", "glide_s": 0.1}}, "bassline"),

    # ---- envelope shapes and more targets
    "env_delay_hold_curve": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                              "filters": [{"type": "lowpass", "slope_db": 12, "cutoff_hz": 500}],
                              "envelopes": {"amp": {"attack_s": 0.08, "attack_curve": 0.7, "hold_s": 0.05, "decay_s": 0.3, "sustain": 0.5},
                                            "env1": {"delay_s": 0.1, "attack_s": 0.2, "attack_curve": -0.8, "decay_s": 0.4, "sustain": 0.2}},
                              "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": 3}]}, "melody"),
    "env_loop_mono": ({"oscillators": [{"type": "va", "wave": "square", **FP}],
                       "voice": {"mode": "mono"},
                       "envelopes": {"amp": {"attack_s": 0.01, "decay_s": 0.12, "sustain": 0.1, "loop": True, "release_s": 0.1},
                                     "env1": {"attack_s": 0.03, "hold_s": 0.02, "decay_s": 0.2, "sustain": 0.0, "loop": True}},
                       "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 400, "resonance": 0.4}],
                       "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": 2.5}]}, "bassline"),
    "env_time_mods": ({"oscillators": [{"type": "fm", "index": 2, **FP}],
                       "envelopes": {"amp": {"attack_s": 0.05, "decay_s": 0.8, "sustain": 0.2, "release_s": 0.4},
                                     "env1": {"attack_s": 0.001, "decay_s": 0.5, "sustain": 0}},
                       "macros": [{"name": "Length", "value": 0.8}],
                       "lfos": [{"shape": "triangle", "rate_hz": 0.7}],
                       "modulation": [{"source": "velocity", "target": "amp_env.attack", "amount": -2},
                                      {"source": "macro1", "target": "amp_env.decay", "amount": 1.5},
                                      {"source": "key", "target": "amp_env.release", "amount": -1},
                                      {"source": "lfo1", "target": "env1.decay", "amount": 1},
                                      {"source": "env1", "target": "osc1.index", "amount": 4}]}, "melody"),
    "lfo_rate_detune_drive_quantize": ({"oscillators": [{"type": "va", "wave": "saw", "unison": {"voices": 3, "detune_cents": 10}, **FP},
                                                        {"type": "wavetable", "table": "basic", "position": 0.5, "level_db": -12, **FP}],
                                        "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 900, "resonance": 0.3, "drive_db": 3}],
                                        "envelopes": {"env1": {"attack_s": 0.5, "decay_s": 1, "sustain": 0.3}},
                                        "macros": [{"name": "Speed", "value": 0.7}],
                                        "lfos": [{"shape": "sine", "rate_hz": 1.5}, {"shape": "sample_hold", "rate_hz": 4, "retrigger": True},
                                                 {"shape": "triangle", "rate_hz": 2, "retrigger": True}],
                                        "modulation": [{"source": "macro1", "target": "lfo1.rate", "amount": 2},
                                                       {"source": "lfo1", "target": "filter1.cutoff", "amount": 1},
                                                       {"source": "env1", "target": "lfo3.rate", "amount": 2},
                                                       {"source": "velocity", "target": "lfo2.rate", "amount": 1},
                                                       {"source": "lfo3", "target": "osc1.detune", "amount": 15},
                                                       {"source": "env1", "target": "filter1.drive", "amount": 12},
                                                       {"source": "lfo2", "target": "osc2.pitch", "amount": 7, "quantize": True}]}, "melody"),

    # ---- filters
    "filter_ladder_env": ({"oscillators": [{"type": "va", "wave": "saw", "unison": {"voices": 2, "detune_cents": 12}, **FP}],
                           "filters": [{"type": "ladder", "cutoff_hz": 300, "resonance": 0.85, "drive_db": 6, "key_track": 0.5}],
                           "envelopes": {"env1": {"attack_s": 0.001, "decay_s": 0.25, "sustain": 0.1}},
                           "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": 4},
                                          {"source": "velocity", "target": "filter1.resonance", "amount": -0.3}]}, "bassline"),
    "filter_ladder_fm": ({"oscillators": [{"type": "va", "wave": "sine", "semitones": 7, "audible": False, **FP},
                                          {"type": "va", "wave": "square", **FP}],
                          "filters": [{"type": "ladder", "cutoff_hz": 900, "resonance": 0.5, "fm_from": 1, "fm_amount": 1.5}],
                          "lfos": [{"shape": "triangle", "rate_hz": 0.5}],
                          "modulation": [{"source": "lfo1", "target": "filter1.fm", "amount": 1}]}, "melody"),
    "filter_comb": ({"oscillators": [{"type": "fm", "mod_ratio": 3.7, "index": 2, "level_db": -12, **FP},
                                     {"type": "va", "wave": "saw", "level_db": -18, **FP}],
                     "filters": [{"type": "comb", "cutoff_hz": 261.6, "resonance": 0.9, "key_track": 1},
                                 {"type": "lowpass", "slope_db": 12, "cutoff_hz": 5000}],
                     "envelopes": {"amp": {"attack_s": 0.002, "decay_s": 0.6, "sustain": 0.2}},
                     "lfos": [{"shape": "sine", "rate_hz": 3}],
                     "modulation": [{"source": "lfo1", "target": "filter1.cutoff", "amount": 0.02}]}, "melody"),
    "filter_formant_parallel": ({"oscillators": [{"type": "va", "wave": "saw", **FP}, {"type": "va", "wave": "pulse", "pulse_width": 0.3, "level_db": -10, **FP}],
                                 "filters": [{"type": "formant", "vowel": 0.2, "resonance": 0.4},
                                             {"type": "ladder", "cutoff_hz": 600, "resonance": 0.6}],
                                 "filter_routing": "parallel", "filter_mix": 0.4,
                                 "lfos": [{"shape": "sine", "rate_hz": 0.4}, {"shape": "triangle", "rate_hz": 0.9}],
                                 "modulation": [{"source": "lfo1", "target": "filter1.vowel", "amount": 0.4},
                                                {"source": "lfo2", "target": "filter_mix", "amount": 0.3},
                                                {"source": "key", "target": "filter1.cutoff", "amount": 0.3}]}, "chord"),

    # ---- more effects
    "fx_phaser_flanger": ({"oscillators": [{"type": "va", "wave": "saw", **FP, "unison": {"voices": 2, "detune_cents": 8}}],
                           "fx": [{"type": "phaser", "rate_hz": 0.7, "stages": 8, "feedback": 0.6, "mix": 0.8},
                                  {"type": "flanger", "sync": "1/2", "delay_ms": 1.5, "depth_ms": 3, "feedback": -0.7}]}, "chord"),
    "fx_dynamics": ({"oscillators": [{"type": "va", "wave": "square", **FP}],
                     "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 0.25, "sustain": 0.3, "release_s": 0.2}},
                     "fx": [{"type": "compressor", "threshold_db": -24, "ratio": 5, "attack_ms": 15, "release_ms": 120, "makeup_db": 8, "mix": 0.8},
                            {"type": "widener", "width": 1.8, "mono_below_hz": 150},
                            {"type": "compressor", "mode": "limiter", "threshold_db": -6, "attack_ms": 0.5, "release_ms": 50, "knee_db": 0}]}, "plucks"),
    "macros_fx_new": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                       "macros": [{"name": "Motion", "value": 0.7}, {"name": "Squash", "value": 0.4}],
                       "fx": [{"type": "phaser", "feedback": 0.2}, {"type": "flanger", "feedback": 0.1},
                              {"type": "compressor", "threshold_db": -10}, {"type": "widener", "width": 1}],
                       "modulation": [{"source": "macro1", "target": "fx1.feedback", "amount": 0.5},
                                      {"source": "macro1", "target": "fx2.feedback", "amount": -0.8},
                                      {"source": "macro1", "target": "fx4.width", "amount": 0.8},
                                      {"source": "macro2", "target": "fx3.threshold", "amount": -20},
                                      {"source": "macro2", "target": "fx3.mix", "amount": -0.3}]}, "melody"),

    # ---- free LFOs on effect parameters (updated on the absolute 64-sample grid)
    "fx_lfo_drive_delay_reverb": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                                   "envelopes": {"amp": {"attack_s": 0.005, "decay_s": 0.3, "sustain": 0.5, "release_s": 0.3}},
                                   "lfos": [{"shape": "sine", "sync": "1/4"}, {"shape": "triangle", "rate_hz": 0.7, "phase": 0.3}],
                                   "fx": [{"type": "distortion", "mode": "soft", "drive_db": 10, "mix": 0.7},
                                          {"type": "delay", "sync": "1/8", "feedback": 0.4, "mix": 0.25},
                                          {"type": "reverb", "decay_s": 2.5, "mix": 0.3}],
                                   "modulation": [{"source": "lfo1", "target": "fx1.drive", "amount": 10},
                                                  {"source": "lfo1", "target": "fx1.output", "amount": -5},
                                                  {"source": "lfo2", "target": "fx2.feedback", "amount": 0.3},
                                                  {"source": "lfo2", "target": "fx2.mix", "amount": 0.2},
                                                  {"source": "lfo1", "target": "fx3.decay", "amount": 1.5},
                                                  {"source": "lfo2", "target": "fx3.mix", "amount": 0.15}]}, "melody"),
    "fx_lfo_mod_effects": ({"oscillators": [{"type": "va", "wave": "saw", **FP, "unison": {"voices": 2, "detune_cents": 10}}],
                            "lfos": [{"shape": "square", "sync": "1/8"}, {"shape": "sine", "rate_hz": 0.4}],
                            "fx": [{"type": "phaser", "feedback": 0.3}, {"type": "flanger", "feedback": 0.2},
                                   {"type": "compressor", "threshold_db": -20, "ratio": 4}, {"type": "widener", "width": 1.2},
                                   {"type": "chorus", "mix": 0.3}],
                            "modulation": [{"source": "lfo2", "target": "fx1.feedback", "amount": 0.5},
                                           {"source": "lfo2", "target": "fx2.feedback", "amount": -0.6},
                                           {"source": "lfo1", "target": "fx3.threshold", "amount": 10},
                                           {"source": "lfo2", "target": "fx4.width", "amount": 0.7},
                                           {"source": "lfo1", "target": "fx5.mix", "amount": 0.25}]}, "chord"),
    "fx_lfo_rate_knob_via": ({"oscillators": [{"type": "fm", "mod_ratio": 2, "index": 1, **FP}],
                              "macros": [{"name": "Speed", "value": 0.6}, {"name": "Depth", "value": 0.7}],
                              "lfos": [{"shape": "smooth_random", "rate_hz": 2}],
                              "fx": [{"type": "delay", "time_s": 0.25, "feedback": 0.3, "mix": 0.3},
                                     {"type": "distortion", "mode": "fold", "drive_db": 6, "mix": 0.5}],
                              "modulation": [{"source": "macro1", "target": "lfo1.rate", "amount": 1.5},
                                             {"source": "lfo1", "target": "fx1.mix", "amount": 0.3, "via": "macro2"},
                                             {"source": "macro2", "target": "fx1.feedback", "amount": 0.2},
                                             {"source": "lfo1", "target": "fx2.drive", "amount": 8}]}, "melody"),

    # ---- arpeggiator, chord memory
    "arp_up_octaves": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                        "filters": [{"type": "lowpass", "cutoff_hz": 1500}],
                        "envelopes": {"amp": {"attack_s": 0.002, "decay_s": 0.15, "sustain": 0.2, "release_s": 0.1}},
                        "modulation": [{"source": "note_random", "target": "filter1.cutoff", "amount": 0.5}],
                        "arp": {"mode": "up", "rate": "1/16", "octaves": 2, "gate": 0.6}}, "chord"),
    "arp_updown_legato": ({"oscillators": [{"type": "va", "wave": "square", **FP}],
                           "voice": {"mode": "legato", "glide_s": 0.05},
                           "arp": {"mode": "updown", "rate": "1/8t", "gate": 1}}, "chord"),
    "arp_played_chord_memory": ({"oscillators": [{"type": "fm", "mod_ratio": 2, "index": 1.2, **FP}],
                                 "voice": {"chord": [0, 7, 12]},
                                 "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 0.2, "sustain": 0, "release_s": 0.1}},
                                 "arp": {"mode": "played", "rate": "1/16", "gate": 0.3}}, "melody"),
    "arp_random_and_chord": ({"oscillators": [{"type": "va", "wave": "triangle", **FP}],
                              "arp": {"mode": "random", "rate": "1/16d", "octaves": 3}}, "plucks"),
    "arp_chord_gate": ({"oscillators": [{"type": "va", "wave": "saw", **FP, "unison": {"voices": 2, "detune_cents": 12}}],
                        "arp": {"mode": "chord", "rate": "1/8", "octaves": 2, "gate": 0.25}}, "chord"),
    "tuning_just_poly": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                          "filters": [{"type": "lowpass", "cutoff_hz": 800, "key_track": 1}],
                          "modulation": [{"source": "key", "target": "osc1.level", "amount": -3}],
                          "tuning": {"steps": ["9/8", "5/4", "4/3", "3/2", "5/3", "15/8", "2/1"], "root": "C4"}}, "chord"),
    "tuning_edo19_arp_legato": ({"oscillators": [{"type": "wavetable", "table": "formant", "position": 0.3, **FP}],
                                 "voice": {"mode": "legato", "glide_s": 0.04, "chord": [0, 6]},
                                 "tuning": {"edo": 19, "root": 57, "root_hz": 220},
                                 "arp": {"mode": "updown", "rate": "1/16", "octaves": 2, "gate": 1}}, "chord"),
    "tuning_bohlen_pierce": ({"oscillators": [{"type": "fm", "mod_ratio": 3, "index": 1, **FP}],
                              "tuning": {"edo": 13, "period_cents": 1901.955}}, "melody"),
    "chord_memory_poly": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                           "voice": {"chord": [0, 3, 7, -12]}}, "melody"),

    # ---- physical models
    "phys_string_pluck_macros": ({"oscillators": [{"type": "physical", "decay_s": 3, "brightness": 0.6, "position": 0.15,
                                                   "hardness": 0.5}],
                                  "macros": [{"name": "Bright", "value": 0.7}, {"name": "Point", "value": 0.3}],
                                  "modulation": [{"source": "macro1", "target": "osc1.brightness", "amount": 0.3},
                                                 {"source": "macro2", "target": "osc1.position", "amount": 0.2},
                                                 {"source": "velocity", "target": "osc1.decay", "amount": 1}],
                                  "filters": [{"type": "bandpass", "slope_db": 12, "cutoff_hz": 220, "resonance": 0.45}],
                                  "filter_routing": "parallel", "filter_mix": 0.35}, "plucks"),
    "phys_string_strike_vibrato": ({"oscillators": [{"type": "physical", "exciter": "strike", "decay_s": 5,
                                                     "brightness": 0.9, "hardness": 0.8, "semitones": -12}],
                                    "lfos": [{"shape": "sine", "rate_hz": 5.5}],
                                    "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.3},
                                                   {"source": "lfo1", "target": "osc1.brightness", "amount": 0.2}]},
                                   "chord"),
    "phys_string_bow_mono_retrigger": ({"oscillators": [{"type": "physical", "exciter": "bow", "decay_s": 10,
                                                         "hardness": 0.2, "position": 0.12}],
                                        "voice": {"mode": "mono", "glide_s": 0.05},
                                        "envelopes": {"amp": {"attack_s": 0.12, "sustain": 0.9, "release_s": 0.4},
                                                      "env1": {"attack_s": 0.005, "decay_s": 0.3, "sustain": 0}},
                                        "modulation": [{"source": "env1", "target": "osc1.brightness", "amount": 0.35}]},
                                       [{"note": "A3", "start": 0, "dur": 0.5}, {"note": "C4", "start": 0.4, "dur": 0.3},
                                        {"note": "E4", "start": 0.71, "dur": 0.01}, {"note": "D4", "start": 0.72, "dur": 0.5},
                                        {"note": "A3", "start": 1.4, "dur": 0.6, "vel": 0.5}]),
    "phys_modal_bell_ring": ({"oscillators": [{"type": "physical", "model": "modal", "material": "bell",
                                               "exciter": "strike", "decay_s": 4, "brightness": 0.95, "hardness": 0.85},
                                              {"type": "va", "wave": "sine", "semitones": 7, "ring_with": 1,
                                               "ring_amount": 0.5, "level_db": -12, **FP}]}, "melody"),
    "phys_modal_pluck_decay_env": ({"oscillators": [{"type": "physical", "model": "modal", "material": "membrane",
                                                     "exciter": "pluck", "decay_s": 0.8, "position": 0.5,
                                                     "hardness": 0.4}],
                                    "envelopes": {"env1": {"attack_s": 0.001, "decay_s": 0.08, "sustain": 0}},
                                    "modulation": [{"source": "env1", "target": "osc1.pitch", "amount": 2},
                                                   {"source": "note_random", "target": "osc1.decay", "amount": 0.5}]},
                                   "plucks"),
    "phys_body_guitar_sized": ({"oscillators": [{"type": "physical", "decay_s": 3, "hardness": 0.3, "body": "guitar",
                                                 "body_size": 1.3, "body_mix": 0.8}],
                                "voice": {"mode": "mono"}}, "plucks"),
    "phys_body_box_modal": ({"oscillators": [{"type": "physical", "model": "modal", "material": "bar",
                                              "exciter": "strike", "decay_s": 1, "body": "box", "body_mix": 0.5},
                                             {"type": "physical", "exciter": "bow", "decay_s": 6, "body": "violin",
                                              "body_mix": 0.6, "level_db": -12}]}, "chord"),
    "phys_friction_violin_vibrato": ({"oscillators": [{"type": "physical", "exciter": "friction", "decay_s": 10, "bow_noise": 0.4,
                                                       "brightness": 0.8, "position": 0.07, "hardness": 0.7,
                                                       "body": "violin", "body_mix": 0.65}],
                                      "envelopes": {"amp": {"attack_s": 0.05, "sustain": 0.9, "release_s": 0.4}},
                                      "macros": [{"name": "Vibrato", "value": 0.6}],
                                      "lfos": [{"shape": "sine", "rate_hz": 4.8, "fade_in_s": 0.5, "retrigger": True}],
                                      "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.25,
                                                      "via": "macro1"}]}, "melody"),
    "phys_friction_legato_position": ({"oscillators": [{"type": "physical", "exciter": "friction", "decay_s": 3,
                                                        "hardness": 0.2, "semitones": -12}],
                                       "voice": {"mode": "legato", "glide_s": 0.08},
                                       "envelopes": {"env1": {"attack_s": 0.3, "sustain": 0.5}},
                                       "modulation": [{"source": "env1", "target": "osc1.position", "amount": 0.2},
                                                      {"source": "velocity", "target": "osc1.brightness",
                                                       "amount": 0.3}]}, "slides"),
    # a friction bow's excitation: the key's filter on the string, switched at each key-down (legato slides keep
    # its history), two table keys blended between, the nearest beyond
    "phys_friction_excitation": ({"oscillators": [{"type": "physical", "exciter": "friction", "decay_s": 6,
                                                   "brightness": 0.7, "position": 0.1, "hardness": 0.6,
                                                   "body": "violin", "body_mix": 0.6,
                                                   "excitation": [{"key": 55, "points": [[1, -6], [2, 4], [5, -3], [12, -12]]},
                                                                  {"key": 76, "points": [[1, 2], [3, 6], [8, -10]]}]}],
                                  "voice": {"mode": "legato", "glide_s": 0.05},
                                  "lfos": [{"shape": "sine", "rate_hz": 5.5}],
                                  "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.2}]}, "slides"),
    "phys_friction_poly_excitation": ({"oscillators": [{"type": "physical", "exciter": "friction", "decay_s": 4, "bow_noise": 0.4,
                                                        "excitation": [{"key": 60, "points": [[1, 3], [4, -8]]}]}]}, "chord"),
    "phys_friction_pressure_extremes": ({"oscillators": [{"type": "physical", "exciter": "friction", "hardness": 0,
                                                          "decay_s": 1.5},
                                                         {"type": "physical", "exciter": "friction", "hardness": 1,
                                                          "decay_s": 1.5, "semitones": 7, "level_db": -9,
                                                          "body": "cello"}]}, "chord"),
    "phys_tube_clarinet_vibrato": ({"oscillators": [{"type": "physical", "model": "tube", "exciter": "reed",
                                                     "brightness": 0.3, "position": 0.5, "hardness": 0.5}],
                                    "envelopes": {"amp": {"attack_s": 0.03, "sustain": 1, "release_s": 0.15}},
                                    "lfos": [{"shape": "sine", "rate_hz": 5, "fade_in_s": 0.4, "retrigger": True}],
                                    "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.06},
                                                   {"source": "lfo1", "target": "osc1.position", "amount": 0.2}]},
                                   "melody"),
    "phys_tube_flute_legato": ({"oscillators": [{"type": "physical", "model": "tube", "exciter": "jet",
                                                 "breath_noise": 0.5, "hardness": 0.3}],
                                "voice": {"mode": "legato", "glide_s": 0.08},
                                "envelopes": {"env1": {"attack_s": 0.3, "sustain": 0.5}},
                                "modulation": [{"source": "env1", "target": "osc1.position", "amount": 0.4},
                                               {"source": "velocity", "target": "osc1.brightness", "amount": 0.3}]},
                               "slides"),
    "phys_tube_brass_chord": ({"oscillators": [{"type": "physical", "model": "tube", "exciter": "lips",
                                                "brightness": 0.6, "hardness": 1, "position": 0},
                                               {"type": "physical", "model": "tube", "exciter": "lips",
                                                "hardness": 0, "position": 1, "semitones": -12, "level_db": -6,
                                                "body": "box", "body_mix": 0.3}],
                               "lfos": [{"shape": "triangle", "rate_hz": 3}],
                               "modulation": [{"source": "lfo1", "target": "osc1.brightness", "amount": 0.3}]},
                              "chord"),
    "phys_friction_onset": ({"oscillators": [
        {"type": "physical", "exciter": "friction", "decay_s": 6, "brightness": 0.7, "position": 0.1, "hardness": 0.6,
         "bow_noise": 0.2, "tongue": 0.7, "body": "violin", "body_mix": 0.6,
         "excitation": [
             {"key": 55, "vel": 0.3, "points": [[1, 2], [2, -6], [5, -20]]},
             {"key": 76, "vel": 0.3, "points": [[1, 2], [3, -10]]},
             {"key": 55, "vel": 0.9, "points": [[1, -6], [2, 4], [5, -3], [12, -12]],
              "onset": [[8, -5, -14, -20], [6, -2, -9, -12], [3, 0, -4, -8], [1, 0, -2, -4], [0, 0, 0, -2]]},
             {"key": 76, "vel": 0.9, "points": [[1, 2], [3, 6], [8, -10]]}]}],
        "voice": {"mode": "legato", "glide_s": 0.05}, "lfos": [{"shape": "sine", "rate_hz": 5.5}],
        "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.1}]}, "slides"),
    "phys_tube_excitation": ({"oscillators": [
        {"type": "physical", "model": "tube", "exciter": "lips", "brightness": 1, "hardness": 0.3, "position": 0,
         "tongue": 0.8, "excitation": [
             {"key": 50, "vel": 0.3, "points": [[1, 6], [2, -4], [3, -20], [6, -35]],
              "onset": [[0, -10, 12, 20], [0, -8, 4, 10], [0, 0, 3, 5], [0, 0, 2, 2], [0, 0, 1, 1]]},
             {"key": 72, "vel": 0.3, "points": [[1, 4], [2, -9], [4, -30]]},
             {"key": 50, "vel": 0.85, "points": [[1, -3], [2, 5], [5, 2], [9, -12]],
              "onset": [[8, -5, -14, -20], [6, -2, -9, -12], [3, 0, -4, -8], [1, 0, -2, -4], [0, 0, 0, -2]]},
             {"key": 72, "vel": 0.85, "points": [[1, 0], [3, 4], [8, -15]]}]},
        {"type": "physical", "model": "tube", "exciter": "reed", "level_db": -8,
         "excitation": [{"key": 60, "points": [[1, -4], [3, 5], [7, -9]]}]}],
        "voice": {"mode": "mono", "glide_s": 0.03}}, "slides"),
    "phys_tube_excitation_chord": ({"oscillators": [
        {"type": "physical", "model": "tube", "exciter": "jet", "body": "box", "body_mix": 0.3,
         "excitation": [{"key": 60, "vel": 0.2, "points": [[1, 3], [2, -12]], "onset": [[-6, 9]] * 5},
                        {"key": 60, "vel": 1.0, "points": [[1, -3], [2, 8], [6, 0]]}]}]}, "chord"),
    "phys_string_stiff_hammer": ({"oscillators": [{"type": "physical", "exciter": "strike", "decay_s": 6,
                                                   "brightness": 0.4, "position": 0.12, "hardness": 0.1,
                                                   "stiffness": 0.5, "body": "soundboard", "body_mix": 0.5,
                                                   "cents": -0.9},
                                                  {"type": "physical", "exciter": "strike", "decay_s": 6,
                                                   "brightness": 0.4, "position": 0.12, "hardness": 0.1,
                                                   "stiffness": 0.5, "cents": 0.9, "level_db": -3}],
                                  "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 10, "sustain": 0,
                                                        "release_s": 0.35}},
                                  "lfos": [{"shape": "sine", "rate_hz": 5}],
                                  "modulation": [{"source": "velocity", "target": "osc1.hardness", "amount": 0.6},
                                                 {"source": "velocity", "target": "osc2.hardness", "amount": 0.6},
                                                 {"source": "lfo1", "target": "pitch", "amount": 0.1}]}, "melody"),
    "phys_string_stiff_extremes": ({"oscillators": [{"type": "physical", "exciter": "pluck", "decay_s": 3,
                                                     "stiffness": 1, "semitones": -24},
                                                    {"type": "physical", "exciter": "bow", "decay_s": 3,
                                                     "stiffness": 0.3, "semitones": 24, "level_db": -9}],
                                    "lfos": [{"shape": "triangle", "rate_hz": 2}],
                                    "modulation": [{"source": "lfo1", "target": "osc1.hardness", "amount": 0.3},
                                                   {"source": "lfo1", "target": "osc2.brightness", "amount": 0.2}]},
                                   "chord"),
    "granular_cloud_pad": ({"oscillators": [{"type": "granular", "table": "formant", "position": 0.3, "density_hz": 40,
                                             "grain_ms": 120, "position_spread": 0.3, "pan_spread": 0.8,
                                             "pitch_spread": 0.1, "level_db": -9}],
                            "envelopes": {"amp": {"attack_s": 0.3, "sustain": 1, "release_s": 0.5}},
                            "lfos": [{"shape": "triangle", "rate_hz": 0.5}],
                            "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 0.3},
                                           {"source": "lfo1", "target": "osc1.density", "amount": 1},
                                           {"source": "velocity", "target": "osc1.grain", "amount": -1}]}, "chord"),
    "granular_shimmer_legato": ({"oscillators": [{"type": "granular", "density_hz": 150, "grain_ms": 60,
                                                  "pitch_spread": 12, "pitch_snap": "fifth", "shape": 0.7,
                                                  "jitter": 0.2, "pan_spread": 1},
                                                 {"type": "granular", "table": "digital", "density_hz": 5,
                                                  "grain_ms": 400, "pitch_snap": "octave", "pitch_spread": 24,
                                                  "level_db": -12, "semitones": -12}],
                                 "voice": {"mode": "legato", "glide_s": 0.1},
                                 "lfos": [{"shape": "sine", "rate_hz": 5}],
                                 "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.2},
                                                {"source": "lfo1", "target": "osc1.pan", "amount": 0.3}]}, "slides"),
    "granular_dense_regular": ({"oscillators": [{"type": "granular", "table": "harmonic_sweep", "density_hz": 800,
                                                 "grain_ms": 8, "jitter": 0, "pitch_spread": 0.5,
                                                 "pitch_snap": "semitone", "position_spread": 0.5}]}, "melody"),
    "phys_modal_bow_materials": ({"oscillators": [{"type": "physical", "model": "modal", "material": "glass",
                                                   "exciter": "bow", "decay_s": 3, "hardness": 0.3},
                                                  {"type": "physical", "model": "modal", "material": "marimba",
                                                   "exciter": "strike", "decay_s": 1.8, "hardness": 0.3, "level_db": -9},
                                                  {"type": "physical", "model": "modal", "material": "plate",
                                                   "exciter": "pluck", "decay_s": 2, "level_db": -12,
                                                   "fixed_hz": 300}],
                                  "lfos": [{"shape": "triangle", "rate_hz": 0.7}],
                                  "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 0.3}]},
                                 "chord"),
    # MPE: per-note pressure, slide and bend curves (the renderer gives each such note its own channel)
    "mpe_poly": ({"oscillators": [{"type": "va", "wave": "saw", **FP, "unison": {"voices": 2, "detune_cents": 8}}],
                  "filters": [{"type": "lowpass", "cutoff_hz": 900, "resonance": 0.3}],
                  "envelopes": {"amp": {"attack_s": 0.02, "sustain": 0.8, "release_s": 0.4}},
                  "modulation": [{"source": "aftertouch", "target": "amp.level", "amount": 9},
                                 {"source": "aftertouch", "target": "filter1.cutoff", "amount": 2},
                                 {"source": "slide", "target": "filter1.cutoff", "amount": 3}]},
                 [{"note": 60, "dur": 1.5, "pressure": [[0, 0], [0.4, 1], [1.2, 0.2]], "slide": [[0.2, 0.1], [1.0, 0.9]]},
                  {"note": 64, "start": 0.3, "dur": 1.0, "bend": [[0, 0], [0.3, 0], [0.6, 2], [0.9, -0.5]]},
                  {"note": 67, "start": 0.5, "dur": 1.0},
                  {"note": 72, "start": 0.7, "dur": 0.8, "pressure": [[0.1, 0.5]], "bend": [[0, -12], [0.25, 0]]}],
                 {"slide": 0.3, "aftertouch": 0.1}),
    "mpe_legato": ({"oscillators": [{"type": "wavetable", "table": "harmonic_sweep", "position": 0.2, **FP}],
                    "voice": {"mode": "legato", "glide_s": 0.08},
                    "lfos": [{"shape": "sine", "rate_hz": 5}],
                    "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.3, "via": "aftertouch"},
                                   {"source": "slide", "target": "osc1.position", "amount": 0.6}]},
                   [{"note": 57, "dur": 1.4, "pressure": [[0, 0.2], [1.0, 1]], "bend": [[0.5, 0], [1.2, 3]]},
                    {"note": 62, "start": 0.4, "dur": 0.4, "slide": [[0, 1], [0.4, 0]], "bend": [[0, 0.5]]},
                    {"note": 64, "start": 1.6, "dur": 0.5, "pressure": [[0, 1], [0.5, 0]]}]),
    "mpe_chord_memory": ({"oscillators": [{"type": "va", "wave": "square", **FP}],
                          "voice": {"chord": [0, 7]},
                          "filters": [{"type": "lowpass", "cutoff_hz": 2000}],
                          "modulation": [{"source": "slide", "target": "filter1.cutoff", "amount": -2}]},
                         [{"note": 60, "dur": 1.0, "bend": [[0, 0], [1, 1]], "slide": [[0, 0], [0.5, 1]]},
                          {"note": 65, "start": 0.5, "dur": 0.8}]),
    # sampler: zones by key and velocity, loops, round robin, random layers, off-standard sample rates
    "sampler_zones": ({"oscillators": [{"type": "sampler", "zones": [
                           {"sample": SMP["a"], "root": 57, "hi_key": 59, "tune_cents": 12, "pan": -0.3},
                           {"sample": SMP["b"], "root": 69, "lo_key": 60, "hi_vel": 0.6, "loop": "forward",
                            "loop_start": 4800, "loop_end": 4800 + 9600, "gain_db": -3},
                           {"sample": SMP["c"], "root": 64, "lo_key": 60, "lo_vel": 0.6, "offset": 300}]}],
                       "envelopes": {"amp": {"attack_s": 0.005, "sustain": 1.0, "release_s": 0.3}},
                       "lfos": [{"shape": "sine", "rate_hz": 5}, {"shape": "triangle", "rate_hz": 0.7}],
                       "modulation": [{"source": "lfo1", "target": "osc1.pitch", "amount": 0.2},
                                      {"source": "lfo2", "target": "osc1.pan", "amount": 0.5}],
                       "filters": [{"type": "lowpass", "cutoff_hz": 6000}]},
                      [{"note": 50, "dur": 1.0, "vel": 0.9}, {"note": 57, "start": 0.2, "dur": 0.5, "vel": 0.5},
                       {"note": 64, "start": 0.4, "dur": 1.2, "vel": 0.3}, {"note": 71, "start": 0.6, "dur": 0.8, "vel": 0.9},
                       {"note": 62, "start": 0.9, "dur": 0.5, "vel": 0.75}]),
    "sampler_sustain_legato": ({"oscillators": [{"type": "sampler", "semitones": -12, "zones": [
                                    {"sample": SMP["b"], "root": 69, "loop": "sustain", "loop_start": 1000,
                                     "loop_end": 1000 + 4363}]}],
                                "voice": {"mode": "legato", "glide_s": 0.1},
                                "envelopes": {"amp": {"attack_s": 0.01, "sustain": 1.0, "release_s": 0.6}}},
                               [{"note": 69, "dur": 1.2}, {"note": 72, "start": 0.5, "dur": 0.4},
                                {"note": 64, "start": 1.6, "dur": 0.5, "bend": [[0, 0], [0.4, 2]]}]),
    "sampler_roundrobin": ({"oscillators": [{"type": "sampler", "zones": [
                                {"sample": SMP["a"], "root": 57, "keytrack": 0, "seq_length": 2, "seq_position": 1},
                                {"sample": SMP["c"], "root": 64, "keytrack": 0.5, "seq_length": 2, "seq_position": 2,
                                 "rand_hi": 0.5},
                                {"sample": SMP["b"], "root": 69, "keytrack": 0.5, "seq_length": 2, "seq_position": 2,
                                 "rand_lo": 0.5}]}],
                            "voice": {"chord": [0, 12]},
                            "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 0.1}}},
                           [{"note": 40 + 3 * i, "start": 0.15 * i, "dur": 0.12} for i in range(8)]),
    # granular from samples: position scrubs the sample, grains at the note's pitch over sample_root
    "granular_sample_stereo": ({"oscillators": [{"type": "granular", "sample": SMP["a"], "sample_root": 57,
                                                 "position": 0.2, "density_hz": 30, "grain_ms": 90,
                                                 "pitch_spread": 12, "pitch_snap": "octave", "pan_spread": 0.7}],
                                "lfos": [{"shape": "triangle", "rate_hz": 0.4}],
                                "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 0.3}],
                                "envelopes": {"amp": {"attack_s": 0.2, "sustain": 1.0, "release_s": 0.5}}}, "chord"),
    "granular_sample_offrate": ({"oscillators": [{"type": "granular", "sample": SMP["c"], "sample_root": 64,
                                                  "semitones": -5, "position": 0.6, "position_spread": 0.3,
                                                  "density_hz": 80, "grain_ms": 40, "jitter": 1, "shape": 0.8}],
                                 "modulation": [{"source": "velocity", "target": "osc1.density", "amount": 1},
                                                {"source": "key", "target": "osc1.grain", "amount": -0.5}],
                                 "envelopes": {"amp": {"attack_s": 0.01, "sustain": 0.8, "release_s": 0.3}}}, "melody"),
    # release-triggered zones: at key-up, past the filter and envelopes, quieter the longer the key was held
    "sampler_release_poly": ({"oscillators": [{"type": "sampler", "pan": 0.2, "zones": [
                                  {"sample": SMP["a"], "root": 57, "loop": "forward", "loop_start": 2000, "loop_end": 9000},
                                  {"sample": SMP["c"], "root": 64, "trigger": "release", "rt_decay": 6, "gain_db": -3,
                                   "keytrack": 0.5, "pan": -0.4, "hi_vel": 0.8},
                                  {"sample": SMP["b"], "root": 69, "trigger": "release", "lo_vel": 0.8, "offset": 200}]}],
                              "filters": [{"type": "lowpass", "cutoff_hz": 900}],
                              "envelopes": {"amp": {"attack_s": 0.005, "sustain": 0.7, "release_s": 0.15}}}, "chord"),
    "sampler_release_mono": ({"oscillators": [{"type": "sampler", "semitones": -2, "zones": [
                                  {"sample": SMP["b"], "root": 69},
                                  {"sample": SMP["c"], "root": 64, "trigger": "release", "rt_decay": 20}]}],
                              "voice": {"mode": "mono", "glide_s": 0.05},
                              "envelopes": {"amp": {"attack_s": 0.005, "sustain": 0.9, "release_s": 0.1}}}, "melody"),
    # disk streaming (Rust): pages past the head, pitched up and down, a release zone and an offset past the head
    "sampler_streamed": ({"oscillators": [{"type": "sampler", "zones": [
                              {"sample": SMP["long"], "root": 55, "hi_key": 62},
                              {"sample": SMP["long"], "root": 50, "lo_key": 63, "offset": 30000, "tune_cents": 30},
                              {"sample": SMP["long"], "root": 60, "trigger": "release", "gain_db": -12}]}],
                          "envelopes": {"amp": {"attack_s": 0.002, "sustain": 1.0, "release_s": 0.3}}},
                         [{"note": 48, "start": 0, "dur": 2.6, "vel": 0.7}, {"note": 67, "start": 0.3, "dur": 1.0},
                          {"note": 60, "start": 1.2, "dur": 0.9, "vel": 0.5}, {"note": 72, "start": 1.5, "dur": 1.2}]),
    # granular from the live input (offline: input_preview stands in): position = how far back
    "granular_live_preview": ({"oscillators": [{"type": "granular", "live_input": True, "input_preview": SMP["a"],
                                                "input_seconds": 1.5, "sample_root": 57, "position": 0.3,
                                                "position_spread": 0.2, "density_hz": 40, "grain_ms": 70,
                                                "pitch_spread": 7, "pitch_snap": "fifth"}],
                               "lfos": [{"shape": "sine", "rate_hz": 0.7}],
                               "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 0.25}],
                               "envelopes": {"amp": {"attack_s": 0.05, "sustain": 1.0, "release_s": 0.4}}}, "chord"),
    "granular_live_offrate": ({"oscillators": [{"type": "granular", "live_input": True, "input_preview": SMP["c"],
                                                "input_seconds": 0.5, "semitones": 7, "position": 0.0,
                                                "density_hz": 90, "grain_ms": 30, "jitter": 1, "shape": 0.6}],
                               "macros": [{"name": "Freeze", "value": 0.3}],
                               "modulation": [{"source": "macro1", "target": "osc1.freeze", "amount": 0.5},
                                              {"source": "key", "target": "osc1.grain", "amount": 0.5}],
                               "envelopes": {"amp": {"attack_s": 0.01, "sustain": 0.8, "release_s": 0.3}}}, "melody"),
    # granular from another patch: recorded at load (note for hold_s, seconds long, peak 1), grains on that key
    "granular_source_pluck": ({"oscillators": [{"type": "granular", "source": {"patch": {"oscillators": [
                                   {"type": "physical", "model": "string", "exciter": "pluck", "decay_s": 1.5}]},
                                   "note": 57, "hold_s": 0.5, "seconds": 1.2},
                               "position": 0.1, "position_spread": 0.1, "density_hz": 35, "grain_ms": 80,
                               "pitch_spread": 12, "pitch_snap": "octave", "pan_spread": 0.6}],
                               "envelopes": {"amp": {"attack_s": 0.1, "sustain": 1.0, "release_s": 0.4}}}, "chord"),
    "granular_source_fx": ({"oscillators": [{"type": "granular", "semitones": -5, "source": {"patch": {
                                "oscillators": [{"type": "va", "wave": "saw", **FP}],
                                "filters": [{"type": "lowpass", "cutoff_hz": 1200}],
                                "lfos": [{"shape": "sine", "rate_hz": 2}],
                                "modulation": [{"source": "lfo1", "target": "filter1.cutoff", "amount": 1}],
                                "fx": [{"type": "chorus", "mix": 0.5}, {"type": "reverb", "decay_s": 1.0, "mix": 0.3}]},
                                "note": 64, "vel": 0.6, "hold_s": 0.8, "seconds": 2.0},
                            "density_hz": 60, "grain_ms": 50, "jitter": 1}],
                            "lfos": [{"shape": "triangle", "rate_hz": 0.5}],
                            "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 0.4}],
                            "envelopes": {"amp": {"attack_s": 0.01, "sustain": 0.8, "release_s": 0.3}}}, "melody"),
    # release velocity: sets the release time at key-up, and moves the filter after it
    "release_velocity_poly": ({"oscillators": [{"type": "va", "wave": "saw", **FP}],
                               "filters": [{"type": "lowpass", "cutoff_hz": 1500}],
                               "envelopes": {"amp": {"attack_s": 0.01, "sustain": 0.8, "release_s": 0.6},
                                             "env1": {"attack_s": 0.2, "release_s": 0.5}},
                               "modulation": [{"source": "release_velocity", "target": "amp_env.release", "amount": -1.5},
                                              {"source": "release_velocity", "target": "env1.release", "amount": 1},
                                              {"source": "env1", "target": "filter1.cutoff", "amount": 1},
                                              {"source": "release_velocity", "target": "filter1.cutoff", "amount": -1,
                                               "via": "amp_env"},
                                              {"source": "lfo1", "target": "amp_env.release", "amount": 0.5}],
                               "lfos": [{"shape": "sine", "rate_hz": 3}]},
                              [{"note": 48, "dur": 0.5, "release_vel": 1.0}, {"note": 55, "start": 0.2, "dur": 0.5, "release_vel": 0.1},
                               {"note": 60, "start": 0.4, "dur": 0.4}, {"note": 64, "start": 1.0, "dur": 0.3, "release_vel": 0.7}]),
    "release_velocity_mono": ({"oscillators": [{"type": "va", "wave": "square", **FP}],
                               "voice": {"mode": "mono"},
                               "envelopes": {"amp": {"attack_s": 0.01, "sustain": 0.7, "release_s": 0.8}},
                               "modulation": [{"source": "release_velocity", "target": "amp_env.release", "amount": -2}]},
                              [{"note": 50, "dur": 0.6, "release_vel": 0.0}, {"note": 53, "start": 0.4, "dur": 0.4, "release_vel": 1.0},
                               {"note": 57, "start": 1.5, "dur": 0.3, "release_vel": 0.95}]),
}


@pytest.mark.parametrize("case", list(CASES))
def test_rust_matches_python(case, tmp_path):
    patch, preview, *ctl = CASES[case]
    ctl = Controllers.model_validate(ctl[0]) if ctl else None
    p = Patch.model_validate(patch)
    notes = resolve_notes(preview, None) if isinstance(preview, str) else resolve_notes(None, preview)
    ref = engine.render(p, notes, controllers=ctl)

    (tmp_path / "p.json").write_text(json.dumps(p.model_dump(by_alias=True, exclude_none=True)))
    (tmp_path / "n.json").write_text(json.dumps([n.model_dump() for n in notes]))
    secs = ref.shape[1] / engine.SR
    (tmp_path / "c.json").write_text(json.dumps(ctl.model_dump() if ctl else {}))
    subprocess.run([str(BIN), str(tmp_path / "p.json"), str(tmp_path / "n.json"), str(tmp_path / "o.wav"), str(secs),
                    str(engine.SR), str(tmp_path / "c.json")], check=True)
    _, out = wavfile.read(tmp_path / "o.wav")
    out = out.T.astype(np.float64)

    n = min(ref.shape[1], out.shape[1])
    err = np.sqrt(np.mean((ref[:, :n] - out[:, :n]) ** 2))
    sig = np.sqrt(np.mean(ref[:, :n] ** 2))
    err_db = 20 * np.log10(err / sig + 1e-20)
    assert err_db < -60, f"{case}: Rust differs from Python by {err_db:.1f} dB (relative RMS error)"


# ---- other sample rates: the reference renders in a subprocess (its rate is fixed at import), all cases at once

RATES = (44100, 96000)


@pytest.fixture(scope="module")
def refs_at(tmp_path_factory):
    cache = {}

    def get(sr):
        if sr not in cache:
            d = tmp_path_factory.mktemp(f"ref{sr}")
            subprocess.run([sys.executable, "-c", REF_SCRIPT, str(d)], check=True, env={**os.environ, "MCPSYNTH_SR": str(sr)},
                           cwd=Path(__file__).resolve().parent.parent)
            cache[sr] = d
        return cache[sr]
    return get


REF_SCRIPT = """
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "tests")
from test_golden import CASES
from mcpsynth import engine
from mcpsynth.notes import resolve_notes
from mcpsynth.schema import Controllers, Patch
d = Path(sys.argv[1])
for case, (patch, preview, *ctl) in CASES.items():
    ctl = Controllers.model_validate(ctl[0]) if ctl else None
    p = Patch.model_validate(patch)
    notes = resolve_notes(preview, None) if isinstance(preview, str) else resolve_notes(None, preview)
    np.save(d / f"{case}.npy", engine.render(p, notes, controllers=ctl))
    (d / f"{case}.json").write_text(json.dumps({"p": p.model_dump(by_alias=True, exclude_none=True),
        "n": [n.model_dump() for n in notes], "c": ctl.model_dump() if ctl else {}}))
"""


@pytest.mark.parametrize("sr", RATES)
@pytest.mark.parametrize("case", list(CASES))
def test_rust_matches_python_at_other_rates(case, sr, refs_at, tmp_path):
    d = refs_at(sr)
    ref = np.load(d / f"{case}.npy").astype(np.float64)
    spec = json.loads((d / f"{case}.json").read_text())
    for k, f in (("p", "p.json"), ("n", "n.json"), ("c", "c.json")):
        (tmp_path / f).write_text(json.dumps(spec[k]))
    subprocess.run([str(BIN), str(tmp_path / "p.json"), str(tmp_path / "n.json"), str(tmp_path / "o.wav"),
                    str(ref.shape[1] / sr), str(sr), str(tmp_path / "c.json")], check=True)
    out = wavfile.read(tmp_path / "o.wav")[1].T.astype(np.float64)
    n = min(ref.shape[1], out.shape[1])
    err_db = 20 * np.log10(np.sqrt(np.mean((ref[:, :n] - out[:, :n]) ** 2)) / np.sqrt(np.mean(ref[:, :n] ** 2)) + 1e-20)
    assert err_db < -60, f"{case} at {sr} Hz: Rust differs from Python by {err_db:.1f} dB"
