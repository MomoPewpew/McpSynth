"""Golden tests: the Rust real-time engine must reproduce the Python reference renderer.

Requires `cargo build --release -p mcpsynth-core` in rust/ (skipped otherwise). Patches use fixed phases
(random_phase false) and no noise, since those are random by design and differ between engines.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from mcpsynth import engine
from mcpsynth.notes import resolve_notes
from mcpsynth.schema import Patch

BIN = Path(__file__).resolve().parent.parent / "rust" / "target" / "release" / "mcpsynth-render"
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="build rust/ first: cargo build --release -p mcpsynth-core")

FP = {"random_phase": False}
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
}


@pytest.mark.parametrize("case", list(CASES))
def test_rust_matches_python(case, tmp_path):
    patch, preview = CASES[case]
    p = Patch.model_validate(patch)
    notes = resolve_notes(preview, None)
    ref = engine.render(p, notes)

    (tmp_path / "p.json").write_text(json.dumps(p.model_dump(by_alias=True, exclude_none=True)))
    (tmp_path / "n.json").write_text(json.dumps([n.model_dump() for n in notes]))
    secs = ref.shape[1] / engine.SR
    subprocess.run([str(BIN), str(tmp_path / "p.json"), str(tmp_path / "n.json"), str(tmp_path / "o.wav"), str(secs)], check=True)
    _, out = wavfile.read(tmp_path / "o.wav")
    out = out.T.astype(np.float64)

    n = min(ref.shape[1], out.shape[1])
    err = np.sqrt(np.mean((ref[:, :n] - out[:, :n]) ** 2))
    sig = np.sqrt(np.mean(ref[:, :n] ** 2))
    err_db = 20 * np.log10(err / sig + 1e-20)
    assert err_db < -60, f"{case}: Rust differs from Python by {err_db:.1f} dB (relative RMS error)"
