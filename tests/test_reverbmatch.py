import numpy as np

from mcpsynth import reverbmatch as rm

DOOR = {"name": "door", "oscillators": [
    {"type": "noise", "color": "pink", "level_db": -6,
     "amp_env": {"attack_s": 0.001, "decay_s": 0.06, "sustain": 0.0, "release_s": 0.05}},
    {"type": "va", "wave": "sine", "semitones": -24, "level_db": -3,
     "amp_env": {"attack_s": 0.001, "decay_s": 0.12, "sustain": 0.0, "release_s": 0.05}}],
    "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 1.0, "sustain": 1.0, "release_s": 0.05}}}


def test_a_known_reverb_comes_back():
    truth = {**DOOR, "fx": [{"type": "reverb", "decay_s": 2.2, "size": 0.8, "predelay_ms": 25,
                             "damping_hz": 4000, "width": 1.0, "mix": 0.45}]}
    r = rm.fit(DOOR, rm.render(truth, 48, 1.0, 0.5, 3.5), 48, 1.0, 0.5)
    rv = r["report"]["reverb"]
    assert abs(np.log(rv["decay_s"] / 2.2)) < 0.15 and abs(rv["mix"] - 0.45) < 0.1
    assert r["report"]["distance"]["after"] < 0.3 * r["report"]["distance"]["dry"]


def test_a_dry_recording_gets_no_reverb():
    r = rm.fit(DOOR, rm.render(DOOR, 48, 1.0, 0.5, 3.5), 48, 1.0, 0.5)
    assert any("dry" in n for n in r["report"]["notes"])


def test_limits_hold():
    truth = {**DOOR, "fx": [{"type": "reverb", "decay_s": 3.0, "size": 0.8, "predelay_ms": 40, "mix": 0.7}]}
    r = rm.fit(DOOR, rm.render(truth, 48, 1.0, 0.5, 3.5), 48, 1.0, 0.5, max_decay_s=0.8, max_mix=0.4,
               max_predelay_ms=20)
    rv = r["report"]["reverb"]
    if rv:
        assert rv["decay_s"] <= 0.8 + 1e-6 and rv["mix"] <= 0.4 + 1e-6 and rv["predelay_ms"] <= 20 + 1e-6
