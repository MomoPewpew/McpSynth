"""Harmonics from recordings: a physical string with known settings is fitted back from its own notes."""
import json

import numpy as np
import pytest

from mcpsynth import harmonics as hm
from mcpsynth.engine import SR
from mcpsynth.schema import Note, Patch
from mcpsynth.studio import _render_fast

TRUTH = {"oscillators": [{"type": "physical", "model": "string", "exciter": "hammer", "hardness": 0.75,
                          "brightness": 0.5, "position": 0.14, "decay_s": 6.0, "level_db": -6}],
         "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 0.6, "sustain": 0.6, "release_s": 0.1}}}


def test_a_string_comes_back_from_its_harmonics():
    keys = [48, 72]
    notes = {k: _render_fast(Patch.model_validate(TRUTH), [Note(note=k, start=0, dur=hm.HOLD_S, vel=0.8)], 120.0,
                             None)[:, :int(hm.STEP_S * SR)] for k in keys}
    start = json.loads(json.dumps(TRUTH))
    start["oscillators"][0].update(hardness=0.3, brightness=0.9, position=0.3)
    r = hm.fit(start, notes, effort="quick")
    rep = r["report"]
    assert rep["score_after"] < 0.5 * rep["score_before"], rep
    assert rep["score_after"] < 2.0, rep


def test_a_held_notes_filter_comes_back():
    def saw(cutoff, res):
        return {"oscillators": [{"type": "va", "wave": "saw"}],
                "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": cutoff, "resonance": res}],
                "envelopes": {"amp": {"attack_s": 0.3, "decay_s": 0.5, "sustain": 0.8, "release_s": 0.3}}}
    notes = {k: _render_fast(Patch.model_validate(saw(1800, 0.5)), [Note(note=k, dur=2.0, vel=0.8)], 120.0, None)
             for k in (48, 60, 72)}
    rep = hm.fit(saw(6000, 0.1), notes, effort="quick")["report"]
    assert rep["held"] and abs(rep["settings_after"]["filter1.cutoff_hz"] - 1800) < 150, rep["settings_after"]
    assert rep["score_after"] < 1.0


def test_a_bow_is_sent_to_match_excitation():
    bow = {"oscillators": [{"type": "physical", "model": "string", "exciter": "friction"}]}
    with pytest.raises(ValueError, match="match_excitation"):
        hm.fit(bow, {60: np.zeros((2, SR))}, effort="quick")
