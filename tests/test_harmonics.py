"""Harmonics from recordings: a physical string with known settings is fitted back from its own notes."""
import json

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
