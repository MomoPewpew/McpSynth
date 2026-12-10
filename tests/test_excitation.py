"""Commuted excitation: the schema's checks and match_excitation's round trip on a known table."""
import json

import numpy as np
import pytest

from mcpsynth import excitation, studio
from mcpsynth.schema import Note, Patch


def _piano(table=None):
    o = {"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 6, "stiffness": 0.4,
         "position": 0.12, "strings": 2, "hardness": 0.6}
    if table:
        o["excitation"] = table
    return {"name": "p", "oscillators": [o],
            "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 1.0, "sustain": 1.0, "release_s": 0.3}}}


def test_excitation_is_checked():
    with pytest.raises(studio.PatchError):
        studio.parse_patch({**_piano(), "oscillators": [{**_piano()["oscillators"][0], "exciter": "pluck",
                                                         "excitation": [{"key": 60, "points": [[1, 0]]}]}]})
    with pytest.raises(studio.PatchError):
        studio.parse_patch(_piano([{"key": 60, "points": [[2, 0], [1, 3]]}]))
    with pytest.raises(studio.PatchError):
        studio.parse_patch(_piano([{"key": 60, "points": [[1, 0]]}, {"key": 48, "points": [[1, 0]]}]))


def test_a_known_pattern_is_recovered():
    truth = _piano([{"key": 36, "points": [[1, -10], [2, 4], [3, -6], [5, 6], [6, -12], [9, 3], [12, -8]]},
                    {"key": 60, "points": [[1, 2], [2, -8], [3, 5], [4, -4], [6, 4]]}])
    keys = [36, 48, 60]
    pv = Patch.model_validate(truth)
    notes = {}
    for k in keys:
        y = studio._render_fast(pv, [Note(note=k, start=0, dur=0.6, vel=0.6)], 120.0, None)
        notes[k] = np.asarray(y[:, :int(0.8 * 48000)], float)
    r = excitation.fit(_piano(), notes, vel=0.6)
    for row in r["keys"]:
        assert row["after"] > max(row["before"], 0.95), row
    assert r["patch"]["oscillators"][0]["excitation"][0]["key"] == 36
    for k in keys:  # every key renders finite at every velocity
        for v in (0.1, 1.0):
            y = studio._render_fast(Patch.model_validate(r["patch"]), [Note(note=k, start=0, dur=0.3, vel=v)],
                                    120.0, None)
            assert np.isfinite(y).all()


def test_no_hammer_is_an_error():
    with pytest.raises(ValueError):
        excitation.fit({"name": "s", "oscillators": [{"type": "va"}]}, {60: np.zeros((2, 100))})


def test_panned_hammers_are_fitted_to_their_own_channel():
    left = {**_piano()["oscillators"][0], "pan": -1.0}
    right = {**_piano()["oscillators"][0], "pan": 1.0, "position": 0.2}
    twin = {**_piano(), "oscillators": [left, right]}
    pv = Patch.model_validate(twin)
    notes = {}
    for k in (40, 52):
        y = np.asarray(studio._render_fast(pv, [Note(note=k, start=0, dur=0.6, vel=0.6)], 120.0, None), float)
        notes[k] = y[:, :int(0.8 * 48000)][::-1].copy()  # the channels swapped: each side must take the other's
    r = excitation.fit(twin, notes, vel=0.6)
    assert {row["channel"] for row in r["keys"]} == {"left", "right"}
    for row in r["keys"]:
        assert row["after"] >= row["before"] - 0.01, row
    o = r["patch"]["oscillators"]
    assert o[0]["excitation"] != o[1]["excitation"]
