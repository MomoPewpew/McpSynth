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


def _violin(table=None, **kw):
    o = {"type": "physical", "model": "string", "exciter": "friction", "decay_s": 10, "brightness": 0.8,
         "position": 0.07, "hardness": 0.7, "body": "violin", "body_mix": 0.65, **kw}
    if table:
        o["excitation"] = table
    return {"name": "v", "oscillators": [o],
            "envelopes": {"amp": {"attack_s": 0.05, "decay_s": 1.0, "sustain": 0.9, "release_s": 0.3}}}


def test_a_bow_gets_a_smooth_trend_per_key():
    """A friction bow's table is each key's smooth trend: a known smooth tilt comes back (within a few dB, the
    note's energy kept), and the fitted patch's harmonic levels follow the recording's better."""
    # smooth in log harmonic number: +3 dB per octave of harmonics at 60, -3 at 76
    truth = _violin([{"key": 60, "points": [[1, -6], [2, -3], [4, 0], [8, 3], [16, 6]]},
                     {"key": 76, "points": [[1, 4], [2, 1], [4, -2], [8, -5], [16, -8]]}])
    keys = [60, 76]
    takes = excitation._render_takes(truth, keys, 0.6, 5)
    notes = {}
    for k in keys:  # the "recording": the typical take (the rosin noise now and then flips a note's vibration)
        med = excitation._bow_avg(takes[k], 440 * 2 ** ((k - 69) / 12), None)
        def off(x):
            lv = excitation.bow_levels(x.mean(0), 440 * 2 ** ((k - 69) / 12))
            return np.mean([abs(lv[j] - med[j]) for j in med if j in lv and j <= 12])
        notes[k] = min(takes[k], key=off)
    r = excitation.fit(_violin(), notes, vel=0.6)
    tab = {e["key"]: dict((round(p[0]), p[1]) for p in e["points"]) for e in r["patch"]["oscillators"][0]["excitation"]}
    # the shape: the slope between harmonics 2 and 8 has the truth's sign and size (energy normalisation shifts all)
    assert abs((tab[60][16] - tab[60][2]) - 9) < 3, tab[60]
    assert abs((tab[76][16] - tab[76][2]) - (-9)) < 3, tab[76]
    for row in r["keys"]:
        assert row["after"] >= row["before"] - 0.01, row


def test_hammers_and_bows_are_fitted_apart():
    both = {**_piano(), "oscillators": [_piano()["oscillators"][0], _violin()["oscillators"][0]]}
    with pytest.raises(ValueError):
        excitation.fit(both, {60: np.zeros((2, 100))})


def _trumpet(table=None):
    o = {"type": "physical", "model": "tube", "exciter": "lips", "brightness": 1, "hardness": 0.3, "position": 0,
         "breath_noise": 0.05, "tongue": 1}
    if table:
        o["excitation"] = table
    return {"name": "t", "oscillators": [o],
            "envelopes": {"amp": {"attack_s": 0.01, "sustain": 1.0, "release_s": 0.1}}}


TUBE_TABLE = [
    {"key": 60, "vel": 0.3, "points": [[1, 3], [2, -6], [3, -14], [4, -20], [8, -30]]},
    {"key": 72, "vel": 0.3, "points": [[1, 2], [2, -10], [3, -18], [8, -30]]},
    {"key": 60, "vel": 0.8, "points": [[1, -4], [2, 3], [3, -5], [4, 4], [6, -8], [8, -12]],
     "onset": [[6, 0, -8, -14, -18, -18], [6, 0, -6, -12, -16, -16], [4, 0, -3, -6, -8, -8], [1, 0, 0, -2, -3, -3],
               [0, 0, 0, 0, 0, 0]]},
    {"key": 72, "vel": 0.8, "points": [[1, 0], [2, -5], [3, 4], [8, -9]]}]


def test_a_tubes_layers_are_checked():
    studio.parse_patch(_trumpet(TUBE_TABLE))
    for bad in ([{**TUBE_TABLE[0], "onset": [[0, 0]] * 5}], [{**TUBE_TABLE[0], "onset": [[0] * 5] * 4}],
                [TUBE_TABLE[0], {"key": 72, "points": [[1, 0]]}], [TUBE_TABLE[1], TUBE_TABLE[0]],
                [{"key": 60, "vel": v / 10, "points": [[1, 0]]} for v in range(5)]):
        with pytest.raises(studio.PatchError):
            studio.parse_patch(_trumpet(bad))
    with pytest.raises(studio.PatchError):  # only tubes have loudness layers and onsets
        studio.parse_patch(_piano([{"key": 60, "vel": 0.5, "points": [[1, 0]]}]))


def test_a_tubes_levels_loudness_and_bloom_are_recovered():
    pv = Patch.model_validate(_trumpet(TUBE_TABLE))
    layers = {v: {k: np.asarray(studio._render_fast(pv, [Note(note=k, start=0, dur=2.3, vel=v)], 120.0, None), float)
                  for k in (60, 72)} for v in (0.3, 0.8)}
    r = excitation.fit_blown(_trumpet(), layers)
    for row in r["keys"]:
        assert row["after"] > 0.99, row
    got = {(e["key"], e["vel"]): e for e in r["patch"]["oscillators"][0]["excitation"]}
    for e in TUBE_TABLE:  # the same shape, whatever its level
        g = dict((round(a), b) for a, b in got[e["key"], e["vel"]]["points"])
        d = [g[k] - v for k, v in e["points"][:4] if k in g]
        assert np.ptp(d) < 2.5, (e["key"], e["vel"], d)
    bloom = np.array(got[60, 0.8]["onset"])
    assert bloom[1][0] - bloom[1][3] > 10 and abs(bloom[4][0] - bloom[4][3]) < 4


def test_a_tube_with_a_hammer_is_refused():
    both = _trumpet()
    both["oscillators"].append(_piano()["oscillators"][0])
    with pytest.raises(ValueError, match="one kind"):
        excitation.fit_blown(both, {0.8: {60: np.zeros((2, 100))}})


def test_a_bows_held_levels_come_back_without_a_fitted_start():
    truth = _violin([{"key": 60, "vel": 0.8, "points": [[1, -6], [2, 3], [3, -4], [4, 2], [8, -3]]},
                     {"key": 72, "vel": 0.8, "points": [[1, 2], [2, -5], [3, 3], [8, -6]]}], bow_noise=0.0)
    pv = Patch.model_validate(truth)
    layers = {0.8: {k: np.asarray(studio._render_fast(pv, [Note(note=k, start=0, dur=2.3, vel=0.8)], 120.0, None), float)
                    for k in (60, 72)}}
    r = excitation.fit_blown(_violin(bow_noise=0.2), layers)
    got = {e["key"]: e for e in r["patch"]["oscillators"][0]["excitation"]}
    for e in truth["oscillators"][0]["excitation"]:
        assert "onset" not in got[e["key"]] and got[e["key"]]["vel"] == 0.8
        g = dict((round(a), b) for a, b in got[e["key"]]["points"])
        d = [g[k] - v for k, v in e["points"][:4] if k in g]
        assert np.ptp(d) < 3, (e["key"], d)
    assert r["patch"]["oscillators"][0]["bow_noise"] == 0.2  # measured without it, kept in the patch
