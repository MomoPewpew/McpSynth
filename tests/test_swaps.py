"""Swap rounds: ingredients swapped between a recording and a patch, and the saved prediction checked afterwards."""
import numpy as np
import pytest

from mcpsynth import abtest, engine, swaps
from mcpsynth.schema import Note, Patch

SR = engine.SR


def _patch(cutoff, vib=0.0):
    p = {"name": "t", "oscillators": [{"type": "va", "wave": "saw"}],
         "filters": [{"type": "lowpass", "cutoff_hz": cutoff}],
         "envelopes": {"amp": {"attack_s": 0.05, "sustain": 1.0, "release_s": 0.1}},
         "fx": [{"type": "reverb", "mix": 0.3}]}
    if vib:
        p["lfos"] = [{"shape": "sine", "rate_hz": 5}]
        p["modulation"] = [{"source": "lfo1", "target": "pitch", "amount": vib}]
    return p


def _notes(patch, keys, secs=1.6):
    return [{"audio": np.asarray(engine.render(Patch.model_validate(patch), [Note(note=k, dur=secs, vel=0.8)]), float),
             "key": k, "vel": 0.8} for k in keys]


def test_every_swap_is_made_and_the_rebuild_is_the_recording(tmp_path):
    rec = _notes(_patch(2500, vib=0.3), [57, 64])
    r = swaps.build(_patch(900), rec, tmp_path, dur_s=1.2)
    assert set(r["paths"]) == set(swaps.SWAPS) and (tmp_path / "original.wav").is_file()
    s = r["score"]
    assert s["rebuild"] < 0.15 < s["synth"]  # the control is the recording; the patch is far from it
    assert s["synth_real-levels"] < s["synth"]  # the recording's levels bring a duller patch closer
    st = r["stats"][0]
    assert st["pitch_sd_cents"] > 5 * max(st["synth_pitch_sd_cents"], 0.5)  # the vibrato is seen on one side only


def test_only_some_swaps_keep_the_control_and_the_anchor(tmp_path):
    r = swaps.build(_patch(900), _notes(_patch(2500), [60]), tmp_path, dur_s=1.2, only=["real_mono"])
    assert set(r["paths"]) == {"rebuild", "synth", "real_mono"}
    with pytest.raises(ValueError, match="unknown swaps"):
        swaps.build(_patch(900), _notes(_patch(2500), [60]), tmp_path, only=["body"])


def test_notes_shorter_than_the_round_are_refused(tmp_path):
    with pytest.raises(ValueError, match="don.t hold for dur_s"):
        swaps.build(_patch(900), _notes(_patch(2500), [60], secs=0.5), tmp_path, dur_s=2.0)


def test_the_space_is_left_out_unless_kept():
    p = _patch(900)
    p["modulation"] = [{"source": "lfo1", "target": "fx1.mix", "amount": 0.2}]
    d = swaps.dry(p)
    assert d["fx"] == [] and d["modulation"] == [] and p["fx"]


def test_the_prediction_is_scored_against_the_tiers():
    tiers = [{"tier": "S", "examples": [{"label": "a"}]}, {"tier": "A", "examples": [{"label": "b"}, {"label": "c"}]},
             {"tier": "B", "examples": [{"label": "d"}]}]
    got = abtest.prediction({"score": {"a": 0.1, "b": 0.5, "c": 0.9, "d": 0.7}}, tiers)
    # pairs across tiers: a-b a-c a-d b-d c-d; only c-d is out of order
    assert got["pairs"] == 5 and got["agreed"] == 4
    assert abtest.prediction({"score": {"a": 1.0, "d": 1.0}}, tiers)["agreed"] == 0.5  # a tie counts half
