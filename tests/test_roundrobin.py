"""Synthesis round robins: independent per-note randoms, the directions hits vary in, and a round trip (a patch
with known random ranges is fitted back from its own hits)."""
import numpy as np

from mcpsynth import engine
from mcpsynth import roundrobin as rr
from mcpsynth.schema import Note, Patch

PLUCK = {"oscillators": [{"type": "va", "wave": "saw"}],
         "filters": [{"type": "lowpass", "cutoff_hz": 1500, "resonance": 0.1}],
         "envelopes": {"amp": {"attack_s": 0.002, "decay_s": 0.5, "sustain": 0.0, "release_s": 0.2}}}


def test_the_three_note_randoms_are_independent_per_note():
    p = Patch.model_validate({**PLUCK, "modulation": [{"source": s, "target": f"osc1.level", "amount": 0}
                                                      for s in rr.SOURCES]})
    assert p  # all three are valid sources
    from mcpsynth.engine import TAG_NOTE_RANDOM
    from mcpsynth.rand import hash_uniform
    r = np.array([hash_uniform(0, TAG_NOTE_RANDOM, o, np.arange(3)) for o in range(1000)])
    c = np.corrcoef(r.T)
    assert np.abs(c[np.triu_indices(3, 1)]).max() < 0.1


def test_one_shared_direction_is_found_and_noise_below_hearing_is_not():
    rng = np.random.default_rng(1)
    t = rng.uniform(-1, 1, 12)
    F = np.stack([-30 + 4 * t, 0.3 * rng.standard_normal(12), 9.5 - 0.1 * t, 0.02 * rng.standard_normal(12),
                  -9 + 0.05 * rng.standard_normal(12), 0.3 * rng.standard_normal(12)], 1)
    dirs, std, ok = rr.components(F)
    assert len(dirs) == 1 and ok.all()
    v = dirs[0] * np.sign(dirs[0][0])
    assert abs(v[0] - 4) < 1.0 and abs(v[2] + 0.1) < 0.04  # louder goes with darker, at the recorded sizes
    assert rr.components(F, base_std=np.array([5.0, 0, 0.2, 0, 0, 0]))[0] == []  # the patch already varies that much


def test_round_trip_recovers_a_known_spread():
    truth = {**PLUCK, "modulation": [{"source": "note_random", "target": "amp.level", "amount": 6},
                                     {"source": "note_random", "target": "filter1.cutoff", "amount": 0.6}]}
    hits = rr._render_hits(truth, 57, 0.8, 0.4, 14)
    r = rr.fit(PLUCK, hits, 57)
    rep = r["report"]
    assert rep["directions"] == 1, rep
    assert {x["target"] for x in r["routes"]} >= {"amp.level", "filter1.cutoff"}, r["routes"]
    for f in ("level_db", "bright_oct"):
        assert 0.6 < rep["patch_spread"][f] / rep["recorded_spread"][f] < 1.6, rep
    y = engine.render(Patch.model_validate(r["patch"]), [Note(note=57, dur=0.5)])
    assert np.isfinite(y).all()
