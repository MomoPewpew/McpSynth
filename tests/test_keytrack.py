"""Key tracking from multisampled notes: a patch with known key routes is fitted back from its own notes."""
import numpy as np

from mcpsynth import keytrack as kt
from mcpsynth.engine import SR
from mcpsynth.schema import Note, Patch
from mcpsynth.studio import _render_fast

STRING = {"oscillators": [{"type": "physical", "model": "string", "exciter": "pluck", "decay_s": 3,
                           "stiffness": 0.35, "brightness": 0.6}]}
KEYS = [36, 42, 48, 54, 60, 66, 72, 78]


def _notes(patch):
    step = 2.6
    y = _render_fast(Patch.model_validate(patch), [Note(note=k, start=i * step, dur=2.0, vel=0.8)
                                                   for i, k in enumerate(KEYS)], 120.0, None)
    L = int(step * SR)
    return {k: y[:, i * L:(i + 1) * L] for i, k in enumerate(KEYS)}


def test_known_key_routes_come_back():
    truth = {**STRING, "modulation": [{"source": "key", "target": "osc1.stiffness", "amount": 0.12},
                                      {"source": "key", "target": "osc1.decay", "amount": -0.6}]}
    r = kt.fit(STRING, _notes(truth))
    got = {x["target"]: x["amount"] for x in r["routes"]}
    assert 0.06 < got.get("osc1.stiffness", 0) < 0.2, r["routes"]
    assert -0.9 < got.get("osc1.decay", 0) < -0.35, r["routes"]
    rep = r["report"]
    for f in ("decay_oct", "stretch_oct"):
        w, a = rep["wanted_slopes"][f], rep["slopes_after"][f]
        assert abs(a - w) < 0.35 * abs(w) + 0.05, rep


def test_slopes_ignore_a_few_odd_keys():
    octs = np.linspace(-3, 3, 13)
    D = (0.5 * octs)[:, None].copy()
    D[:2, 0] += 4.0  # two bass keys in another regime
    assert abs(kt._slopes(D, octs, np.ones_like(D, bool))[0] - 0.5) < 0.05
