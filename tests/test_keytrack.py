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
    r = kt.fit(STRING, _notes(truth), shape="line")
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


def test_a_v_shaped_curve_comes_back():
    """More stiffness at both ends of the keyboard (a piano's wound bass and its treble): a line can't follow it."""
    truth = {**STRING, "modulation": [{"source": "key", "target": "osc1.stiffness", "amount": 1,
                                       "curve": [[-2, 0.3], [-0.5, 0.0], [1.5, 0.3]]}]}
    r = kt.fit(STRING, _notes(truth))
    rep = r["report"]
    assert rep["shape"] == "curve"
    route = next(x for x in r["routes"] if x["target"] == "osc1.stiffness")
    ys = dict((x, y) for x, y in route["curve"])
    ends, middle = (ys[min(ys)] + ys[max(ys)]) / 2, min(ys.values())
    assert ends - middle > 0.12, route  # a V, not a line
    w, a = np.array(rep["wanted"]["stretch_oct"]), np.array(rep["achieved"]["stretch_oct"])
    assert np.abs(a - w).max() < 0.4 * np.abs(w).max() + 0.1, rep
