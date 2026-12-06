"""Macros: knob positions as modulation sources (voice targets and effect parameters)."""
import numpy as np
import pytest

from mcpsynth import engine
from mcpsynth.schema import Note, Patch

BASE = {"oscillators": [{"type": "va", "wave": "saw", "random_phase": False}],
        "fx": [{"type": "reverb", "decay_s": 2, "mix": 0.3}, {"type": "eq"}]}


def patch(macros, mods, **kw):
    return Patch.model_validate({**BASE, "macros": macros, "modulation": mods, **kw})


@pytest.mark.parametrize("mods,macros,msg", [
    ([{"source": "macro1", "target": "fx1.mix", "amount": 0.2}], [], "define it in 'macros' first"),
    ([{"source": "lfo1", "target": "fx1.mix", "amount": 0.2}], [], "only macro sources"),
    ([{"source": "macro1", "target": "fx2.mix", "amount": 0.2}], [{"name": "S"}], "no modulatable parameters"),
    ([{"source": "macro1", "target": "fx1.drive", "amount": 1}], [{"name": "S"}], "supports ['decay', 'mix']"),
])
def test_invalid(mods, macros, msg):
    extra = {"lfos": [{}]} if mods[0]["source"] == "lfo1" else {}
    with pytest.raises(ValueError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        patch(macros, mods, **extra)


def test_effective_fx_adds_and_clamps():
    p = patch([{"name": "Space", "value": 0.5}],
              [{"source": "macro1", "target": "fx1.mix", "amount": 2.0},
               {"source": "macro1", "target": "fx1.decay", "amount": 6}])
    rv = p.effective_fx()[0]
    assert rv.mix == 1.0  # 0.3 + 1.0, clamped
    assert rv.decay_s == pytest.approx(5.0)  # 2 + 3
    assert p.fx[0].mix == 0.3  # the patch itself is unchanged


def test_macro_value_changes_the_render():
    def rms(v):
        p = patch([{"name": "Dark", "value": v}], [{"source": "macro1", "target": "amp.level", "amount": -12}], fx=[])
        x = engine.render(p, [Note(note=57, dur=0.5)])
        return np.sqrt(np.mean(x[:, 2400:12000] ** 2))
    assert 20 * np.log10(rms(1.0) / rms(0.0)) == pytest.approx(-12, abs=0.1)
