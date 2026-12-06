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
    ([{"source": "lfo1", "target": "fx1.mix", "amount": 0.2}], [], "free-running LFOs"),
    ([{"source": "macro1", "target": "fx2.mix", "amount": 0.2}], [{"name": "S"}], "no modulatable parameters"),
    ([{"source": "macro1", "target": "fx1.drive", "amount": 1}], [{"name": "S"}], "supports ['decay', 'mix', 'shimmer']"),
])
def test_invalid(mods, macros, msg):
    extra = {"lfos": [{"retrigger": True}]} if mods[0]["source"] == "lfo1" else {}  # per-note: not on effects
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


def test_via_validation():
    with pytest.raises(ValueError, match="unknown source 'lfo3'"):
        patch([], [{"source": "velocity", "target": "amp.level", "amount": -6, "via": "lfo3"}])
    with pytest.raises(ValueError, match="effect targets can only be scaled by macros"):
        patch([{"name": "S"}], [{"source": "macro1", "target": "fx1.mix", "amount": 0.2, "via": "velocity"}])
    p = patch([{"name": "S", "value": 0.5}], [{"source": "macro1", "target": "fx1.mix", "amount": 0.4, "via": "macro1"}])
    assert p.effective_fx()[0].mix == pytest.approx(0.3 + 0.4 * 0.5 * 0.5)


def test_knob_check_flags_problems():
    from mcpsynth import studio
    from mcpsynth.notes import resolve_notes
    # a knob that adds 30 dB of level must be flagged as clipping and much louder at 1; at 0 it's the designed sound
    p = patch([{"name": "Boom", "value": 0.0}], [{"source": "macro1", "target": "amp.level", "amount": 30}], fx=[])
    r = studio.render_patch(p.model_dump(by_alias=True), preview="single", image=False)
    lines = r["knob_check"]
    assert len(lines) == 1 and lines[0].startswith("Boom at 1:")
    assert "CLIPS" in lines[0] and "much louder" in lines[0]
    # the mod wheel is checked too when it's routed
    p2 = patch([], [{"source": "mod_wheel", "target": "amp.level", "amount": -40}], fx=[])
    lines = studio.render_patch(p2.model_dump(by_alias=True), preview="single", image=False)["knob_check"]
    assert lines[0].startswith("mod_wheel at 1:") and "NEARLY SILENT" in lines[0]
