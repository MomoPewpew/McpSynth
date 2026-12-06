"""MPE: per-note pressure, slide and bend curves on notes, and the slide source."""
import numpy as np
import pytest
from pydantic import ValidationError

from mcpsynth import engine
from mcpsynth.schema import Controllers, Note, Patch

SR = engine.SR
SINE = {"oscillators": [{"type": "va", "wave": "sine", "random_phase": False}],
        "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0}}}


def peak_hz(x):
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 18))
    return np.argmax(sp) * SR / (1 << 18)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def test_bend_curve_moves_pitch_linearly_and_holds():
    p = Patch.model_validate(SINE)
    x = engine.render(p, [Note(note=57, dur=2, bend=[[0.5, 0], [1.0, 12]])])[0]
    assert abs(peak_hz(x[int(0.1 * SR):int(0.4 * SR)]) - 220) < 1  # held at the first point before it
    assert abs(peak_hz(x[int(1.2 * SR):int(1.9 * SR)]) - 440) < 1  # held at the last after it
    # halfway along the line: 6 semitones up
    assert abs(peak_hz(x[int(0.74 * SR):int(0.76 * SR)]) - 220 * 2 ** 0.5) < 15


def test_pressure_is_per_note():
    p = Patch.model_validate({**SINE, "modulation": [{"source": "aftertouch", "target": "amp.level", "amount": -40}]})
    a = engine.render(p, [Note(note=60, dur=1), Note(note=72, dur=1)])[0]
    b = engine.render(p, [Note(note=60, dur=1, pressure=[[0, 1]]), Note(note=72, dur=1)])[0]
    seg = slice(int(0.3 * SR), int(0.8 * SR))
    assert rms(b[seg]) / rms(a[seg]) == pytest.approx(2 ** -0.5, abs=0.02)


def test_note_pressure_and_keyboard_aftertouch_take_the_higher():
    p = Patch.model_validate({**SINE, "modulation": [{"source": "aftertouch", "target": "amp.level", "amount": -20}]})
    seg = slice(int(0.3 * SR), int(0.8 * SR))
    lvl = lambda notes, at: rms(engine.render(p, notes, controllers=Controllers(aftertouch=at))[0][seg])
    base = lvl([Note(note=60, dur=1)], 0.0)
    assert lvl([Note(note=60, dur=1, pressure=[[0, 0.25]])], 0.5) / base == pytest.approx(10 ** (-10 / 20), rel=0.01)
    assert lvl([Note(note=60, dur=1, pressure=[[0, 1.0]])], 0.5) / base == pytest.approx(10 ** (-20 / 20), rel=0.01)


def test_slide_source():
    p = Patch.model_validate({**SINE, "modulation": [{"source": "slide", "target": "pitch", "amount": 12}]})
    x = engine.render(p, [Note(note=57, dur=1, slide=[[0, 1]])])[0]
    assert abs(peak_hz(x[int(0.2 * SR):int(0.8 * SR)]) - 440) < 1
    x = engine.render(p, [Note(note=57, dur=1)], controllers=Controllers(slide=1))[0]
    assert abs(peak_hz(x[int(0.2 * SR):int(0.8 * SR)]) - 440) < 1


def test_mono_expression_follows_the_sounding_note():
    # legato: the second note's bend applies while it sounds; back on the first, the first's curve again
    p = Patch.model_validate({**SINE, "voice": {"mode": "legato"}})
    x = engine.render(p, [Note(note=57, dur=2, bend=[[0, 1]]), Note(note=64, start=0.5, dur=0.5, bend=[[0, -1]])])[0]
    assert abs(peak_hz(x[int(0.1 * SR):int(0.45 * SR)]) - 220 * 2 ** (1 / 12)) < 1.5
    assert abs(peak_hz(x[int(0.6 * SR):int(0.95 * SR)]) - 329.63 * 2 ** (-1 / 12)) < 1.5
    assert abs(peak_hz(x[int(1.2 * SR):int(1.9 * SR)]) - 220 * 2 ** (1 / 12)) < 1.5


def test_arp_ignores_curves():
    p = Patch.model_validate({**SINE, "arp": {"mode": "up", "rate": "1/8"}})
    a = engine.render(p, [Note(note=60, dur=1), Note(note=64, dur=1)])
    b = engine.render(p, [Note(note=60, dur=1, bend=[[0, 5]]), Note(note=64, dur=1)])
    assert np.array_equal(a, b)


@pytest.mark.parametrize("bad", [
    {"pressure": [[0, 1.5]]}, {"slide": [[0.5, 0.2], [0.5, 0.3]]}, {"bend": [[0, 100]]}, {"pressure": []},
    {"bend": [[-1, 0]]},
])
def test_curve_validation(bad):
    with pytest.raises(ValidationError):
        Note(note=60, **bad)


# ---- release velocity

def test_release_velocity_sets_release_time():
    p = Patch.model_validate({**SINE, "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 1.0}},
                              "modulation": [{"source": "release_velocity", "target": "amp_env.release", "amount": -2}]})
    tail = lambda rv: rms(engine.render(p, [Note(note=60, dur=0.5, release_vel=rv)])[0][int(0.7 * SR):int(0.8 * SR)])
    normal, fast, slow = tail(0.5), tail(1.0), tail(0.0)
    assert fast < normal * 0.2 and slow > normal * 1.5
    # keys held: no effect, whatever the release velocity
    held = lambda rv: rms(engine.render(p, [Note(note=60, dur=0.5, release_vel=rv)])[0][int(0.2 * SR):int(0.4 * SR)])
    assert held(1.0) == pytest.approx(held(0.0))


def test_release_velocity_source_is_zero_until_key_up():
    p = Patch.model_validate({**SINE, "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 2.0}},
                              "modulation": [{"source": "release_velocity", "target": "pitch", "amount": 12}]})
    x = engine.render(p, [Note(note=57, dur=0.5, release_vel=1.0)])[0]
    assert abs(peak_hz(x[int(0.1 * SR):int(0.45 * SR)]) - 220) < 1
    assert abs(peak_hz(x[int(0.55 * SR):int(0.9 * SR)]) - 440) < 1


@pytest.mark.parametrize("route", [
    {"source": "release_velocity", "target": "amp_env.attack", "amount": 1},
    {"source": "release_velocity", "target": "env1.release", "amount": 1, "via": "velocity"},
])
def test_release_velocity_only_reaches_release_times(route):
    with pytest.raises(ValidationError):
        Patch.model_validate({**SINE, "envelopes": {"amp": {}, "env1": {}}, "modulation": [route]})
