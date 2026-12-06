"""Oscillator interactions: FM feedback, cross FM, ring mod, hard sync."""
import numpy as np
import pytest

from mcpsynth import engine
from mcpsynth.schema import Note, Patch

NOTE = [Note(note=57, start=0, dur=1.2, vel=1)]
SUSTAIN = {"amp": {"attack_s": 0.001, "sustain": 1}}


def render(oscs, **kw):
    return engine.render(Patch.model_validate({"oscillators": oscs, "envelopes": SUSTAIN, **kw}), NOTE)[0][4800:52800]


def harmonics_db(x, f, ks):
    X = np.abs(np.fft.rfft(x * np.blackman(len(x))))
    h = [X[int(round(f * k)) - 3:int(round(f * k)) + 4].max() for k in ks]
    return 20 * np.log10(np.array(h) / h[0])


def off_harmonic_db(x, f):
    """Energy away from f's harmonics (and DC), relative to the total: aliasing."""
    X = np.abs(np.fft.rfft(x * np.blackman(len(x)))) ** 2
    harm = np.zeros(len(X), bool)
    for k in range(int(24000 / f) + 1):
        c = int(round(k * f))
        harm[max(c - 6, 0):c + 7] = True
    return 10 * np.log10(X[~harm].sum() / X.sum())


@pytest.mark.parametrize("field", ["fm_from", "ring_with", "sync_to"])
def test_sources_must_be_earlier(field):
    with pytest.raises(ValueError, match="earlier oscillator"):
        Patch.model_validate({"oscillators": [{"type": "va", field: 1}]})
    with pytest.raises(ValueError, match="earlier oscillator"):
        Patch.model_validate({"oscillators": [{"type": "va"}, {"type": "va", field: 3}]})
    with pytest.raises(ValueError, match="is noise"):
        Patch.model_validate({"oscillators": [{"type": "noise"}, {"type": "va", field: 1}]})


def test_sync_rules_and_targets():
    with pytest.raises(ValueError, match="va and wavetable"):
        Patch.model_validate({"oscillators": [{"type": "va"}, {"type": "fm", "sync_to": 1}]})
    with pytest.raises(ValueError, match="itself synced"):
        Patch.model_validate({"oscillators": [{"type": "va"}, {"type": "va", "sync_to": 1}, {"type": "va", "sync_to": 2}]})
    with pytest.raises(ValueError, match="supports"):  # oscN.fm needs fm_from
        Patch.model_validate({"oscillators": [{"type": "va"}], "modulation": [{"source": "velocity", "target": "osc1.fm", "amount": 1}]})
    Patch.model_validate({"oscillators": [{"type": "fm"}, {"type": "va", "fm_from": 1, "ring_with": 1}],
                          "modulation": [{"source": "velocity", "target": "osc2.fm", "amount": 1},
                                         {"source": "velocity", "target": "osc2.ring", "amount": -0.5},
                                         {"source": "velocity", "target": "osc1.feedback", "amount": 0.2}]})


def test_feedback_turns_a_sine_into_a_saw():
    clean = harmonics_db(render([{"type": "fm", "index": 0, "random_phase": False}]), 220, [1, 2, 3])
    fed = harmonics_db(render([{"type": "fm", "index": 0, "feedback": 0.6, "random_phase": False}]), 220, [1, 2, 3])
    assert clean[1] < -80 and -10 < fed[1] < -4 and -16 < fed[2] < -8  # a saw: -6, -9.5 dB


def test_ring_mod_makes_sum_and_difference():
    # 440 x 220 Hz sines = 220 + 660 Hz, nothing at 440
    x = render([{"type": "va", "wave": "sine", "semitones": 12, "audible": False, "random_phase": False},
                {"type": "va", "wave": "sine", "ring_with": 1, "random_phase": False}])
    h = harmonics_db(x, 220, [1, 2, 3])
    assert abs(h[2]) < 1 and h[1] < -60


def test_silent_modulator_is_silent():
    a = render([{"type": "va", "wave": "sine", "audible": False}, {"type": "va", "wave": "saw", "fm_from": 1, "fm_amount": 0}])
    b = render([{"type": "va", "wave": "saw", "random_phase": True}], seed=0)
    assert np.sqrt(np.mean(a ** 2)) == pytest.approx(np.sqrt(np.mean(b ** 2)), rel=0.02)


@pytest.mark.parametrize("semitones", [-3.2, 9.3, 20.7])
def test_hard_sync_is_band_limited(semitones):
    # a synced oscillator repeats at the source's frequency: energy between those harmonics is aliasing
    # (naive restarts: about -35 dB at 9.3 semitones; polyBLEP + restart past the table's ripple: about -44)
    x = render([{"type": "va", "wave": "sine", "audible": False, "random_phase": False},
                {"type": "va", "wave": "saw", "semitones": semitones, "sync_to": 1, "random_phase": False}])
    assert off_harmonic_db(x, 220) < -41


def test_envelope_shape_and_target_validation():
    with pytest.raises(ValueError, match="envelopes can't modulate"):
        Patch.model_validate({"oscillators": [{"type": "va"}], "envelopes": {"env1": {}},
                              "modulation": [{"source": "env1", "target": "amp_env.attack", "amount": 1}]})
    with pytest.raises(ValueError, match="LFOs can't modulate LFO rates"):
        Patch.model_validate({"oscillators": [{"type": "va"}], "lfos": [{}, {"retrigger": True}],
                              "modulation": [{"source": "lfo1", "target": "lfo2.rate", "amount": 1}]})
    with pytest.raises(ValueError, match="free-running"):
        Patch.model_validate({"oscillators": [{"type": "va"}], "lfos": [{}],
                              "modulation": [{"source": "velocity", "target": "lfo1.rate", "amount": 1}]})
    with pytest.raises(ValueError, match="env2 is not defined"):
        Patch.model_validate({"oscillators": [{"type": "va"}],
                              "modulation": [{"source": "velocity", "target": "env2.decay", "amount": 1}]})


def test_envelope_delay_hold_loop():
    from mcpsynth.schema import Envelope
    sr = 1000
    e = Envelope(attack_s=0.1, decay_s=0.2, sustain=0.0, delay_s=0.05, hold_s=0.1, loop=True)
    x = engine.envelope_segments(e, 2000, [(0, 1500)], sr)
    assert x[40] == 0 and x[100] == pytest.approx(0.5, abs=0.02)  # delay, then halfway up the attack
    assert x[160:240].min() == pytest.approx(1.0)  # hold
    # looping: the attack comes back roughly every attack + hold + decay
    peaks = np.nonzero((x[1:-1] >= 0.999) & (np.diff(x)[:-1] >= 0))[0]
    assert len(np.unique(peaks // 100)) >= 3
    assert x[1600] < x[1499]  # released
