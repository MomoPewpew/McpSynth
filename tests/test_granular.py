"""Granular oscillator: level, grain cap, pitch snapping, release, determinism and validation."""
import numpy as np
import pytest

from mcpsynth import engine
from mcpsynth.schema import Note, Patch

SR = engine.SR


def render(osc: dict, note: int = 60, dur: float = 1.5, **patch) -> np.ndarray:
    p = Patch.model_validate({"oscillators": [{"type": "granular", **osc}],
                              "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1, "release_s": 0.05}}, **patch})
    return np.asarray(engine.render(p, [Note(note=note, start=0, dur=dur, vel=0.9)]))


@pytest.mark.parametrize("cfg", [{"density_hz": 5, "grain_ms": 200}, {"density_hz": 40}, {"density_hz": 300, "grain_ms": 50},
                                 {"density_hz": 1000, "grain_ms": 1000}])
def test_level_near_a_saw_at_any_density(cfg):
    x = render(cfg)
    rms = np.sqrt(np.mean(x[:, SR // 2:SR] ** 2))
    assert 0.03 < rms < 0.35 and np.abs(x).max() < 1.5  # a saw at the same level_db: ~0.11


def test_grain_cap_keeps_dense_long_clouds_bounded():
    x = render({"density_hz": 1000, "grain_ms": 1000, "jitter": 0})
    assert np.abs(x).max() < 1.5  # at most MAX_GRAINS overlap


def test_octave_snap_puts_energy_only_on_octaves():
    x = render({"table": "basic", "position": 0, "pitch_spread": 12, "pitch_snap": "octave", "density_hz": 60,
                "grain_ms": 200, "position_spread": 0}, note=57, dur=3)[0]
    seg = x[SR // 2:5 * SR // 2]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    hz = np.fft.rfftfreq(len(seg), 1 / SR)
    band = lambda f: spec[(hz > f * 0.98) & (hz < f * 1.02)].max()  # noqa: E731
    octaves = min(band(110), band(220), band(440))
    assert octaves > 30 * max(band(220 * 2 ** (5 / 12)), band(220 * 2 ** (7 / 12)), band(330))  # no fourths or fifths


def test_grains_stop_at_key_up():
    x = render({"density_hz": 50, "grain_ms": 40}, dur=0.5)
    x = np.concatenate([x, np.zeros((2, SR))], axis=1)
    assert np.abs(x[:, int(0.6 * SR):]).max() < 1e-6  # the last grain (40 ms) and the release (50 ms) are done


def test_deterministic_and_wide():
    a = render({"pan_spread": 1}, dur=0.5)
    assert np.array_equal(a, render({"pan_spread": 1}, dur=0.5))
    assert np.corrcoef(a[0], a[1])[0, 1] < 0.9  # each grain has its own place


def test_density_modulation_adds_grains():
    def onsets(amount):
        x = render({"density_hz": 4, "grain_ms": 10, "jitter": 0}, dur=2,
                   modulation=[{"source": "velocity", "target": "osc1.density", "amount": amount}])[0]
        env = np.abs(x) > 1e-4
        return np.count_nonzero(env[1:] & ~env[:-1])
    assert onsets(0) >= 7 and onsets(1) > 1.6 * onsets(0)  # velocity 0.9 x 1 octave: ~1.9x the grains


@pytest.mark.parametrize("extra, msg", [
    ({"oscillators": [{"type": "granular", "unison": {"voices": 3}}]}, "unison 1"),
    ({"oscillators": [{"type": "granular", "fixed_hz": 200}]}, "follows the played note"),
    ({"oscillators": [{"type": "va"}, {"type": "granular", "ring_with": 1}]}, "no single phase"),
    ({"oscillators": [{"type": "granular"}, {"type": "va", "ring_with": 1}]}, "can't be an fm, ring or sync source"),
    ({"oscillators": [{"type": "granular"}], "lfos": [{}],
      "modulation": [{"source": "lfo1", "target": "osc1.detune", "amount": 1}]}, "supports"),
])
def test_validation(extra, msg):
    with pytest.raises(ValueError, match=msg):
        Patch.model_validate(extra)


def test_valid_targets():
    Patch.model_validate({"oscillators": [{"type": "granular"}], "lfos": [{}],
                          "modulation": [{"source": "lfo1", "target": f"osc1.{t}", "amount": 0.1}
                                         for t in ("position", "density", "grain", "pitch", "level", "pan")]})
