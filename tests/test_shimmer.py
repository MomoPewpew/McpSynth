"""Shimmer reverb: pitch-shifted feedback inside the reverb's FDN."""
import numpy as np
import pytest
from mcpsynth import fx
from mcpsynth.schema import Reverb, Patch

SR = 48000


def tone(f=220.0, secs=12):
    x = np.zeros((2, SR * secs))
    t = np.arange(SR) / SR
    x[:, :SR] = 0.3 * np.sin(2 * np.pi * f * t) * np.exp(-t * 3)
    return x


def rev(x, **kw):
    return fx.reverb(Reverb(type="reverb", mix=1, **kw), x, SR)


def test_zero_shimmer_is_the_plain_reverb():
    x = tone(secs=4)
    a = rev(x, decay_s=3)
    b = rev(x, decay_s=3, shimmer=0.0, shimmer_semitones=7)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("st", [12, 7, 19, -12, 24])
@pytest.mark.parametrize("decay, size", [(0.5, 0.0), (3, 0.5), (30, 0.0), (30, 1.0)])
def test_full_shimmer_never_runs_away(st, decay, size):
    y = rev(tone(), decay_s=decay, size=size, shimmer=1, shimmer_semitones=st)
    early, late = (np.sqrt(np.mean(y[:, int(s * SR):int((s + 2) * SR)] ** 2)) for s in (4, 9))
    assert np.isfinite(y).all() and np.abs(y).max() < 2
    assert late <= early * 1.01


def band(y, lo, hi, a=3, b=6):
    seg = y[0, a * SR:b * SR]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    return spec[(f > lo) & (f < hi)].sum()


def test_shimmer_climbs_an_octave_and_a_fifth():
    x = tone(220)
    plain = rev(x, decay_s=6)
    up = rev(x, decay_s=6, shimmer=0.8)
    fifth = rev(x, decay_s=6, shimmer=0.8, shimmer_semitones=7)
    # the octave above (440) and the one above that (880) gain energy against the fundamental
    for f in (440, 880):
        assert band(up, f * 0.97, f * 1.03) / band(up, 210, 230) > 10 * band(plain, f * 0.97, f * 1.03) / band(plain, 210, 230)
    f5 = 220 * 2 ** (7 / 12)
    assert band(fifth, f5 * 0.98, f5 * 1.02) > 30 * band(plain, f5 * 0.98, f5 * 1.02)


def test_more_shimmer_rings_longer():
    x = tone(220)
    tails = [np.sqrt(np.mean(rev(x, decay_s=4, shimmer=s)[:, 6 * SR:8 * SR] ** 2)) for s in (0, 0.5, 1)]
    assert tails[0] < tails[1] < tails[2]


def test_shimmer_target_validates():
    Patch.model_validate({"oscillators": [{"type": "va"}], "macros": [{"name": "Halo", "value": 0.5}],
                          "modulation": [{"source": "macro1", "target": "fx1.shimmer", "amount": 1}],
                          "fx": [{"type": "reverb"}]})
    with pytest.raises(Exception, match="shimmer"):
        Patch.model_validate({"oscillators": [{"type": "va"}],
                              "modulation": [{"source": "lfo1", "target": "fx1.shimmer", "amount": 1}],
                              "lfos": [{"shape": "sine"}], "fx": [{"type": "delay"}]})
