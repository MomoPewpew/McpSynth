"""Compressor sidechain: keyed from the plugin's sidechain input; offline from a ghost kick."""
import numpy as np
from mcpsynth import engine
from mcpsynth.schema import Patch, Note, Controllers

SR = engine.SR
PAD = {"oscillators": [{"type": "va", "wave": "saw"}], "envelopes": {"amp": {"attack_s": 0.01, "sustain": 1, "release_s": 0.1}}}
DUCK = {"type": "compressor", "sidechain": True, "threshold_db": -30, "ratio": 10, "attack_ms": 1, "release_ms": 150}
NOTES = [Note(note=48, start=0, dur=3)]


def render(fx, ctl=None):
    return np.asarray(engine.render(Patch.model_validate(dict(PAD, fx=fx)), NOTES, controllers=ctl), dtype=np.float64)


def test_ghost_kick_lands_on_the_grid():
    k = engine.ghost_kick(SR * 2, 0.5)
    hits = (0, SR // 2, SR, 3 * SR // 2)
    assert all(np.abs(k[h:h + 200]).max() > 0.3 for h in hits)
    assert np.abs(k[int(0.45 * SR):SR // 2]).max() < 0.02  # each hit has died away before the next


def test_no_sidechain_signal_means_no_compression():
    assert np.allclose(render([DUCK]), render([]), atol=1e-6)


def test_kick_ducks_the_pad_on_each_beat():
    y = render([DUCK], Controllers(sidechain_kick="1/4", kick_audible=False))
    plain = render([])
    rms = lambda x, a, b: np.sqrt(np.mean(x[:, int(a * SR):int(b * SR)] ** 2))
    for beat in (0.5, 1.0, 1.5, 2.0):
        on = rms(y, beat + 0.01, beat + 0.06) / rms(plain, beat + 0.01, beat + 0.06)
        off = rms(y, beat + 0.40, beat + 0.48) / rms(plain, beat + 0.40, beat + 0.48)
        assert on < 0.3 and off > 2 * on  # deep under the kick, recovering before the next


def test_kick_audible_adds_only_the_kick():
    ctl = dict(sidechain_kick="1/4")
    a = render([DUCK], Controllers(**ctl))
    b = render([DUCK], Controllers(**ctl, kick_audible=False))
    k = engine.ghost_kick(a.shape[1], 0.5) * engine.KICK_AUDIBLE
    n = min(a.shape[1], b.shape[1])
    assert np.allclose(a[:, :n] - b[:, :n], k[:n], atol=1e-6)


def test_own_signal_compressor_ignores_the_kick():
    comp = dict(DUCK, sidechain=False)
    assert np.allclose(render([comp], Controllers(sidechain_kick="1/4", kick_audible=False)), render([comp]), atol=1e-6)
