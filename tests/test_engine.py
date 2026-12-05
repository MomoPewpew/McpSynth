"""DSP correctness checks: if these fail, the agent loop is meaningless."""
import numpy as np
import pytest
from scipy import signal

from mcpsynth import engine, fx
from mcpsynth.analysis import analyze
from mcpsynth.notes import to_midi
from mcpsynth.schema import Delay, Envelope, Note, Patch, Reverb
from mcpsynth.studio import PatchError, parse_patch

SR = engine.SR


def P(**kw):
    kw.setdefault("oscillators", [{"type": "va", "wave": "sine", "random_phase": False}])
    return Patch.model_validate(kw)


def peak_freq(x):
    f, p = signal.welch(x, SR, nperseg=1 << 15)
    return f[np.argmax(p)]


def test_note_names():
    assert to_midi("C4") == 60 and to_midi("A4") == 69 and to_midi("F#2") == 42 and to_midi("Bb3") == 58


def test_pitch_and_no_aliasing():
    a = engine.render(P(oscillators=[{"type": "va", "wave": "saw"}]), [Note(note="A4", dur=1.0)])
    assert abs(peak_freq(a[0]) - 440) < 2
    # saw at a high note: everything above 0.47*SR would be aliasing; harmonics must sit on multiples of f0
    hi = engine.render(P(oscillators=[{"type": "va", "wave": "saw"}]), [Note(note="C8", dur=1.0)])  # 4186 Hz
    f, p = signal.welch(hi[0], SR, nperseg=1 << 14)
    f0 = 4186.0
    harmonic = np.min(np.abs(f[:, None] - f0 * np.arange(1, 7)[None]), axis=1) < 30
    assert p[~harmonic & (f > 100)].sum() / p.sum() < 1e-3


def test_fm_index_zero_is_sine():
    a = engine.render(P(oscillators=[{"type": "fm", "index": 0}]), [Note(note="A3", dur=1.0)])
    f, p = signal.welch(a[0], SR, nperseg=1 << 14)
    assert p[f > 300].sum() / p.sum() < 1e-3


def test_fm_index_adds_sidebands():
    a = engine.render(P(oscillators=[{"type": "fm", "index": 3, "mod_ratio": 1}]), [Note(note="A3", dur=1.0)])
    f, p = signal.welch(a[0], SR, nperseg=1 << 14)
    assert p[f > 300].sum() / p.sum() > 0.2


def test_lowpass_cutoff():
    x = np.random.default_rng(0).standard_normal((1, SR * 4))
    y = engine.apply_filter(x, "lowpass", 12, 1000.0, 0.0, 0.0)
    f, px = signal.welch(x[0], SR, nperseg=8192)
    _, py = signal.welch(y[0], SR, nperseg=8192)
    h = 10 * np.log10(py / px)
    assert abs(h[np.argmin(np.abs(f - 1000))] + 3) < 1.0  # -3 dB at cutoff
    assert h[np.argmin(np.abs(f - 4000))] < -20


def test_envelope_shape():
    e = Envelope(attack_s=0.5, decay_s=0.5, sustain=0.5, release_s=1.0)
    env = engine.envelope(e, SR * 3, SR * 2)
    assert abs(env[int(0.5 * SR) - 1] - 1) < 0.01
    assert abs(env[int(1.0 * SR)] - 0.5) < 0.01  # decayed to sustain
    assert env[int(3.0 * SR) - 1] < 0.5 * 0.02  # ~99% released after release_s


def test_reverb_rt60():
    x = np.zeros((2, SR * 6))
    x[:, 100] = 1.0
    y = fx.reverb(Reverb(type="reverb", decay_s=2.0, mix=1.0, predelay_ms=0), x, SR)
    e = signal.lfilter([1], [1, -0.999], y[0] ** 2)  # smoothed energy
    edb = 10 * np.log10(e + 1e-20)
    i_peak = np.argmax(edb)
    t20 = np.nonzero(edb[i_peak:] < edb[i_peak] - 20)[0][0] / SR
    assert 0.5 < t20 * 3 / 2.0 < 1.6  # T20-extrapolated RT60 within a broad band of target


def test_delay_repeats():
    x = np.zeros((2, SR))
    x[:, 0] = 1.0
    y = fx.delay(Delay(type="delay", time_s=0.1, feedback=0.5, ping_pong=False, tone_hz=20000, mix=1.0), x, SR)
    d = int(0.1 * SR)
    assert abs(y[0, d] - 1.0) < 1e-6
    assert 0.4 < y[0, 2 * d - 1:2 * d + 2].sum() < 0.55


def test_deterministic():
    p = P(oscillators=[{"type": "va", "wave": "saw", "unison": {"voices": 3}}, {"type": "noise"}],
          lfos=[{"shape": "sample_hold", "rate_hz": 4}], modulation=[{"source": "lfo1", "target": "pitch", "amount": 0.5}],
          fx=[{"type": "reverb"}])
    n = [Note(note="C3", dur=0.5)]
    assert np.array_equal(engine.render(p, n), engine.render(p, n))
    p2 = p.model_copy(update={"seed": 1})
    assert not np.array_equal(engine.render(p, n), engine.render(p2, n))


def test_validation_messages():
    with pytest.raises(PatchError) as e:
        parse_patch({"oscillators": [{"type": "va"}], "filters": [{"cutoff_hz": 50000}]})
    assert any("filters.0.cutoff_hz" in m for m in e.value.errors)
    with pytest.raises(PatchError) as e:
        parse_patch({"oscillators": [{"type": "va"}], "modulation": [{"source": "lfo1", "target": "osc1.position", "amount": 1}]})
    msg = " ".join(e.value.errors)
    assert "lfo1" in msg and "position" in msg


def test_analysis_basics():
    t = np.arange(SR) / SR
    s = 0.5 * np.sin(2 * np.pi * 440 * t)
    a = analyze(np.stack([s, s]), SR)
    assert abs(a["peak_dbfs"] + 6) < 0.1
    assert a["stereo_correlation"] > 0.99
    assert abs(a["spectral_centroid_hz"] - 440) < 30
    assert a["periodicity"] > 0.95


def test_noisiness_separates_noise_from_tone():
    from mcpsynth.studio import render_patch
    tone = render_patch({"name": "t", "oscillators": [{"type": "va", "wave": "saw", "unison": {"voices": 5}}]},
                        preview="single", image=False)["analysis"]
    bp = render_patch({"name": "n", "oscillators": [{"type": "noise", "level_db": 0}],
                       "filters": [{"type": "bandpass", "slope_db": 12, "cutoff_hz": 3000, "resonance": 0.5}]},
                      preview="single", image=False)["analysis"]
    assert "tonal" in tone["descriptors"] and "noisy" in bp["descriptors"]
