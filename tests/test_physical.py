"""Physical-model oscillator: tuning, ring time, brightness, level and validation."""
import numpy as np
import pytest

from mcpsynth import engine
from mcpsynth.schema import Note, Patch

SR = engine.SR


def render(osc: dict, note: int = 57, dur: float = 2.0, **patch) -> np.ndarray:
    p = Patch.model_validate({"oscillators": [{"type": "physical", **osc}],
                              "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1, "release_s": 1}}, **patch})
    return engine.render(p, [Note(note=note, start=0, dur=dur, vel=0.9)])[0]


def band_db(x: np.ndarray, t: float, f: float, n: int = 4800) -> float:
    seg = x[int(t * SR):int(t * SR) + n]
    spec = np.abs(np.fft.rfft(seg * np.hanning(n)))
    i = round(f * n / SR)
    return 20 * np.log10(spec[i - 2:i + 3].max() + 1e-12)


def peak_hz(x: np.ndarray, f0: float) -> float:
    seg = x[SR // 10:SR // 10 + SR]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 8 * len(seg)))
    df = SR / (8 * len(seg))
    lo, hi = int(f0 * 0.97 / df), int(f0 * 1.03 / df)
    k = lo + int(np.argmax(spec[lo:hi]))
    a, b, c = np.log(spec[k - 1:k + 2])
    return (k + 0.5 * (a - c) / (a - 2 * b + c)) * df


@pytest.mark.parametrize("note", [40, 57, 69, 81, 93])
@pytest.mark.parametrize("bright", [0.0, 0.5, 1.0])
def test_string_in_tune(note, bright):
    f0 = 440 * 2 ** ((note - 69) / 12)
    x = render({"decay_s": 3, "brightness": bright}, note=note)
    assert abs(1200 * np.log2(peak_hz(x, f0) / f0)) < 1.0


@pytest.mark.parametrize("note", [45, 69, 88])
def test_string_fundamental_rings_for_decay_s(note):
    f0 = 440 * 2 ** ((note - 69) / 12)
    x = render({"decay_s": 3, "brightness": 0.5}, note=note, dur=3)
    drop = band_db(x, 0.3, f0) - band_db(x, 1.3, f0)  # 60 dB per 3 s = 20 dB over this second
    assert abs(drop - 20) < 2


def test_string_brightness_sets_the_upper_partials_ring():
    f0 = 220.0
    drops = []
    for bright in (0.3, 1.0):
        x = render({"decay_s": 3, "brightness": bright, "position": 0.13}, dur=3)
        drops.append(band_db(x, 0.2, 4 * f0) - band_db(x, 0.7, 4 * f0))
    dull, bright = drops
    assert dull > 2 * bright  # the dull string's 4th harmonic fades much faster
    assert abs(bright - 10 / 0.9) < 1  # rings 90% as long as the fundamental (which drops 10 dB in 0.5 s)


@pytest.mark.parametrize("osc", [
    {"model": "string", "exciter": "pluck"}, {"model": "string", "exciter": "strike"},
    {"model": "string", "exciter": "bow", "decay_s": 1},
    {"model": "modal", "material": "marimba", "exciter": "strike", "decay_s": 1.2},
    {"model": "modal", "material": "bell", "exciter": "strike", "decay_s": 5},
    {"model": "modal", "material": "glass", "exciter": "bow", "decay_s": 2},
])
def test_levels_near_a_saw(osc):
    x = render(osc)
    rms = np.sqrt(np.mean(x[:SR // 2] ** 2))
    assert 0.03 < rms < 0.35  # a saw at the same level_db: ~0.11
    assert np.abs(x).max() < 1.5


def test_modal_in_tune_and_bowed_level_independent_of_ring():
    x = render({"model": "modal", "material": "marimba", "exciter": "strike"})
    assert abs(1200 * np.log2(peak_hz(x, 220.0) / 220.0)) < 1.0
    levels = [np.sqrt(np.mean(render({"model": "modal", "material": "glass", "exciter": "bow", "decay_s": d})
                              [SR // 2:3 * SR // 2] ** 2)) for d in (0.5, 8)]
    assert max(levels) / min(levels) < 1.6


def test_deterministic():
    a = render({"exciter": "bow"}, dur=0.5)
    b = render({"exciter": "bow"}, dur=0.5)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("extra, msg", [
    ({"oscillators": [{"type": "physical", "unison": {"voices": 3}}]}, "unison 1"),
    ({"oscillators": [{"type": "va"}, {"type": "physical", "fm_from": 1}]}, "no phase to modulate"),
    ({"oscillators": [{"type": "physical"}, {"type": "va", "sync_to": 1}]}, "no cycle to sync to"),
    ({"oscillators": [{"type": "physical"}], "modulation": [{"source": "lfo1", "target": "osc1.detune", "amount": 1}],
      "lfos": [{}]}, "supports"),
])
def test_validation(extra, msg):
    with pytest.raises(ValueError, match=msg):
        Patch.model_validate(extra)


def test_valid_targets():
    p = Patch.model_validate({"oscillators": [{"type": "va"}, {"type": "physical", "ring_with": 1}], "lfos": [{}],
                              "modulation": [{"source": "lfo1", "target": f"osc2.{t}", "amount": 0.1}
                                             for t in ("brightness", "decay", "position", "pitch", "ring")]})
    assert p.oscillators[1].type == "physical"


def test_body_mix_zero_is_the_bare_string():
    bare = render({"decay_s": 2}, dur=0.5)
    assert np.array_equal(bare, render({"decay_s": 2, "body": "guitar", "body_mix": 0}, dur=0.5))


def test_body_resonances_are_fixed_and_scale_with_size():
    # a high note's fundamental is far above the guitar's air (100 Hz) and top (205 Hz) resonances: the body
    # rings them anyway, and a body twice as big rings an octave lower
    def ratio(size, f):
        x = render({"decay_s": 2, "body": "guitar", "body_size": size, "body_mix": 1}, note=81, dur=1)
        bare = render({"decay_s": 2}, note=81, dur=1)
        return band_db(x, 0.0, f, 9600) - band_db(bare, 0.0, f, 9600)
    assert ratio(1.0, 205) > ratio(1.0, 140) + 3
    assert ratio(2.0, 102.5) > ratio(2.0, 140) + 3


@pytest.mark.parametrize("pressure", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("note", [45, 57, 76])
def test_friction_bow_in_tune_and_sustained(pressure, note):
    f0 = 440 * 2 ** ((note - 69) / 12)
    x = render({"exciter": "friction", "hardness": pressure, "decay_s": 4}, note=note, dur=2)
    # a bow without rosin noise settles a few cents off at some pressures (A2 the most; G3 up within ~3 cents at 0.7)
    assert abs(1200 * np.log2(peak_hz(x, f0) / f0)) < 6
    early, late = (np.sqrt(np.mean(x[int(a * SR):int(b * SR)] ** 2)) for a, b in ((0.5, 1.0), (1.4, 1.9)))
    assert 0.03 < late and late > 0.6 * early  # the bow keeps the string going while the key is held


def test_friction_rings_out_after_the_bow_lifts():
    x = render({"exciter": "friction", "decay_s": 4}, dur=0.5)
    after = np.sqrt(np.mean(x[int(0.6 * SR):int(0.65 * SR)] ** 2))  # key-up at 0.5 s
    assert after > 0.01  # the lifted bow lets the string ring on (under the amp release)


def test_friction_needs_a_string():
    with pytest.raises(ValueError, match="friction plays a string"):
        Patch.model_validate({"oscillators": [{"type": "physical", "model": "modal", "exciter": "friction"}]})


@pytest.mark.parametrize("exciter", ["reed", "jet", "lips"])
@pytest.mark.parametrize("note", [48, 60, 72])
@pytest.mark.parametrize("pos, breath", [(0.2, 0.2), (0.8, 0.8)])
def test_tubes_in_tune_and_sustained(exciter, note, pos, breath):
    f0 = 440 * 2 ** ((note - 69) / 12)
    x = render({"model": "tube", "exciter": exciter, "position": pos, "hardness": breath, "breath_noise": 0},
               note=note, dur=1.2)
    assert abs(1200 * np.log2(peak_hz(x, f0) / f0)) < 10
    early, late = (np.sqrt(np.mean(x[int(a * SR):int(b * SR)] ** 2)) for a, b in ((0.3, 0.6), (0.8, 1.1)))
    assert 0.01 < late and 0.7 < late / early < 1.4  # a steady tone while blown


@pytest.mark.parametrize("exciter", ["reed", "jet", "lips"])
def test_tubes_stop_when_the_breath_stops(exciter):
    p = Patch.model_validate({"oscillators": [{"type": "physical", "model": "tube", "exciter": exciter}],
                              "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1, "release_s": 5}}})
    x = engine.render(p, [Note(note=60, start=0, dur=0.5, vel=0.9)])[0]
    during = np.sqrt(np.mean(x[int(0.2 * SR):int(0.45 * SR)] ** 2))
    x = np.concatenate([x, np.zeros(SR)])  # the render is trimmed once silent
    after = np.sqrt(np.mean(x[int(0.65 * SR):int(0.75 * SR)] ** 2))  # the long amp release can't hold it up
    assert after < 0.05 * during


@pytest.mark.parametrize("exciter", ["reed", "jet", "lips"])
def test_tube_levels_near_a_saw(exciter):
    x = render({"model": "tube", "exciter": exciter}, dur=1)
    rms = np.sqrt(np.mean(x[SR // 5:SR] ** 2))
    assert 0.03 < rms < 0.35 and np.abs(x).max() < 1.5


def test_reed_sounds_at_every_stiffness_and_breath():
    for pos in (0, 0.5, 1):
        for breath in (0, 1):
            x = render({"model": "tube", "exciter": "reed", "position": pos, "hardness": breath}, dur=0.8)
            assert np.sqrt(np.mean(x[SR // 2:int(0.8 * SR)] ** 2)) > 0.03


def test_tube_breath_noise_is_soft_and_deterministic():
    a = render({"model": "tube", "exciter": "jet", "breath_noise": 1}, note=72, dur=0.5)
    assert np.array_equal(a, render({"model": "tube", "exciter": "jet", "breath_noise": 1}, note=72, dur=0.5))
    onset = a[int(0.015 * SR):int(0.045 * SR)]
    spec = np.abs(np.fft.rfft(onset * np.hanning(len(onset)))) ** 2
    hz = np.fft.rfftfreq(len(onset), 1 / SR)
    assert spec[hz > 6000].sum() < 0.1 * spec[hz < 2000].sum()  # no hiss squeal while the tube starts


@pytest.mark.parametrize("osc, msg", [
    ({"model": "tube", "exciter": "pluck"}, "a tube is blown"),
    ({"model": "string", "exciter": "reed"}, "a tube is blown"),
])
def test_tube_validation(osc, msg):
    with pytest.raises(ValueError, match=msg):
        Patch.model_validate({"oscillators": [{"type": "physical", **osc}]})


@pytest.mark.parametrize("note", [33, 48, 60, 72])
def test_stiff_string_stretches_like_a_piano(note):
    import math
    f0 = 440 * 2 ** ((note - 69) / 12)
    x = render({"exciter": "strike", "decay_s": 4, "brightness": 0.9, "position": 0.12, "hardness": 0.8,
                "stiffness": 0.5}, note=note, dur=1.5)
    seg = x[int(0.05 * SR):int(1.05 * SR)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 8 * len(seg)))
    df = SR / (8 * len(seg))
    B = min(engine.STIFF_B * 0.25 * (f0 / 261.63 + 0.25 * (65.4 / f0) ** 2), 0.05)
    for k in (1, 3, 6):
        want = k * f0 * math.sqrt((1 + B * k * k) / (1 + B))
        lo, hi = int(want * 0.985 / df), int(want * 1.015 / df)
        got = (lo + int(np.argmax(spec[lo:hi]))) * df
        assert abs(1200 * math.log2(got / want)) < 3  # the fundamental in tune, the overtones stretched


def test_stiffness_zero_is_the_plain_string():
    assert np.array_equal(render({"exciter": "strike"}, dur=0.5), render({"exciter": "strike", "stiffness": 0}, dur=0.5))


def test_velocity_to_hardness_hits_brighter():
    p = Patch.model_validate({"oscillators": [{"type": "physical", "exciter": "strike", "hardness": 0.1}],
                              "modulation": [{"source": "velocity", "target": "osc1.hardness", "amount": 0.8}],
                              "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1, "release_s": 1}}})
    def fourth_over_first(vel):
        x = engine.render(p, [Note(note=57, start=0, dur=0.5, vel=vel)])[0][:SR // 5]
        return band_db(x, 0.0, 880, len(x)) - band_db(x, 0.0, 220, len(x))
    assert fourth_over_first(1.0) > fourth_over_first(0.2) + 10  # the harder hammer brings out the overtones


def test_hardness_target_is_breath_pressure_on_tubes():
    p = Patch.model_validate({"oscillators": [{"type": "physical", "model": "tube", "exciter": "lips", "hardness": 0,
                                               "breath_noise": 0}],
                              "modulation": [{"source": "mod_wheel", "target": "osc1.hardness", "amount": 1}],
                              "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1, "release_s": 0.2}}})
    from mcpsynth.schema import Controllers
    lv = [np.sqrt(np.mean(engine.render(p, [Note(note=60, start=0, dur=1, vel=0.9)],
                                        controllers=Controllers(mod_wheel=w))[0]
                          [SR // 2:SR] ** 2)) for w in (0, 1)]
    assert lv[1] > 1.5 * lv[0]


# ---- hammer
def _hammer(note=60, **kw):
    o = {"type": "physical", "model": "string", "exciter": "hammer", "decay_s": 8, "position": 0.12, **kw}
    return np.asarray(engine.render(Patch.model_validate({"oscillators": [o]}), [Note(note=note, start=0, dur=3)]))[0]


def _upper_share(x, f0):
    seg = x[int(0.005 * SR):int(0.105 * SR)]
    s = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    f = np.fft.rfftfreq(len(seg), 1 / SR)
    return s[f > 4.5 * f0].sum() / s.sum()


def test_a_harder_hammer_is_brighter():
    f0 = engine.midi_to_hz(60)
    assert _upper_share(_hammer(hardness=1.0), f0) > 3 * _upper_share(_hammer(hardness=0.0), f0)


def test_three_strings_decay_in_two_stages():
    x = _hammer(strings=3, string_detune_cents=1.5, decay_s=14, hardness=0.6)
    lvl = lambda t: 20 * np.log10(np.sqrt(np.mean(x[int(t * SR):int((t + 0.1) * SR)] ** 2)))
    early = (lvl(0.05) - lvl(1.0)) / 0.95  # dB per second
    late = (lvl(2.0) - lvl(2.9)) / 0.9
    assert early > 1.5 * late


def test_hammer_needs_a_string():
    with pytest.raises(Exception, match="hammer plays a string"):
        Patch.model_validate({"oscillators": [{"type": "physical", "model": "modal", "exciter": "hammer"}]})


def test_a_tongued_lip_note_speaks_at_once():
    def ms(tongue):
        y = np.abs(render({"model": "tube", "exciter": "lips", "hardness": 0.3, "position": 0, "tongue": tongue}, 60, 0.6))
        return int(np.argmax(y > 0.5 * y[int(0.3 * SR):int(0.5 * SR)].max())) / SR * 1000
    assert ms(1.0) < 15 and ms(0.0) > 60
