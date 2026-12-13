"""Audio to patch: slicing, analysis, the distance, and a round trip (a patch's own render is matched back)."""
import json

import numpy as np
from scipy.io import wavfile

from mcpsynth import audiomatch as am
from mcpsynth import engine
from mcpsynth.schema import Note, Patch

SR = engine.SR

SAW = {"oscillators": [{"type": "va", "wave": "saw"}],
       "filters": [{"type": "lowpass", "slope_db": 24, "cutoff_hz": 900, "resonance": 0.3}],
       "envelopes": {"amp": {"attack_s": 0.005, "decay_s": 0.4, "sustain": 0.5, "release_s": 0.3},
                     "env1": {"attack_s": 0.001, "decay_s": 0.25, "sustain": 0.1, "release_s": 0.3}},
       "modulation": [{"source": "env1", "target": "filter1.cutoff", "amount": 3}]}
PLUCK = {"oscillators": [{"type": "physical", "model": "string", "exciter": "pluck", "decay_s": 0.8}]}
BELL = {"oscillators": [{"type": "fm", "mod_ratio": 3.5, "index": 3.0}],
        "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 1.5, "sustain": 0.0, "release_s": 1.0}}}


def render(patch, notes):
    return engine.render(Patch.model_validate(patch), [Note(**n) for n in notes])


def pad(y, before=0.3, after=0.5):
    return np.pad(y, ((0, 0), (int(before * SR), int(after * SR))))


def test_a_phrase_is_sliced_into_its_notes_and_at_s_picks_one():
    y = pad(render(PLUCK, [{"note": 60, "start": 0.0, "dur": 0.5}, {"note": 64, "start": 0.7, "dur": 0.5},
                           {"note": 67, "start": 1.4, "dur": 0.5}]))
    ns = am.find_notes(y)
    starts = [n["start"] / SR for n in ns]
    assert len(ns) == 3, starts
    assert np.allclose(starts, [0.3, 1.0, 1.7], atol=0.03)
    note, nt, _ = am.pick_note(y, at_s=1.2)
    assert abs(nt["start"] / SR - 1.0) < 0.03
    assert am.analyze_note(note).midi == 64


def test_analysis_reads_pitch_envelope_and_inharmonicity():
    a = am.analyze_note(pad(render(SAW, [{"note": 57, "dur": 1.0}]), 0.01))
    assert a.pitched and a.midi == 57 and abs(a.cents) < 5
    assert not a.decaying and abs(a.sustain - 0.5) < 0.1 and abs(a.held_s - 1.0) < 0.06
    assert a.inharmonic < 0.05 and len(a.frames) >= 4
    b = am.analyze_note(pad(render(BELL, [{"note": 69, "dur": 2.0}]), 0.01))
    assert b.decaying and b.inharmonic > 0.15
    layouts = {lay for lay, _ in am.variants(b)}
    assert "fm" in layouts and "subtractive" not in layouts  # a harmonic layout can't make a bell
    n = am.analyze_note(pad(render({"oscillators": [{"type": "noise"}], "filters": [{"type": "bandpass",
                                    "cutoff_hz": 2000}]}, [{"note": 60, "dur": 0.5}]), 0.01))
    assert not n.pitched and {lay for lay, _ in am.variants(n)} <= {"noise", "physical"}


def test_tremolo_and_detuned_beats_are_told_apart():
    def analyze(patch):
        return am.analyze_note(pad(render(patch, [{"note": 57, "dur": 2.0}]), 0.01))
    decaying = {"attack_s": 0.002, "decay_s": 3, "sustain": 0, "release_s": 0.3}
    trem = analyze({"oscillators": [{"type": "va", "wave": "triangle"}], "envelopes": {"amp": decaying},
                    "lfos": [{"shape": "sine", "rate_hz": 3.0, "retrigger": True}],
                    "modulation": [{"source": "lfo1", "target": "amp.level", "amount": 1.5}]})
    assert abs(trem.tremolo_hz - 3.0) < 0.2 and 2.0 < trem.tremolo_db < 4.0 and trem.beat_cents == 0
    params, build = am.BUILDERS["subtractive"](trem, "saw")
    p = build({q.name: q.init for q in params})
    assert {"source": "lfo1", "target": "amp.level", "amount": round(trem.tremolo_db / 2, 2)} in p["modulation"]
    beat = analyze({"oscillators": [{"type": "va", "wave": "saw", "unison": {"voices": 2, "detune_cents": 12,
                                                                              "spread": 0}}],
                    "envelopes": {"amp": decaying}})
    assert beat.tremolo_hz == 0 and abs(beat.beat_cents - 12) < 1.5
    assert next(q for q in am.BUILDERS["subtractive"](beat, "saw")[0] if q.name == "detune").init == beat.beat_cents
    for patch, dur in ((SAW, 1.0), (PLUCK, 1.0), (BELL, 2.0)):  # envelope corners and decays aren't tremolo
        a = am.analyze_note(pad(render(patch, [{"note": 57, "dur": dur}]), 0.01))
        assert a.tremolo_hz == 0 and a.beat_cents == 0


def test_distance_ignores_level_and_grows_with_the_difference():
    x = render(SAW, [{"note": 57, "dur": 1.0}])
    t = am.prepare_target(x)
    assert am.distance(t, x) < 0.01
    assert am.distance(t, 0.1 * x) < 0.01
    darker = json.loads(json.dumps(SAW))
    darker["filters"][0]["cutoff_hz"] = 450
    d1 = am.distance(t, render(darker, [{"note": 57, "dur": 1.0}]))
    darker["filters"][0]["cutoff_hz"] = 200
    d2 = am.distance(t, render(darker, [{"note": 57, "dur": 1.0}]))
    assert 0.1 < d1 < d2


def test_cma_finds_a_quadratic_minimum():
    es = am.CMA([0.2] * 5, 0.2, seed=1)
    goal = np.array([0.7, 0.3, 0.5, 0.9, 0.1])
    for _ in range(80):
        xs = es.ask()
        es.tell(xs, [float(np.sum((x - goal) ** 2)) for x in xs])
    assert np.allclose(es.best[1], goal, atol=0.02)


MAX_EVALS = 2500  # a budget in renders, not seconds (CI runners are small)
GOOD = 0.6
"""The start scores ~2 and a different sound > 1; most seeds reach 0.12-0.3, a few settle near 0.5 (BLAS rounding
differs between CPUs, so the exact path isn't the same everywhere)."""


def test_round_trip_recovers_a_subtractive_patch(tmp_path):
    x = pad(render(SAW, [{"note": 57, "dur": 1.0}]))
    path = tmp_path / "saw.wav"
    wavfile.write(path, SR, x.T.astype(np.float32))
    r = am.match_file(path, layouts=("subtractive",), out_dir=tmp_path, name="Test", max_evals=MAX_EVALS)
    assert r["note"]["midi"] == 57
    best = r["candidates"][0]
    assert best["layout"] == "subtractive" and best["distance"] < GOOD, best["distance"]
    p = Patch.model_validate(best["patch"])
    assert [m.name for m in p.macros] == ["Brightness", "Length"] and p.name == "Test"
    for c in r["candidates"]:
        assert (tmp_path / c["wav"].split("/")[-1]).exists()
    assert (tmp_path / "match-saw-target.wav").exists()
    # the macros at 0.5 give back the fitted sound
    note = am.pick_note(am.load_audio(path))[0]
    y = am._render(best["patch"], am.analyze_note(note))
    assert am.distance(am.prepare_target(note), y) < best["distance"] + 0.1


def test_stretch_is_a_stiff_strings_not_a_vibratos():
    t = np.arange(SR) / SR
    for B in (0.0, 1e-4, 1e-3):
        x = sum(np.sin(2 * np.pi * 220 * k * np.sqrt(1 + B * k * k) * t) / k for k in range(1, 20))
        assert abs(am._stretch(x, 220.0, 0) - B) <= 0.06 * B
    for f0, depth in ((330, 0.2), (660, 0.3), (880, 0.4)):  # semitones
        ph = 2 * np.pi * np.cumsum(f0 * 2 ** (depth / 12 * np.sin(2 * np.pi * 5 * t))) / SR
        assert am._stretch(sum(np.sin(k * ph) / k for k in range(1, 16)), f0, 0) == 0.0
    flat = sum(np.sin(2 * np.pi * k * 200 * 0.9955 * t) for k in (5, 6))  # once a negative number's square root
    assert am._stretch(flat, 200.0, 0) == am.follow_stretch(flat, 200.0, 0) == 0.0


def test_pitch_is_the_note_not_the_knock_or_an_octave():
    from mcpsynth.samples import pitch_hz
    t = np.arange(SR) / SR
    rng = np.random.default_rng(0)
    knock = np.convolve(rng.standard_normal(SR), np.hanning(400), "same") / 10 * np.exp(-t / 0.05)
    high = np.sin(2 * np.pi * 1244.5 * t) * np.exp(-t / 0.4) * 0.3 + knock  # a hammer's low thump under a high note
    assert abs(pitch_hz(high, SR) - 1244.5) < 3
    weak = sum((0.02 if k == 1 else 1 / k) * np.sin(2 * np.pi * k * 65.4 * np.sqrt(1 + 1e-4 * k * k) * t)
               for k in range(1, 16))  # a low string: next to nothing at the fundamental, sharp upper partials
    assert abs(pitch_hz(weak, SR) - 65.4) < 0.5
    ph = 2 * np.pi * np.cumsum(196 * 2 ** (0.25 / 12 * np.sin(2 * np.pi * 5 * t))) / SR
    vib = sum(a * np.sin(k * ph) for k, a in ((1, 0.06), (2, 0.4), (3, 1.0), (4, 0.3), (5, 0.5), (6, 0.6)))
    assert abs(pitch_hz(vib, SR) - 196) < 2  # a violin's G3
    assert pitch_hz(rng.standard_normal(SR), SR) is None


BOW = {"oscillators": [{"type": "physical", "model": "string", "exciter": "friction", "decay_s": 10, "body": "violin",
                        "body_mix": 0.65, "hardness": 0.7, "position": 0.07, "brightness": 0.6}],
       "envelopes": {"amp": {"attack_s": 0.08, "decay_s": 1, "sustain": 0.9, "release_s": 0.2}},
       "lfos": [{"shape": "sine", "rate_hz": 5.5, "retrigger": True}],
       "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.25},
                      {"source": "lfo1", "target": "amp.level", "amount": 3}]}


def test_a_wavering_held_note_is_one_note():
    y = pad(render(BOW, [{"note": 69, "dur": 2.5}]))
    assert len(am.find_notes(y)) == 1
    a = am.analyze_note(am.pick_note(y)[0])
    assert a.midi == 69 and abs(a.cents) < 15 and not a.decaying
    assert abs(a.vibrato_hz - 5.5) < 0.5 and 15 < a.vibrato_cents < 35
    assert a.inharmonic < 0.15 and a.noise < 0.2
    twice = pad(render(PLUCK, [{"note": 69, "start": 0.0, "dur": 0.4}, {"note": 69, "start": 0.5, "dur": 0.4}]))
    assert len(am.find_notes(twice)) == 2  # the same key struck again is another note


def test_a_held_note_is_matched_with_a_bow():
    note = am.pick_note(pad(render(BOW, [{"note": 69, "dur": 1.8}])))[0]
    r = am.search(note, time_s=1.0, layouts=("physical", "subtractive"), max_evals=700)
    best = r["candidates"][0]
    assert best["layout"] == "physical" and "friction" in best["variant"], [c["distance"] for c in r["candidates"]]
    p = am.finish_patch(best, r["analysis"], "b")
    assert [m["name"] for m in p["macros"]] == ["Brightness", "Vibrato"]
    assert next(m for m in p["modulation"] if m["target"] == "pitch")["via"] == "macro2"


def test_lasting_noise_is_only_for_noisy_notes():
    def longest(noise_db):
        p = {"oscillators": [{"type": "va", "wave": "triangle", "level_db": -6},
                             {"type": "noise", "color": "white", "level_db": noise_db}],
             "envelopes": {"amp": {"attack_s": 0.05, "decay_s": 0.5, "sustain": 0.9, "release_s": 0.2}}}
        a = am.analyze_note(pad(render(p, [{"note": 72, "dur": 1.5}]), 0.01))
        ps = {q.name: q for q in am.BUILDERS["wavetable"](a, "fit")[0]}
        assert not a.decaying and ps["decay"].lo == am.SOFT_DECAY_S  # (nor does a soft attack snap down)
        return ps["noise_decay"].hi, ps["noise_db"].hi
    assert longest(-24) == (0.25, -30.0) and longest(-6) == (4.0, -6.0)


def _blown_patch(**osc):
    return Patch.model_validate({"oscillators": [{"type": "physical", "model": "tube", "exciter": "lips",
                                                  "brightness": 0.5, "position": 0, "hardness": 0.5, "tongue": 1, **osc}],
                                 "envelopes": {"amp": {"attack_s": 0.005, "sustain": 1, "release_s": 0.1}}})


def test_a_late_start_is_seen_and_costs():
    y = {tg: np.asarray(engine.render(_blown_patch(hardness=0.2, tongue=tg), [Note(note=55, start=0, dur=0.6, vel=0.8)]))
         for tg in (0, 1)}
    assert am.speaks_ms(y[1]) < 20 < 60 < am.speaks_ms(y[0])
    assert am.late(y[1], 0.01) == 0 and am.late(y[0], 0.01) > 0.5
    assert am.late(y[0], 1.0) < am.late(y[0], 0.01)  # a slow recording may start slowly


def test_how_the_harmonics_enter_counts():
    """A tone whose overtones bloom late, against one where they're there at once: the same held sound."""
    t = np.arange(int(1.8 * SR)) / SR

    def tone(tau):
        x = sum(0.5 ** k * np.sin(2 * np.pi * 262 * k * t) * (1 - np.exp(-t / (tau * k + 0.004))) for k in range(1, 9))
        return np.vstack([x, x]) * 0.2
    a = am.prepare_target(tone(0.04))
    same, off = (am.distance(a, tone(tau), parts=True)[1]["bloom"] for tau in (0.04, 0.0))
    assert same < 0.05 and off > 0.3


def test_a_blown_note_is_matched_with_a_tube():
    x = np.asarray(engine.render(_blown_patch(), [Note(note=60, start=0, dur=1.8, vel=0.8)]))
    r = am.search(x, time_s=1, layouts=("physical",), max_evals=300)
    assert "physical/tube:lips:-" in r["variants"] and "physical/tube:reed:-" in r["variants"]
    best = r["candidates"][0]
    assert "tube" in best["variant"] and best["speaks_ms"] < 50
    assert all(isinstance(c["too_close_to_call"], bool) for c in r["candidates"])
    p = am.finish_patch(best, r["analysis"], "t")
    assert len(p["macros"]) == 2


def test_a_dull_fit_still_makes_a_preset():
    """A brightness near 0 rounded to just under it."""
    x = np.asarray(engine.render(_blown_patch(), [Note(note=60, start=0, dur=1.0, vel=0.8)]))
    a = am.analyze_note(x)
    for b in (0.0, 0.00004, 0.02503, 0.9999, 1.0):
        c = {"layout": "physical", "variant": "tube:lips:-", "patch": {
            "oscillators": [{"type": "physical", "model": "tube", "exciter": "lips", "brightness": b}],
            "envelopes": {"amp": {"attack_s": 0.01, "sustain": 1, "release_s": 0.1}}}}
        am.finish_patch(c, a, "t")
