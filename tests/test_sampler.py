"""Sampler: the sample store, zones, loops, and SFZ import."""
import json

import numpy as np
import pytest
from pydantic import ValidationError

from mcpsynth import engine, samples, sfz
from mcpsynth.schema import Note, Patch

SR = engine.SR
ENV = {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 0.05}}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("MCPSYNTH_SAMPLE_DIR", str(tmp_path / "store"))
    return tmp_path


def tone(sr, secs, f0, ch=1, decay=0.0):
    t = np.arange(int(sr * secs)) / sr
    x = np.sin(2 * np.pi * f0 * t) * np.exp(-decay * t) * 0.5
    return np.stack([x] * ch)


def put(store, name, x, sr, bits=24):
    p = store / name
    p.write_bytes(samples.write_wav_bytes(x, sr, bits))
    return p


def peak_hz(x):
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 18))
    return np.argmax(sp) * SR / (1 << 18)


def test_wav_roundtrip_and_hash_is_content(store):
    x = tone(44100, 0.2, 440, ch=2)
    h1, w = samples.import_file(put(store, "a.wav", x, 44100))
    h2, _ = samples.import_file(put(store, "b.wav", x, 44100))
    assert h1 == h2 and len(h1) == 32 and samples.exists(h1)
    assert w.sr == 44100 and w.data.shape == (2, 8820)
    assert np.max(np.abs(w.data - x)) < 2e-7  # 24-bit
    h3, w3 = samples.import_file(put(store, "c.wav", x, 44100), max_seconds=0.1)
    assert h3 != h1 and w3.data.shape[1] == 4410 and abs(w3.data[0, -1]) < 1e-3  # trimmed, faded


def test_pitch_follows_root_and_file_rate(store):
    # a 440 Hz tone recorded at an off-standard 47 kHz, declared as A4: plays at 440 on A4, an octave up on A5
    h, _ = samples.import_file(put(store, "a.wav", tone(47000, 1.0, 440), 47000))
    p = Patch.model_validate({"oscillators": [{"type": "sampler", "zones": [{"sample": h, "root": 69}]}], "envelopes": ENV})
    x = engine.render(p, [Note(note=69, dur=0.5), Note(note=81, start=0.6, dur=0.3)])[0]
    assert abs(peak_hz(x[int(0.05 * SR):int(0.45 * SR)]) - 440) < 1
    assert abs(peak_hz(x[int(0.65 * SR):int(0.85 * SR)]) - 880) < 2


def test_zones_pick_by_key_and_velocity(store):
    lo = samples.import_file(put(store, "lo.wav", tone(48000, 1, 220), 48000))[0]
    soft = samples.import_file(put(store, "s.wav", tone(48000, 1, 440), 48000))[0]
    loud = samples.import_file(put(store, "l.wav", tone(48000, 1, 660), 48000))[0]
    zones = [{"sample": lo, "root": 57, "hi_key": 59, "keytrack": 0},
             {"sample": soft, "root": 69, "lo_key": 60, "hi_vel": 0.5, "keytrack": 0},
             {"sample": loud, "root": 69, "lo_key": 60, "lo_vel": 0.5, "keytrack": 0}]
    p = Patch.model_validate({"oscillators": [{"type": "sampler", "zones": zones}], "envelopes": ENV})
    f = lambda n, v: peak_hz(engine.render(p, [Note(note=n, dur=0.4, vel=v)])[0][int(0.05 * SR):int(0.35 * SR)])
    assert abs(f(50, 0.9) - 220) < 1
    assert abs(f(72, 0.3) - 440) < 1
    assert abs(f(72, 0.9) - 660) < 1


def test_sustain_loop_holds_then_plays_out(store):
    # a 0.3 s sample looped while held: still sounding at 1.5 s; after key-up it plays to its end and stops
    h = samples.import_file(put(store, "a.wav", tone(48000, 0.3, 440), 48000))[0]
    z = {"sample": h, "root": 69, "loop": "sustain", "loop_start": 4800, "loop_end": 4800 + 4800}
    p = Patch.model_validate({"oscillators": [{"type": "sampler", "zones": [z]}],
                              "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 2.0}}})
    x = engine.render(p, [Note(note=69, dur=1.6)])[0]
    assert np.abs(x[int(1.4 * SR):int(1.5 * SR)]).max() > 0.1
    tail = x[int(1.6 * SR) + int(0.2 * SR):int(1.6 * SR) + int(0.4 * SR)]
    assert np.abs(np.diff(tail)).max() < 1e-5  # silent: only the output's DC blocker settling


def test_round_robin_and_random_variations(store):
    a = samples.import_file(put(store, "a.wav", tone(48000, 0.3, 300), 48000))[0]
    b = samples.import_file(put(store, "b.wav", tone(48000, 0.3, 500), 48000))[0]
    rr = [{"sample": a, "root": 60, "keytrack": 0, "seq_length": 2, "seq_position": 1},
          {"sample": b, "root": 60, "keytrack": 0, "seq_length": 2, "seq_position": 2}]
    p = Patch.model_validate({"oscillators": [{"type": "sampler", "zones": rr}], "envelopes": ENV})
    x = engine.render(p, [Note(note=60, start=0.5 * i, dur=0.25) for i in range(4)])[0]
    fs = [round(peak_hz(x[int((0.5 * i + 0.03) * SR):int((0.5 * i + 0.23) * SR)]) / 100) for i in range(4)]
    assert fs == [3, 5, 3, 5]


def test_missing_sample_and_bad_zones(store):
    p = Patch.model_validate({"oscillators": [{"type": "sampler", "zones": [{"sample": "0" * 32}]}]})
    with pytest.raises(ValueError, match="not in the sample store"):
        engine.render(p, [Note(note=60)])
    for bad in ({"sample": "x"}, {"sample": "0" * 32, "lo_key": 70, "hi_key": 60},
                {"sample": "0" * 32, "loop": "forward", "loop_start": 10, "loop_end": 5}):
        with pytest.raises(ValidationError):
            Patch.model_validate({"oscillators": [{"type": "sampler", "zones": [bad]}]})
    with pytest.raises(ValidationError):  # neither or both
        Patch.model_validate({"oscillators": [{"type": "sampler"}]})
    with pytest.raises(ValidationError):  # samplers can't drive other oscillators
        Patch.model_validate({"oscillators": [{"type": "sampler", "zones": [{"sample": "0" * 32}]},
                                              {"type": "va", "fm_from": 1}]})


def test_sfz_import(store):
    d = store / "inst"
    (d / "samples").mkdir(parents=True)
    for k, f in ((48, 130.81), (60, 261.63)):
        for v, amp in ((1, 0.2), (2, 0.5), (3, 0.9)):
            put(d / "samples", f"n{k}_v{v}.wav", tone(44100, 0.5, f) * amp, 44100)
    put(d / "samples", "rel.wav", tone(44100, 0.1, 100), 44100)
    (d / "inst.sfz").write_text("""
// test instrument
#define $DIR samples
<control> default_path=$DIR/
<global> ampeg_release=0.7 amp_veltrack=90
<group> trigger=release
<region> sample=rel.wav
<group>
<region> sample=n48_v1.wav lokey=c3 hikey=d#3 pitch_keycenter=c3 lovel=1 hivel=40
<region> sample=n48_v2.wav lokey=c3 hikey=d#3 pitch_keycenter=c3 lovel=41 hivel=90
<region> sample=n48_v3.wav lokey=c3 hikey=d#3 pitch_keycenter=c3 lovel=91 hivel=127 tune=-5
<region> sample=n60_v1.wav lokey=60 hikey=72 pitch_keycenter=60 lovel=1 hivel=40 volume=-3
<region> sample=n60_v2.wav lokey=60 hikey=72 pitch_keycenter=60 lovel=41 hivel=90
<region> sample=n60_v3.wav lokey=60 hikey=72 pitch_keycenter=60 lovel=91 hivel=127 /* loud */
""")
    r = sfz.import_sfz(d / "inst.sfz", max_layers=2)
    assert r["zones"] == 5 and r["samples"] == 5 and r["keys"] == [0, 127]
    assert any("release zones" in n for n in r["notes"]) and r["hints"]["amp_release_s"] == 0.7
    zones = json.loads((store / "store" / f"{r['instrument']}.json").read_text())
    # 2 of 3 layers kept (softest, loudest), widened to cover every velocity
    z48 = sorted((z for z in zones if z["root"] == 48), key=lambda z: z.get("lo_vel", 0))
    assert z48[0].get("lo_vel", 0) == 0 and z48[0]["hi_vel"] == pytest.approx(40.5 / 127, abs=1e-6)
    assert z48[1]["lo_vel"] == pytest.approx(40.5 / 127, abs=1e-6) and "hi_vel" not in z48[1]
    assert z48[1]["tune_cents"] == -5
    rel = [z for z in zones if z.get("trigger") == "release"]
    assert len(rel) == 1 and rel[0]["sample"] != z48[0]["sample"]
    p = Patch.model_validate({"oscillators": [{"type": "sampler", "instrument": r["instrument"]}], "envelopes": ENV})
    x = engine.render(p, [Note(note=60, dur=0.3, vel=0.9)])[0]
    assert abs(peak_hz(x[int(0.03 * SR):int(0.28 * SR)]) - 261.63) < 1


def test_sfz_note_names():
    assert sfz.note_value("c4") == 60 and sfz.note_value("C#4") == 61 and sfz.note_value("db4") == 61
    assert sfz.note_value("a0") == 21 and sfz.note_value("64") == 64 and sfz.note_value("x") is None


# ---- granular from samples

def test_granular_sample_position_scrubs_and_pitch_follows_root(store):
    # first half 300 Hz, second half 700 Hz: position picks the half; a note an octave over sample_root doubles it
    sr = 48000
    t = np.arange(sr) / sr
    x = np.where(t < 0.5, np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 700 * t))[None] * 0.5
    h = samples.import_file(put(store, "two.wav", x, sr))[0]
    def cloud(pos, note):
        p = Patch.model_validate({"oscillators": [{"type": "granular", "sample": h, "sample_root": 60, "position": pos,
                                                   "position_spread": 0, "density_hz": 40, "grain_ms": 60}],
                                  "envelopes": ENV})
        return engine.render(p, [Note(note=note, dur=1.0)])[0][int(0.2 * SR):int(0.9 * SR)]
    # (a cloud of windowed grains smears the spectrum: within 3%)
    assert abs(peak_hz(cloud(0.2, 60)) / 300 - 1) < 0.03
    assert abs(peak_hz(cloud(0.8, 60)) / 700 - 1) < 0.03
    assert abs(peak_hz(cloud(0.2, 72)) / 600 - 1) < 0.03


def test_granular_sample_needs_no_table_and_reports_missing(store):
    p = Patch.model_validate({"oscillators": [{"type": "granular", "sample": "0" * 32, "table": "anything"}]})
    with pytest.raises(ValueError, match="not in the sample store"):
        engine.render(p, [Note(note=60)])


# ---- granular from the live input (offline: input_preview stands in)

def _two_tone(store):
    t = np.arange(3 * SR) / SR
    x = np.where(t < 1.5, np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 700 * t))[None] * 0.5
    return samples.import_file(put(store, "two.wav", x, SR))[0]


def _live(h, **kw):
    return Patch.model_validate({"oscillators": [{"type": "granular", "live_input": True, "input_preview": h,
                                                  "input_seconds": 2, "position_spread": 0, "density_hz": 40,
                                                  "grain_ms": 60, **kw}], "envelopes": ENV})


def test_live_position_reads_back_in_time_and_pitch_follows_root(store):
    # the input switches 300 -> 700 Hz at 1.5 s; at 1.6-2.3 s, position 0 hears 700 and 1 s back (0.5 of 2 s) 300
    h = _two_tone(store)
    seg = lambda p: engine.render(p, [Note(note=60, dur=3.0)])[0][int(1.6 * SR):int(2.3 * SR)]
    assert abs(peak_hz(seg(_live(h, position=0.0))) / 700 - 1) < 0.03
    assert abs(peak_hz(seg(_live(h, position=0.5))) / 300 - 1) < 0.03
    assert abs(peak_hz(seg(_live(h, position=0.0, semitones=12))) / 1400 - 1) < 0.03


def test_live_input_without_preview_or_frozen_is_silent_offline(store):
    h = _two_tone(store)
    for p in (_live(None), _live(h, freeze=1.0)):  # nothing recorded
        assert np.abs(engine.render(p, [Note(note=60, dur=1.0)])).max() < 1e-6


def test_live_input_validation(store):
    h = _two_tone(store)
    base = {"type": "granular", "live_input": True}
    with pytest.raises(ValidationError, match="reads one of"):
        Patch.model_validate({"oscillators": [{**base, "sample": h}]})
    with pytest.raises(ValidationError, match="need live_input"):
        Patch.model_validate({"oscillators": [{"type": "granular", "freeze": 1}]})
    ok = {"oscillators": [base], "macros": [{"name": "F"}],
          "modulation": [{"source": "macro1", "target": "osc1.freeze", "amount": 1}]}
    Patch.model_validate(ok)
    for src in ("velocity", "lfo1"):
        bad = {**ok, "lfos": [{"shape": "sine"}], "modulation": [{"source": src, "target": "osc1.freeze", "amount": 1}]}
        with pytest.raises(ValidationError, match="only macros and mod_wheel"):
            Patch.model_validate(bad)
    with pytest.raises(ValidationError, match="supports"):  # freeze needs live_input
        Patch.model_validate({"oscillators": [{"type": "granular"}], "macros": [{"name": "F"}],
                              "modulation": [{"source": "macro1", "target": "osc1.freeze", "amount": 1}]})


# ---- release-triggered zones

def test_release_zones_play_at_key_up_past_the_filter_and_fade_with_hold_time(store):
    att = samples.import_file(put(store, "a.wav", tone(48000, 2.0, 220), 48000))[0]
    rel = samples.import_file(put(store, "r.wav", tone(48000, 0.4, 3000), 48000))[0]
    def patch(rt=0.0):
        return Patch.model_validate({"oscillators": [{"type": "sampler", "zones": [
            {"sample": att, "root": 57}, {"sample": rel, "root": 60, "keytrack": 0, "trigger": "release", "rt_decay": rt}]}],
            "filters": [{"type": "lowpass", "cutoff_hz": 300, "slope_db": 24}],
            "envelopes": {"amp": {"attack_s": 0.001, "sustain": 1.0, "release_s": 0.02}}})
    x = engine.render(patch(), [Note(note=60, dur=0.5)])[0]
    before, after = x[int(0.1 * SR):int(0.45 * SR)], x[int(0.55 * SR):int(0.85 * SR)]
    assert abs(peak_hz(after) - 3000) < 5  # the 3 kHz release noise, untouched by the 300 Hz lowpass
    assert np.abs(after).max() > 0.1 and peak_hz(before) < 400  # and none of it while held
    # rt_decay 10 dB/s, held 1 s: 10 dB quieter than held 0 s... compare holds of 0.5 s and 1.5 s
    lvl = lambda d: np.abs(engine.render(patch(10), [Note(note=60, dur=d)])[0][int((d + 0.1) * SR):int((d + 0.3) * SR)]).max()
    assert abs(20 * np.log10(lvl(0.5) / lvl(1.5)) - 10) < 0.5
