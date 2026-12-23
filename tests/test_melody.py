"""Melody renders for matched patches: the tune, transcribing a phrase, and the renders beside the recording."""
import numpy as np
import pytest

from mcpsynth import engine, melody, samples, sfz
from mcpsynth.schema import Note, Patch

SR = engine.SR
SAW = {"oscillators": [{"type": "va", "wave": "saw"}], "filters": [{"type": "lowpass", "cutoff_hz": 3000}],
       "envelopes": {"amp": {"attack_s": 0.01, "sustain": 1.0, "release_s": 0.08}}}


def test_the_tune_sits_inside_a_wide_range_and_centres_on_a_narrow_one():
    for keys in ([55, 100], [40, 70], [60, 62]):
        notes, phrases, end = melody.tune(melody.base_key(keys))
        lo, hi = min(n["note"] for n in notes), max(n["note"] for n in notes)
        if keys[1] - keys[0] >= hi - lo:
            assert keys[0] <= lo and hi <= keys[1]
        else:
            assert abs((lo + hi) / 2 - (keys[0] + keys[1]) / 2) <= 1
    assert len(phrases) == 3 and [round(v, 1) for _, _, v in phrases] == [0.9, 0.3, 0.8]
    assert end > notes[-1]["start"] + notes[-1]["dur"]


def test_slurred_notes_are_split_by_pitch():
    """A legato line has one onset; its notes are found where the pitch moves (vibrato isn't a new note)."""
    keys = [(0.0, 60, 0.6), (0.6, 64, 0.5), (1.1, 62, 0.7), (2.2, 67, 0.15), (2.4, 69, 0.15), (2.6, 72, 0.8)]
    p = {**SAW, "voice": {"mode": "legato"},
         "lfos": [{"shape": "sine", "rate_hz": 5}], "modulation": [{"source": "lfo1", "target": "pitch", "amount": 0.25}]}
    nts = [Note(note=k, start=s, dur=d + (0.02 if s < 2 else -0.04), vel=0.8) for s, k, d in keys]
    x = np.asarray(engine.render(Patch.model_validate(p), nts), float)
    got = melody.transcribe(x)
    assert [n["note"] for n in got] == [k for _, k, _ in keys]
    for g, (s, _, _) in zip(got, keys):
        assert abs(g["start"] - s) < 0.1


def test_a_phrase_is_played_beside_the_recording_at_its_levels(tmp_path):
    nts = [Note(note=k, start=0.5 * i, dur=0.4, vel=v) for i, (k, v) in enumerate([(60, 1), (67, 0.3), (64, 0.7)])]
    rec = np.asarray(engine.render(Patch.model_validate({**SAW, "filters": [{"type": "lowpass", "cutoff_hz": 900}]}),
                                   nts), float)
    r = melody.for_recording(rec, [SAW, SAW], tmp_path, "t", 60)
    assert r["melody_notes"] == 3 and len(r["melody_wavs"]) == 2
    from mcpsynth.audiomatch import load_audio
    ref, y = load_audio(r["melody_reference_wav"]), load_audio(r["melody_wavs"][0])
    assert ref.shape == y.shape
    lv = [[20 * np.log10(np.sqrt(np.mean(z[:, int((0.5 * i + 0.05) * SR):int((0.5 * i + 0.35) * SR)] ** 2)))
           for i in range(3)] for z in (ref, y)]
    d = np.array(lv[1]) - np.array(lv[0])
    assert np.ptp(d) < 1.5, d  # the soft note stays soft


def test_one_note_gets_the_tune_and_no_reference(tmp_path):
    rec = np.asarray(engine.render(Patch.model_validate(SAW), [Note(note=57, dur=1.0)]), float)
    r = melody.for_recording(rec, [SAW], tmp_path, "one", 57)
    assert r["melody_reference_wav"] is None and r["melody_notes"] == len(melody.tune(57)[0])


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("MCPSYNTH_SAMPLE_DIR", str(tmp_path / "store"))
    return tmp_path


def test_an_instrument_and_a_patch_play_the_same_tune(store):
    d = store / "inst"
    d.mkdir()
    for k in (48, 60, 72):
        t = np.arange(int(1.5 * 44100)) / 44100
        x = 0.3 * np.sin(2 * np.pi * 440 * 2 ** ((k - 69) / 12) * t)[None]
        (d / f"n{k}.wav").write_bytes(samples.write_wav_bytes(x, 44100, 24))
    (d / "i.sfz").write_text("<group>\n" + "\n".join(
        f"<region> sample=n{k}.wav lokey={k - 6} hikey={k + 5} pitch_keycenter={k}" for k in (48, 60, 72)))
    inst = sfz.import_sfz(d / "i.sfz")["instrument"]
    r = melody.for_instrument(SAW, inst, [48, 60, 72], store / "out", "x")
    from mcpsynth.audiomatch import load_audio
    a, b = load_audio(r["melody_instrument_wav"]), load_audio(r["melody_patch_wav"])
    from mcpsynth.analysis import loudness_lufs
    assert a.shape == b.shape
    for z in (a, b):  # the same loudness, never clipped
        assert abs(loudness_lufs(z, SR) - melody.LUFS) < 0.5 and np.abs(z).max() <= 0.9
    assert r["melody_keys"] == [46, 73]  # 27 keys centred on 48-72, a narrower range
