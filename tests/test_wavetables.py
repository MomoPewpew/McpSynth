"""Custom wavetables: hand-written harmonics or imported WAV cycles, band-limited per note like the built-ins."""
import numpy as np
import pytest
from scipy.io import wavfile
from mcpsynth import engine, tables
from mcpsynth.schema import Patch, Note, WaveTable

SR = engine.SR
NOTE = [Note(note=57, start=0, dur=0.5)]


def render(p):
    return np.asarray(engine.render(Patch.model_validate(p), NOTE), dtype=np.float64)


def test_a_single_harmonic_is_the_built_in_sine():
    osc = {"type": "wavetable", "position": 0}
    a = render({"oscillators": [dict(osc, table="basic")]})
    b = render({"oscillators": [dict(osc, table="pure")], "wavetables": [{"name": "pure", "harmonics": [[1]]}]})
    assert np.allclose(a, b, atol=1e-6)


def test_an_imported_cycle_keeps_its_shape(tmp_path):
    n = 600
    t = np.arange(n) / n
    cyc = np.sin(2 * np.pi * t) + 0.5 * np.sin(6 * np.pi * t + 1) + 0.25 * np.sin(10 * np.pi * t - 0.4)
    wavfile.write(tmp_path / "c.wav", 44100, cyc.astype(np.float32))
    r = tables.import_wav(str(tmp_path / "c.wav"))
    assert r["frames"] == 1
    fr = tables.build_frames("x", 110.0, SR, spectra=WaveTable(name="x", data=r["data"]).spectra())
    want = np.interp(np.arange(tables.TABLE_LEN) / tables.TABLE_LEN, t, cyc, period=1)
    assert np.corrcoef(fr[0], want)[0, 1] > 0.9999
    assert np.array_equal(fr[0], fr[1])  # one cycle is doubled: nothing to morph


def test_multi_frame_files_pick_frames_evenly(tmp_path):
    t = np.arange(2048) / 2048
    frames = [np.sin(2 * np.pi * t * (1 + (i % 2))) for i in range(10)]  # alternating fundamental / 2nd harmonic
    wavfile.write(tmp_path / "w.wav", 48000, np.concatenate(frames).astype(np.float32))
    r = tables.import_wav(str(tmp_path / "w.wav"), max_frames=2)
    s = WaveTable(name="w", data=r["data"]).spectra()
    assert r["frames"] == 2 and abs(s[0, 0]) > 100 * abs(s[0, 1]) and abs(s[1, 1]) > 100 * abs(s[1, 0])  # frames 0 and 9


def test_high_notes_drop_harmonics_above_nyquist():
    sp = WaveTable(name="saw", harmonics=[[1 / k for k in range(1, 257)]]).spectra()
    fr = tables.build_frames("saw", 4000.0, SR, spectra=sp)
    mag = np.abs(np.fft.rfft(fr[0]))
    assert mag[int(0.45 * SR // 4000) + 1:].max() < 1e-9 * mag.max()


def test_position_morphs_between_frames():
    p = {"oscillators": [{"type": "wavetable", "table": "m", "position": 0}],
         "wavetables": [{"name": "m", "harmonics": [[1], [0, 0, 1]]}]}
    lo = render(p)
    p["oscillators"][0]["position"] = 1
    hi = render(p)
    spec = lambda x: np.abs(np.fft.rfft(x[0, 2000:20000]))
    f = np.fft.rfftfreq(18000, 1 / SR)
    third = lambda x: spec(x)[np.argmin(np.abs(f - 660))] / spec(x)[np.argmin(np.abs(f - 220))]
    assert third(lo) < 0.01 and third(hi) > 100


def test_granular_reads_custom_tables():
    x = render({"oscillators": [{"type": "granular", "table": "m", "density_hz": 40}],
                "wavetables": [{"name": "m", "harmonics": [[1, 0.5, 0.25]]}]})
    assert np.abs(x).max() > 0.01


@pytest.mark.parametrize("extra, msg", [
    ({"oscillators": [{"type": "wavetable", "table": "nope"}]}, "neither a built-in table"),
    ({"wavetables": [{"name": "a", "harmonics": [[1]]}, {"name": "a", "harmonics": [[1]]}]}, "names must be different"),
    ({"wavetables": [{"name": "a", "harmonics": [[1]], "data": "AAAA"}]}, "exactly one"),
    ({"wavetables": [{"name": "formant", "harmonics": [[1]]}]}, "built-in"),
    ({"wavetables": [{"name": "a", "harmonics": [[0, 0]]}]}, "silent"),
    ({"wavetables": [{"name": "a", "data": "AAAA"}]}, "frames of 256"),
    ({"wavetables": [{"name": "a", "data": "not base64!"}]}, "base64"),
])
def test_invalid(extra, msg):
    p = {"oscillators": [{"type": "va"}], **extra}
    with pytest.raises(Exception, match=msg):
        Patch.model_validate(p)
