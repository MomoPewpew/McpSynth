"""Rebuild recipes: a sampler preset's source rebuilds its instrument on another computer, with the same id."""
import functools
import http.server
import io
import tarfile
import threading
import zipfile

import numpy as np
import pytest
from pydantic import ValidationError

from mcpsynth import fetch, samples, sfz
from mcpsynth.schema import Patch

SFZ = """<global> ampeg_release=0.4
<region> sample=samples/lo.wav lokey=0 hikey=59 pitch_keycenter=48
<region> sample=samples/hi.wav lokey=60 hikey=127 pitch_keycenter=72
<group> trigger=release rt_decay=3
<region> sample=samples/rel.wav
"""


def _pack(root):
    """A small SFZ pack in root/Pack/."""
    d = root / "Pack"
    (d / "samples").mkdir(parents=True)
    (d / "sfz").mkdir()
    for name, f in (("lo", 130.8), ("hi", 523.3), ("rel", 2000.0)):
        t = np.arange(4800) / 48000
        (d / "samples" / f"{name}.wav").write_bytes(samples.write_wav_bytes(np.sin(2 * np.pi * f * t)[None] * 0.3, 48000, 24))
    (d / "sfz" / "Pack.sfz").write_text(SFZ.replace("samples/", "../samples/"))
    return d


@pytest.fixture
def server(tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.RequestHandlerClass.log_message = lambda *a: None
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield web, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _stores(tmp_path, monkeypatch, name):
    monkeypatch.setenv("MCPSYNTH_SAMPLE_DIR", str(tmp_path / name / "samples"))
    monkeypatch.setenv("MCPSYNTH_DATA", str(tmp_path / name))


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_recipe_rebuilds_the_same_instrument_elsewhere(tmp_path, monkeypatch, server, kind):
    web, base = server
    pack = _pack(tmp_path / "src")
    # the user's computer: import from the extracted pack
    _stores(tmp_path, monkeypatch, "mine")
    r = sfz.import_sfz(pack / "sfz" / "Pack.sfz", max_layers=4)
    src = fetch.source_template(pack / "sfz" / "Pack.sfz", 4, None, (0, 127), f"{base}/pack.{kind}")
    assert src["sfz"] == "sfz/Pack.sfz"
    # the publisher's archive of the same pack
    if kind == "zip":
        with zipfile.ZipFile(web / "pack.zip", "w") as z:
            for f in pack.rglob("*"):
                z.write(f, "Pack/" + f.relative_to(pack).as_posix())
    else:
        with tarfile.open(web / "pack.tar", "w:gz") as t:
            t.add(pack, "Pack")
    patch = {"oscillators": [{"type": "sampler", "instrument": r["instrument"], "source": src}]}
    # another computer: empty store
    _stores(tmp_path, monkeypatch, "theirs")
    with pytest.raises(ValueError, match="fetch_samples"):
        samples.load_zones(r["instrument"])
    out = fetch.fetch_patch(patch)
    assert out["oscillators"][0]["status"] == "fetched"
    assert out["patch"]["oscillators"][0]["instrument"] == r["instrument"]
    assert len(samples.load_zones(r["instrument"])) == 3
    assert fetch.fetch_patch(patch)["oscillators"][0]["status"] == "present"


def test_archive_paths_stay_inside(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError, match="outside"):
        fetch._extract(bad, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()
    notarc = tmp_path / "x.rar"
    notarc.write_bytes(b"Rar!\x1a\x07\x00")
    with pytest.raises(ValueError, match="not a zip, tar or 7z"):
        fetch._extract(notarc, tmp_path / "out2")


def test_source_rules_and_share_problems():
    inst = "0" * 32
    src = {"url": "https://example.org/pack.zip", "sfz": "Pack.sfz"}
    Patch.model_validate({"oscillators": [{"type": "sampler", "instrument": inst, "source": src}]})
    for bad in ({**src, "url": "file:///etc/passwd"}, {"url": src["url"]}):
        with pytest.raises(ValidationError):
            Patch.model_validate({"oscillators": [{"type": "sampler", "instrument": inst, "source": bad}]})
    with pytest.raises(ValidationError, match="goes with instrument"):
        Patch.model_validate({"oscillators": [{"type": "sampler", "zones": [{"sample": inst}], "source": src}]})
    ok = Patch.model_validate({"oscillators": [{"type": "sampler", "instrument": inst, "source": src}]})
    assert fetch.share_problems(ok) == []
    for osc, why in (({"type": "sampler", "instrument": inst}, "no source"),
                     ({"type": "sampler", "zones": [{"sample": inst}]}, "directly"),
                     ({"type": "granular", "sample": inst}, "store")):
        assert why in fetch.share_problems(Patch.model_validate({"oscillators": [osc]}))[0]


def test_source_template():
    t = fetch.source_template("/x/Pack/sfz_daw/Piano.sfz", 2, 8.0, (21, 108))
    assert t == {"sfz": "sfz_daw/Piano.sfz", "max_layers": 2, "max_seconds": 8.0, "lowest_key": 21, "highest_key": 108}
