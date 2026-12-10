import json
import urllib.request

import numpy as np
import pytest
from scipy.io import wavfile

from mcpsynth import abtest, studio
from mcpsynth.analysis import loudness_lufs

SR = 48000


@pytest.fixture
def renders(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "RENDERS", tmp_path / "renders")
    return tmp_path


def _wav(path, amp, f=440.0, ch=2):
    t = np.arange(SR) / SR
    y = amp * np.sin(2 * np.pi * f * t)
    wavfile.write(path, SR, np.ascontiguousarray(np.stack([y] * ch).T.astype(np.float32)))
    return str(path)


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def test_round_serves_page_and_reads_tiers(renders):
    ex = [_wav(renders / f"e{i}.wav", a) for i, a in enumerate((0.05, 0.3, 0.6))]
    ref = _wav(renders / "rec.wav", 0.2, 330.0, ch=1)
    r = abtest.open_round([ex[0], {"path": ex[1], "label": "qq-bright"}, ex[2]], [ref], "closest?", blind=True,
                          open_browser=False, seed=1)
    rd = studio.RENDERS / "ab" / r["round"]
    meta = json.loads((rd / "round.json").read_text())
    # matched loudness, one shared gain
    louds = [loudness_lufs(wavfile.read(rd / e["file"])[1].T.astype(float), SR) for e in meta["examples"]]
    assert max(louds) - min(louds) < 0.1
    page = urllib.request.urlopen(r["url"], timeout=5).read().decode()
    assert "closest?" in page and "/*ROUND*/null" not in page and "qq-bright" not in page  # blind
    assert abtest.results(r["round"])["submitted"] is False
    ids = [e["id"] for e in meta["examples"]]
    bright = next(e["id"] for e in meta["examples"] if e["label"] == "qq-bright")
    others = [i for i in ids if i != bright]
    out = _post(f"{r['url']}submit", {"tiers": {"S": [bright], "B": [others[0]]}, "comment": "nice",
                                       "plays": {bright: 3}})
    assert out["submission"] == 1
    res = abtest.results(r["round"], wait_s=1)
    assert res["submitted"] and res["comment"] == "nice"
    assert res["tiers"][0]["examples"][0]["label"] == "qq-bright" and res["tiers"][0]["examples"][0]["plays"] == 3
    assert res["tiers"][0]["examples"][0]["path"] == ex[1]
    assert [e["id"] for e in res["unranked"]] == [others[1]]
    assert _post(f"{r['url']}submit", {"tiers": {}})["submission"] == 2
    assert len(abtest.results(r["round"])["unranked"]) == 3


def test_round_rejects_bad_input(renders):
    a = _wav(renders / "a.wav", 0.1)
    with pytest.raises(ValueError):
        abtest.open_round([a], open_browser=False)
    with pytest.raises(FileNotFoundError):
        abtest.open_round([a, str(renders / "missing.wav")], open_browser=False)
    with pytest.raises(ValueError):
        abtest.open_round([a, a], tiers=["S", "S"], open_browser=False)
    with pytest.raises(ValueError):
        abtest.results("../etc")
