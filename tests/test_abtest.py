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
    r = abtest.open_round([ex[0], {"path": ex[1], "label": "qq-bright"}, ex[2]], [ref], "closest?",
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


def _send(rid, ranking):
    """Rank by label: {"S": ["x"], ...}; labels starting with 'anchor' find the anchor."""
    rd = studio.RENDERS / "ab" / rid
    meta = json.loads((rd / "round.json").read_text())
    ids = {("anchor" if e.get("anchor") else e["label"]): e["id"] for e in meta["examples"]}
    (rd / "result.json").write_text(json.dumps({"tiers": {t: [ids[x] for x in xs] for t, xs in ranking.items()}}))


def test_a_series_places_every_version_against_one_anchor(renders):
    x, y, z = (_wav(renders / f"{n}.wav", 0.1, f) for n, f in (("x", 440), ("y", 550), ("z", 660)))
    saved = _wav(renders / "saved.wav", 0.1, 330)
    r1 = abtest.open_round([{"path": x, "label": "x"}, {"path": y, "label": "y"}], open_browser=False,
                           series="Violin melody", anchor={"path": saved, "label": "saved"})
    assert r1["anchor_added"] and r1["examples"] == 3
    _wav(renders / "saved.wav", 0.3, 880)  # re-rendered at the same path: the series keeps its copy
    _send(r1["round"], {"S": ["x"], "B": ["anchor"], "C": ["y"]})
    res = abtest.results(r1["round"])
    assert res["anchor"]["tier"] == "B"
    vs = {e["label"]: e["vs_anchor"] for t in res["tiers"] for e in t["examples"]}
    assert vs == {"x": 2, "y": -1, "anchor: saved": 0}

    r2 = abtest.open_round([{"path": y, "label": "y"}, {"path": z, "label": "z"}], open_browser=False,
                           series="violin melody")  # the same series, any spelling
    assert r2["anchor_added"]
    _send(r2["round"], {"S": ["z"], "A": ["anchor", "y"]})
    tab = abtest.results(r2["round"])["series_table"]
    assert [a["tier"] for a in tab["anchor_tiers"]] == ["B", "A"]  # the anchor moved: the company did
    assert [(v["label"], v["mean_vs_anchor"]) for v in tab["versions"]] == [("x", 2.0), ("z", 1.0), ("y", -0.5)]
    assert len(tab["versions"][2]["rounds"]) == 2  # the same file in two rounds is one version


def test_series_mistakes_are_refused_and_an_anchor_among_the_examples_is_not_doubled(renders):
    a, b = _wav(renders / "a.wav", 0.1), _wav(renders / "b.wav", 0.1, 550)
    with pytest.raises(ValueError, match="give its anchor"):
        abtest.open_round([a, b], open_browser=False, series="new")
    with pytest.raises(ValueError, match="give series"):
        abtest.open_round([a, b], open_browser=False, anchor=a)
    r = abtest.open_round([a, b], open_browser=False, series="s", anchor=a)
    assert not r["anchor_added"] and r["examples"] == 2
    with pytest.raises(ValueError, match="already has an anchor"):
        abtest.open_round([a, b], open_browser=False, series="s", anchor=b)
    t = np.arange(3 * SR) / SR  # a 3 s example beside a 1 s anchor
    wavfile.write(renders / "long.wav", SR, (0.1 * np.sin(2 * np.pi * 300 * t)).astype(np.float32))
    r = abtest.open_round([str(renders / "long.wav"), b], open_browser=False, series="s")
    assert "same notes" in r["warnings"][0]
