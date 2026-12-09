"""Agent side of the plugin protocol, against a fake instance.json (the real worker is covered by
rust/plugin/examples/headless.rs)."""
import json
import time

import pytest

from mcpsynth import instances


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("MCPSYNTH_DATA", str(tmp_path))

    def make(iid, name, age=0.0):
        d = tmp_path / "instances" / iid
        (d / "test").mkdir(parents=True)
        (d / "instance.json").write_text(json.dumps({"id": iid, "name": name, "heartbeat_unix": time.time() - age,
                                                     "loaded": {"name": "Init"}, "test": [], "unsupported": []}))
        return d
    return make


def test_send_numbers_and_get_orders(data):
    d = data("a1", "synth 13")
    r = instances.send_to_instance("Synth 13", [{"name": "Pad A", "oscillators": [{"type": "va"}]},
                                                {"name": "Pad B", "oscillators": [{"type": "va"}]}])
    assert r["written"] == ["01-pad-a.json", "02-pad-b.json"]
    r = instances.send_to_instance("synth 13", [{"name": "Pad C", "oscillators": [{"type": "va"}]}])
    assert r["written"] == ["03-pad-c.json"]
    g = instances.get_instance("synth 13")
    assert [e["index"] for e in g["test_bin"]] == [1, 2, 3] and g["test_bin"][2]["patch"]["name"] == "Pad C"
    (d / "rejected").mkdir()
    (d / "test" / "02-pad-b.json").rename(d / "rejected" / "02-pad-b.json")
    assert instances.get_instance("synth 13")["rejected"] == ["Pad B"]


def test_invalid_patch_writes_nothing(data):
    d = data("a1", "synth 1")
    with pytest.raises(Exception):
        instances.send_to_instance("synth 1", [{"name": "ok", "oscillators": [{"type": "va"}]},
                                               {"oscillators": [{"type": "va", "wave": "nope"}]}])
    assert list((d / "test").glob("*.json")) == []


def test_name_resolution(data):
    data("a1", "synth 1")
    data("a2", "synth 2", age=60)   # dead
    data("a3", "synth 2")           # alive, same name: the alive one wins
    assert instances.find_instance("synth 2").name == "a3"
    assert [i["name"] for i in instances.list_instances()] == ["synth 1", "synth 2"]
    with pytest.raises(ValueError, match="no plugin instance"):
        instances.find_instance("synth 9")
    data("a4", "synth 1")
    with pytest.raises(ValueError, match="2 instances"):
        instances.find_instance("synth 1")


def test_closed_daw_picks_the_instance_heard_from_last(data):
    data("b1", "synth 1", age=3600)
    data("b2", "synth 1", age=120)
    data("b3", "synth 1", age=7200)
    assert instances.find_instance("synth 1").name == "b2"
