"""Partials from recordings: a patch with known partials (tuning, level, fade) is fitted back from its own hits,
including one partial the starting patch lacks."""
import math

from mcpsynth import partials as pt
from mcpsynth import roundrobin as rr


def _sine(semi, cents, level, decay):
    return {"type": "va", "wave": "sine", "level_db": level, "semitones": semi, "cents": cents,
            "amp_env": {"attack_s": 0.0005, "decay_s": decay, "sustain": 0.0, "release_s": 0.1}}


ENV = {"amp": {"attack_s": 0.0005, "decay_s": 1.0, "sustain": 1.0, "release_s": 0.05}}
# a struck bar: fundamental, a partial at 2.8x (fast) and one at 5.1x (faster)
TRUTH = {"oscillators": [_sine(0, 0, -6, 1.0), _sine(17, 82.5, -18, 0.3), _sine(28, 22.0, -26, 0.15)],
         "envelopes": ENV}
START = {"oscillators": [_sine(0, 20, -6, 1.2), _sine(17, 50, -10, 0.8)], "envelopes": ENV}


def test_partials_come_back_and_a_missing_one_is_added():
    hits = rr._render_hits(TRUTH, 69, 1.5, 1.0, 3)
    r = pt.fit(START, hits, 69)
    rep = r["report"]
    assert len(r["patch"]["oscillators"]) == 3, rep
    assert any("added a sine layer" in n for n in rep.get("notes", [])), rep
    for row in rep["partials"]:
        a = row["after"]
        assert a is not None, rep
        assert abs(a["cents_off"]) < 2.0, row
        assert abs(a["level_db"] - row["level_db"]) < 1.5, row
        assert abs(math.log(a["fade_db_s"] / row["fade_db_s"])) < 0.15, row


def test_a_near_silent_layer_makes_room_for_a_missing_partial():
    full = {"oscillators": [_sine(0, 20, -6, 1.2), _sine(17, 50, -10, 0.8), _sine(5, 0, -60, 0.5),
                            {"type": "noise", "level_db": -40, "amp_env": {"attack_s": 0.001, "decay_s": 0.05,
                                                                           "sustain": 0.0, "release_s": 0.05}}],
            "envelopes": ENV, "modulation": [{"source": "note_random", "target": "osc3.level", "amount": 3}]}
    hits = rr._render_hits(TRUTH, 69, 1.5, 1.0, 3)
    r = pt.fit(full, hits, 69)
    rep = r["report"]
    oscs = r["patch"]["oscillators"]
    assert len(oscs) == 4 and oscs[3]["type"] == "noise", oscs  # the noise layer stays
    assert any("replaced osc3" in n for n in rep["notes"]), rep
    assert not any(m["target"].startswith("osc3.") for m in r["patch"]["modulation"])
    assert all(row["after"] is not None for row in rep["partials"]), rep


def test_a_layer_making_several_partials_has_its_settings_fitted():
    def string(h, b, pos):
        return {"name": "s", "oscillators": [{"type": "physical", "model": "string", "exciter": "hammer",
                                              "hardness": h, "brightness": b, "position": pos, "decay_s": 8.0,
                                              "strings": 1, "stiffness": 0.3}],
                "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 1.0, "sustain": 1.0, "release_s": 0.3}}}
    rec = pt._hits(string(0.85, 0.8, 0.11), 60, 0.8, 3)
    flat = pt.fit(string(0.3, 0.4, 0.14), rec, 60, shape=False)
    r = pt.fit(string(0.3, 0.4, 0.14), rec, 60)

    def err(res):
        rows = [x for x in res["report"]["partials"] if x["after"]]
        return sum(abs(x["after"]["level_db"] - x["level_db"]) for x in rows) / len(rows)
    assert "osc1" in r["report"]["shaped"]
    assert err(r) < 1.0 < err(flat)
