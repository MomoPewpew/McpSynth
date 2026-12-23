from mcpsynth import checks


def _saw(**kw):
    p = {"name": "t", "oscillators": [{"type": "va", "wave": "saw", "level_db": -12}],
         "filters": [{"type": "lowpass", "cutoff_hz": 2000}],
         "envelopes": {"amp": {"attack_s": 0.005, "decay_s": 0.3, "sustain": 0.7, "release_s": 0.2}},
         "macros": [{"name": "Tone", "value": 0.5}],
         "modulation": [{"source": "macro1", "target": "filter1.cutoff", "amount": 2.0}],
         "master": {"level_db": -6}}
    p.update(kw)
    return p


def test_working_patch_passes():
    assert checks.check(_saw()) == []


def test_dead_macro_flagged():
    p = _saw(modulation=[{"source": "macro1", "target": "filter1.cutoff", "amount": 0.001}])
    w = checks.macro_reach(p)
    assert len(w) == 1 and "Tone" in w[0] and "barely changes" in w[0]


def test_unrouted_macro_flagged():
    p = _saw(modulation=[])
    assert "no routes" in checks.macro_reach(p)[0]


def test_macro_used_only_as_via_is_routed():
    def wobble(octaves):
        return _saw(lfos=[{"shape": "sine", "rate_hz": 3}],
                    modulation=[{"source": "lfo1", "target": "filter1.cutoff", "amount": octaves, "via": "macro1"}])
    assert checks.macro_reach(wobble(3.0)) == []
    assert "barely changes" in checks.macro_reach(wobble(0.001))[0]  # still measured


def test_clipping_flagged_with_fix():
    p = _saw(master={"level_db": 12}, oscillators=[{"type": "va", "wave": "saw", "level_db": 6}])
    w = checks.levels(p)
    assert len(w) == 1 and w[0].startswith("clips") and "lower master.level_db" in w[0]


def test_quiet_flagged():
    p = _saw(master={"level_db": -40})
    w = checks.levels(p)
    assert len(w) == 1 and w[0].startswith("quiet")


def test_live_input_macros_not_judged_offline():
    p = {"name": "t", "oscillators": [{"type": "granular", "live_input": True}],
         "macros": [{"name": "Freeze", "value": 0.0}],
         "modulation": [{"source": "macro1", "target": "osc1.freeze", "amount": 1.0}]}
    assert checks.macro_reach(p) == []


def test_never_raises():
    assert checks.check({"name": "t", "oscillators": [{"type": "nonsense"}]})[0].startswith("checks could not run")


def test_clipping_at_maxed_macro_flagged():
    p = _saw(modulation=[{"source": "macro1", "target": "filter1.cutoff", "amount": 2.0},
                         {"source": "macro1", "target": "amp.level", "amount": 30.0}],
             macros=[{"name": "Tone", "value": 0.0}])
    w = checks.levels(p)
    assert len(w) == 1 and "every macro at 1" in w[0]
