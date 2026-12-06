"""Fit the hammered-string piano to recorded notes: render with the Rust engine, compare fingerprints, search.

usage: fit_piano.py <sample dir> <out dir> [max evaluations] [start from best.json]
Writes <out dir>/best.json (parameters, patch, distance terms) whenever the fit improves, and log.txt.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
from fingerprint import distance, fingerprint, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "rust/target/release/mcpsynth-render"
SR = 48000
SPACING = 5.0
TARGETS = [("036_C2v04", 36, 0.28), ("036_C2v12", 36, 0.78), ("060_C4v04", 60, 0.28), ("060_C4v12", 60, 0.78),
           ("084_C6v04", 84, 0.28), ("084_C6v12", 84, 0.78)]

# name, low, high, start (the ear-tested patch and the engine's constants)
PARAMS = [
    ("stiffness", 0.0, 1.0, 0.5),
    ("position", 0.05, 0.25, 0.12),
    ("decay_s", 2.0, 30.0, 14.0),       # at middle C
    ("key_decay", -2.0, 0.5, 0.0),      # ring-time octaves per keyboard octave
    ("brightness", 0.0, 1.0, 0.6),
    ("hardness", 0.0, 1.0, 0.0),        # at velocity 0, middle C
    ("vel_hardness", 0.0, 1.5, 1.0),
    ("key_hardness", -0.5, 0.5, 0.0),   # per octave
    ("detune", 0.0, 5.0, 1.5),
    ("body_mix", 0.0, 1.0, 0.5),
    ("mass", 0.005, 0.5, 0.05),         # engine constants (via the renderer's tuning hook)
    ("t", 0.0001, 0.003, 0.0005),
    ("p", 1.5, 4.0, 2.5),
    ("coupling", 0.0, 0.01, 0.0015),
    ("w2", 0.2, 1.0, 0.75),
    ("knock", 0.0, 10.0, 0.0),
    ("stiff_exp", 0.5, 2.5, 1.0),
    ("stiff_bass", 0.0, 1.0, 0.25),
    ("board_db", -100.0, -20.0, -100.0),  # soundboard modes' level (-100 = off)
    ("board_ring", 0.2, 3.0, 1.0),
]


def patch(v: dict) -> dict:
    return {"oscillators": [{
        "type": "physical", "model": "string", "exciter": "hammer", "strings": 3,
        "stiffness": v["stiffness"], "position": v["position"], "decay_s": v["decay_s"], "brightness": v["brightness"],
        "hardness": v["hardness"], "string_detune_cents": v["detune"], "body": "soundboard", "body_mix": v["body_mix"],
        "tune": {"mass": v["mass"], "t": v["t"], "p": v["p"], "coupling": v["coupling"], "w2": v["w2"],
                 "w3": v["w2"] * 0.55 / 0.75, "knock": v["knock"], "stiff_exp": v["stiff_exp"],
                 "stiff_bass": v["stiff_bass"], "board": 10 ** (v["board_db"] / 20), "board_ring": v["board_ring"]}}],
        "envelopes": {"amp": {"attack_s": 0.001, "decay_s": 1, "sustain": 1, "release_s": 0.25}},
        "modulation": [{"source": "velocity", "target": "osc1.hardness", "amount": v["vel_hardness"]},
                       {"source": "key", "target": "osc1.hardness", "amount": v["key_hardness"]},
                       {"source": "key", "target": "osc1.decay", "amount": v["key_decay"]}]}


def render_fps(v: dict, tmp: Path) -> list:
    notes = [{"note": m, "start": i * SPACING, "dur": SPACING - 0.7, "vel": vel} for i, (_, m, vel) in enumerate(TARGETS)]
    (tmp / "p.json").write_text(json.dumps(patch(v)))
    (tmp / "n.json").write_text(json.dumps(notes))
    subprocess.run([str(BIN), str(tmp / "p.json"), str(tmp / "n.json"), str(tmp / "o.wav"),
                    str(SPACING * len(TARGETS)), str(SR)], check=True, capture_output=True)
    x, _ = load(str(tmp / "o.wav"))
    fps = []
    for i, (_, m, _) in enumerate(TARGETS):
        seg = x[int(i * SPACING * SR):int((i + 1) * SPACING * SR)]
        fps.append(fingerprint(seg, SR, 440 * 2 ** ((m - 69) / 12)))
    return fps


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    maxfev = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    out.mkdir(parents=True, exist_ok=True)
    refs = []
    for f, m, _ in TARGETS:
        x, sr = load(str(src / f"{f}.wav"))
        refs.append(fingerprint(x, sr, 440 * 2 ** ((m - 69) / 12)))
    lo = np.array([p[1] for p in PARAMS])
    hi = np.array([p[2] for p in PARAMS])
    start = {p[0]: p[3] for p in PARAMS}
    if len(sys.argv) > 4:  # continue from an earlier fit (parameters it didn't have keep their defaults)
        start.update(json.load(open(sys.argv[4]))["values"])
    x0 = np.clip((np.array([start[p[0]] for p in PARAMS]) - lo) / (hi - lo), 0, 1)
    tmp = Path(tempfile.mkdtemp())
    best = {"d": np.inf}
    log = open(out / "log.txt", "a")
    n_eval = [0]
    t_start = time.time()

    def values(u):
        return {p[0]: float(lo[i] + np.clip(u[i], 0, 1) * (hi[i] - lo[i])) for i, p in enumerate(PARAMS)}

    def cost(u):
        v = values(u)
        try:
            fps = render_fps(v, tmp)
        except subprocess.CalledProcessError:
            return 1e3
        terms = [distance(r, f, parts=True) for r, f in zip(refs, fps)]
        d = float(np.mean([t[0] for t in terms]))
        n_eval[0] += 1
        if d < best["d"]:
            parts = {k: round(float(np.mean([t[1][k] for t in terms])), 3) for k in terms[0][1]}
            best.update(d=d, v=v, parts=parts)
            (out / "best.json").write_text(json.dumps({"distance": d, "parts": parts, "values": v, "patch": patch(v),
                                                       "evals": n_eval[0]}, indent=1))
            print(f"[{n_eval[0]:4d} {time.time() - t_start:6.0f}s] {d:.4f} {parts}", file=log, flush=True)
        return d

    d0 = cost(x0)
    print(f"start distance {d0:.4f} {best['parts']}", flush=True)
    minimize(cost, x0, method="Powell", bounds=[(0, 1)] * len(PARAMS),
             options={"maxfev": maxfev, "xtol": 1e-3, "ftol": 1e-4})
    print(f"best {best['d']:.4f} after {n_eval[0]} renders, {time.time() - t_start:.0f}s: {best['parts']}")
    print(json.dumps(best["v"], indent=1))


if __name__ == "__main__":
    main()
