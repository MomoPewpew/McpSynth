"""Does match_audio's closeness score agree with the user's ears? Replays the blind A/B rounds saved in renders/ab that
ranked sounds against one recording, and counts how often the score puts two sounds in the order the user did.

    .venv/bin/python tools/eartest.py [--rounds] [--json OUT]

Only pairs from different tiers count (a tie says nothing here). 50% = a coin flip. Pairs with the recording itself
in them (rebuilt, or with one ingredient changed) are counted apart: any score gets most of those right.
Each note of the recording is found in the example by its loudness curve, so a different gap between notes doesn't
count; the notes' loudness against each other is kept as a term of its own (`balance`: the score levels each note).
The rounds are local (renders/ is not in git); their examples are the loudness-matched copies the user heard."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mcpsynth import audiomatch as A  # noqa: E402

SR = A.SR
HOP = 240
SLACK_S = 0.6
"""How far a note may sit from its place in the recording."""
BALANCE = 0.1
"""Score per dB of note balance in `with balance`: the weight that agreed best on these rounds. match_audio hears one
note, so it has no balance to score."""
KINDS = ("violin", "trumpet", "clarinet")
REAL = ("real", "recorded", "rebuil", "original", "salamander grand", "the recording", "sample")


def load(p):
    return np.asarray(A.load_audio(p), float)


def env(x):
    m = np.sqrt(np.convolve(np.mean(x ** 2, axis=0), np.ones(HOP * 2) / (HOP * 2), "same")[::HOP])
    return np.maximum(20 * np.log10(m + 1e-9), 20 * np.log10(m.max() + 1e-9) - 50)


def spans(x):
    """The recording's notes: from each onset to the next (at least 0.4 s)."""
    on = [int(o) for o in A.onsets(x.mean(0))]
    out = []
    for o in on:
        if not out or o - out[-1] > 0.4 * SR:
            out.append(o)
    out = out or [0]
    ends = out[1:] + [x.shape[1]]
    return [(a, b) for a, b in zip(out, ends) if b - a > 0.3 * SR]


def place(er, ex, a, b):
    """Where the recording's note a..b sits in the example (samples), by the best match of the loudness curves."""
    i, j = a // HOP, b // HOP
    r = er[i:j] - er[i:j].mean()
    best, at = -2.0, i
    for s in range(max(0, i - int(SLACK_S * SR / HOP)), i + int(SLACK_S * SR / HOP)):
        e = ex[s:s + len(r)]
        if len(e) < len(r):
            break
        e = e - e.mean()
        c = float(np.dot(r, e) / (np.linalg.norm(r) * np.linalg.norm(e) + 1e-9)) - 0.002 * abs(s - i) * HOP / SR
        if c > best:
            best, at = c, s
    return at * HOP


def rms_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-12)


def one(rd):
    rd = Path(rd)
    m, r = json.loads((rd / "round.json").read_text()), json.loads((rd / "result.json").read_text())
    ref = load(rd / m["references"][0]["file"])
    er, sp = env(ref), spans(ref)
    targets = []
    for a, b in sp:
        x = ref[:, max(0, a - int(0.02 * SR)):b]
        try:
            dec = bool(A.analyze_note(x).decaying)
        except Exception:  # noqa: BLE001  (a chord, or too short to analyse)
            dec = False
        targets.append(A.prepare_target(x, dec))
    whole = A.prepare_target(ref, False)
    tier = {s: i for i, t in enumerate(m["tiers"]) for s in r["tiers"].get(t, [])}
    ex = []
    for e in m["examples"]:
        if e["id"] not in tier:
            continue
        x = load(rd / e["file"])
        x = np.pad(x, ((0, 0), (0, max(0, ref.shape[1] - x.shape[1]))))
        ee, rows, bal = env(x), [], []
        for (a, b), t in zip(sp, targets):
            p = place(er, ee, a, b)
            seg = x[:, max(0, p - int(0.02 * SR)):p + (b - a)]
            d, parts = A.distance(t, seg, parts=True)
            rows.append({"score": d, **parts})
            bal.append(rms_db(seg) - rms_db(ref[:, a:b]))
        terms = {k: float(np.mean([q[k] for q in rows if k in q] or [0.0])) for k in
                 ("score", "spectrum", "envelope", "timbre", "stretch", "decay", "bloom")}
        terms["balance"] = float(np.mean(np.abs(np.array(bal) - np.mean(bal))))
        terms["with balance"] = terms["score"] + BALANCE * terms["balance"]
        terms["whole clip"] = float(A.distance(whole, x))
        ex.append({"id": e["id"], "label": e["label"], "tier": tier[e["id"]],
                   "real": e["label"].lower().startswith(REAL), **terms})
    return {"round": rd.name, "kind": next((k for k in KINDS if k in m["question"].lower()), "piano"),
            "question": m["question"], "notes": len(sp), "examples": ex}


def usable(rd):
    if not (rd / "result.json").is_file():
        return False
    m = json.loads((rd / "round.json").read_text())
    return len(m["references"]) == 1 and m["tiers"] == ["S", "A", "B", "C", "D"]


def pairs(rnd, key, real):
    """(agreements, pairs): of two sounds in different tiers, is the higher one closer? Ties count half."""
    n = ok = 0.0
    ex = rnd["examples"]
    for i, a in enumerate(ex):
        for b in ex[i + 1:]:
            if a["tier"] == b["tier"] or (a["real"] or b["real"]) != real:
                continue
            hi, lo = (a, b) if a["tier"] < b["tier"] else (b, a)
            n += 1
            ok += 1.0 if hi[key] < lo[key] else 0.5 if hi[key] == lo[key] else 0.0
    return ok, n


def share(rounds, key, real=False):
    got = np.array([pairs(r, key, real) for r in rounds]).reshape(-1, 2)
    got = got[got[:, 1] > 0]
    if not len(got):
        return None
    rng = np.random.default_rng(0)  # whole rounds redrawn: pairs of one round aren't independent
    bs = [got[rng.integers(0, len(got), len(got))].sum(0) for _ in range(2000)]
    lo, hi = np.percentile([b[0] / b[1] for b in bs], [5, 95])
    return got[:, 0].sum() / got[:, 1].sum(), lo, hi, int(got[:, 1].sum()), len(got)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rounds", action="store_true", help="list every round")
    ap.add_argument("--json", help="write every example's terms here")
    a = ap.parse_args()
    rds = [d for d in sorted((ROOT / "renders" / "ab").iterdir()) if d.is_dir()]
    use = [str(d) for d in rds if usable(d)]
    print(f"{len(use)} of {len(rds)} rounds usable (ranked S-D against one recording)")
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, use))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    keys = ["score", "with balance", "whole clip", "spectrum", "envelope", "timbre", "stretch", "decay", "bloom", "balance"]
    for title, real in (("synth against synth", False), ("with the recording in the pair", True)):
        print(f"\n{title}: agreement with the user (90% range), 50% = coin flip")
        for kind in ("all", "piano", *KINDS):
            rs = [r for r in res if kind in ("all", r["kind"])]
            s = share(rs, "score", real)
            if s is None:
                continue
            print(f"  {kind}: {s[3]} pairs, {s[4]} rounds")
            for k in keys:
                p, lo, hi, _, _ = share(rs, k, real)
                print(f"    {k:11s} {p:4.0%}  ({lo:.0%}-{hi:.0%})")
    if a.rounds:
        for r in res:
            ok, n = pairs(r, "score", False)
            print(f"\n{r['round']} {r['kind']} notes={r['notes']} agree {ok:g}/{n:g}  {r['question'][:80]}")
            for e in sorted(r["examples"], key=lambda e: e["tier"]):
                print(f"   {'SABCD'[e['tier']]} {e['score']:.3f} bal {e['balance']:.1f} {'*' if e['real'] else ' '} {e['label'][:90]}")


if __name__ == "__main__":
    main()
