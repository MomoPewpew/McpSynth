"""What gives the synth away? Splits recorded notes into ingredients and swaps one at a time with the synth's.

The work is in mcpsynth/swaps.py now; the MCP tool swap_round does all of this and opens the blind round in one
call. This script stays for configs of loose WAV files and for the scripts that import its helpers.

Works for any pitched instrument that holds a note (blown, bowed, sung). The config is JSON:
  {"name": "trumpet", "patch": "<preset.json>", "dur_s": 2.2,
   "notes": [{"wav": "<file>", "key": 60, "vel": 0.8}, ...]}
Run from the repo root: .venv/bin/python tools/diagnose/ingredients.py <config.json>
Writes one note sequence per variant to renders/diagnose/<name>/ and diagnosis.json: the measured differences and
the match score of every variant (the prediction, to hold against the blind ranking). Rank the WAVs with ab_test,
with original.wav as the reference.

"rebuild" is the control: if it doesn't sound like the original, the other variants prove nothing. Every note is
levelled to the recording's, so the notes' balance is never what is being judged. Releases are cut off."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mcpsynth import swaps  # noqa: E402
from mcpsynth.swaps import (ONSET_S, PRE, SOFTEST_DB, SR, TAIL, cut, dry, harmonics, lp, onset_shape,  # noqa: E402,F401
                            read, rms, score, stereo, tone, track, variants)


def synth_notes(patch, notes, dur, n, out=None):
    """(out is ignored: kept for the scripts that pass it.)"""
    return swaps.synth_notes(patch, notes, dur, n)


def diagnose(cfg):
    out = ROOT / "renders" / "diagnose" / cfg["name"]
    notes = swaps.file_notes([m["wav"] for m in cfg["notes"]], [m["key"] for m in cfg["notes"]],
                             [m["vel"] for m in cfg["notes"]])
    r = swaps.build(cfg["patch"], notes, out, dur_s=float(cfg.get("dur_s", 2.2)))
    return {"paths": {"original": r["original"], **r["paths"]}, "stats": r["stats"], "score": r["score"]}


if __name__ == "__main__":
    cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
    res = diagnose(cfg)
    (ROOT / "renders" / "diagnose" / cfg["name"] / "diagnosis.json").write_text(json.dumps(res, indent=1))
    for st in res["stats"]:
        print(json.dumps(st))
    print(json.dumps(res["score"], indent=1))
