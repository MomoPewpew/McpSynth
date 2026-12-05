"""Command line: mcpsynth render|batch|validate|analyze|previews|presets|serve"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import studio


def _load(path: str):
    return json.loads(Path(path).read_text())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mcpsynth", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render a patch JSON to WAV + PNG + analysis")
    r.add_argument("patch")
    r.add_argument("-p", "--preview", default="chord")
    r.add_argument("-n", "--notes", help="JSON file with a note list (overrides --preview)")
    r.add_argument("-o", "--out", help="output folder (default: renders/)")
    r.add_argument("--play", action="store_true")
    r.add_argument("--bpm", type=float, default=120.0, help="tempo for synced LFOs/delays")

    b = sub.add_parser("batch", help="render several patch files; writes a contact sheet")
    b.add_argument("patches", nargs="+")
    b.add_argument("-p", "--preview", default="chord")

    v = sub.add_parser("validate", help="validate a patch JSON")
    v.add_argument("patch")

    a = sub.add_parser("analyze", help="analyze a WAV file")
    a.add_argument("wav")

    sub.add_parser("previews", help="list built-in preview phrases")
    sub.add_parser("presets", help="list saved presets")
    sub.add_parser("serve", help="run the MCP server on stdio")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "render":
            notes = _load(args.notes) if args.notes else None
            res = studio.render_patch(_load(args.patch), preview=None if notes else args.preview, notes=notes,
                                      out_dir=args.out, tempo_bpm=args.bpm)
            print(json.dumps(res, indent=2))
            if args.play:
                studio.play(res["wav"], wait=True)
        elif args.cmd == "batch":
            print(json.dumps(studio.render_batch([_load(p) for p in args.patches], preview=args.preview), indent=2))
        elif args.cmd == "validate":
            p = studio.parse_patch(_load(args.patch))
            print(json.dumps(studio.patch_to_dict(p), indent=2))
        elif args.cmd == "analyze":
            print(json.dumps(studio.analyze_file(args.wav), indent=2))
        elif args.cmd == "previews":
            for k, d in studio.previews().items():
                print(f"{k:10s} {d}")
        elif args.cmd == "presets":
            print(json.dumps(studio.list_presets(), indent=2))
        elif args.cmd == "serve":
            from .server import main as serve
            serve()
    except studio.PatchError as e:
        print("invalid patch:\n  " + "\n  ".join(e.errors), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
