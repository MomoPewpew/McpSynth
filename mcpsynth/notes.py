"""Note parsing and built-in preview phrases."""
from __future__ import annotations

import re

from .schema import Note

_NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def to_midi(n: int | str) -> int:
    if isinstance(n, int):
        if not 0 <= n <= 127:
            raise ValueError(f"MIDI note {n} out of range 0..127")
        return n
    m = re.fullmatch(r"\s*([A-Ga-g])([#b]?)(-?\d)\s*", n)
    if not m:
        raise ValueError(f"bad note name '{n}' (use e.g. C4, F#2, Bb3)")
    letter, acc, octave = m.groups()
    midi = 12 * (int(octave) + 1) + _NAMES[letter.upper()] + (1 if acc == "#" else -1 if acc == "b" else 0)
    return to_midi(midi)


def midi_to_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def hz_to_midi(f: float) -> float:
    import math
    return 69 + 12 * math.log2(f / 440.0)


def _seq(names, step, dur, vel=0.8, start=0.0):
    return [Note(note=n, start=start + i * step, dur=dur, vel=vel) for i, n in enumerate(names)]


PREVIEWS: dict[str, tuple[str, list[Note]]] = {
    "chord": ("Open Cadd9 voicing held 4 s. Default for pads, keys, textures.",
              [Note(note=n, start=0, dur=4.0, vel=0.75) for n in ("C3", "G3", "D4", "E4")]),
    "single": ("One C4 held 2.5 s. Best for judging timbre and envelope in isolation.",
               [Note(note="C4", start=0, dur=2.5, vel=0.8)]),
    "low": ("One C2 held 2 s. For basses and sub content.",
            [Note(note="C2", start=0, dur=2.0, vel=0.85)]),
    "drone": ("C2 + G2 held 8 s. For drones, evolving textures, slow modulation.",
              [Note(note=n, start=0, dur=8.0, vel=0.7) for n in ("C2", "G2")]),
    "melody": ("Eight-note phrase around C4, 0.35 s per note. For leads and keys.",
               _seq(["C4", "E4", "G4", "B4", "A4", "G4", "E4", "D4"], 0.4, 0.35)),
    "bassline": ("Sixteen 8th notes at 120 bpm around C2. For basses.",
                 _seq(["C2", "C2", "C3", "C2", "Eb2", "C2", "G2", "Bb1"] * 2, 0.25, 0.18, vel=0.85)),
    "slides": ("Acid-style 16th line at 120 bpm around C2. Some notes overlap the next one (slides in legato mode); accents at velocity 1.",
               [Note(note=nm, start=i * 0.125, dur=(0.16 if sl else 0.09), vel=(1.0 if ac else 0.7))
                for i, (nm, sl, ac) in enumerate([("C2", 0, 1), ("C2", 1, 0), ("C3", 0, 0), ("Eb2", 1, 1), ("G2", 0, 0),
                                                  ("C2", 0, 0), ("Bb1", 1, 1), ("C2", 0, 0), ("C3", 1, 0), ("G2", 1, 0),
                                                  ("Eb2", 0, 1), ("C2", 0, 0), ("F2", 1, 0), ("G2", 0, 1), ("C2", 0, 0), ("C3", 0, 0)])]),
    "plucks": ("Staccato arpeggio, 0.12 s notes. For plucks, bells, mallets.",
               _seq(["C4", "G4", "E5", "C5", "D5", "G4", "B4", "E4"], 0.3, 0.12)),
}


def resolve_notes(preview: str | None, notes: list | None) -> list[Note]:
    if notes:
        return [n if isinstance(n, Note) else Note.model_validate(n) for n in notes]
    key = preview or "chord"
    if key not in PREVIEWS:
        raise ValueError(f"unknown preview '{key}'; available: {list(PREVIEWS)}")
    return PREVIEWS[key][1]
