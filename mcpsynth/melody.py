"""Melody renders for matched patches: the patch beside the recording, playing a tune.

Single notes trimmed to their onsets hide what blind rounds kept finding first in melodies: notes that start late
(the trumpet's fourth round was an A with notes that took 100 ms to speak), the balance between loud and soft
notes, and how notes end and join. `for_instrument` plays the default tune with a sampler instrument and with the
patch; `for_recording` plays a recorded phrase's own notes with each patch."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .engine import SR

TUNE = [(0, 1, 0.9), (2, 0.5, 0.9), (5, 0.5, 0.9), (9, 1.5, 0.9), (7, 0.5, 0.9), (5, 0.5, 0.9), (2, 1.5, 0.9),
        (None, 0.5, 0),
        (-3, 0.5, 0.3), (0, 0.5, 0.3), (2, 1, 0.3), (-2, 0.5, 0.3), (-7, 0.5, 0.3), (-10, 2, 0.3),
        (None, 0.5, 0),
        (9, 0.25, 0.8), (12, 0.25, 0.8), (14, 0.5, 0.8), (17, 1, 0.8), (16, 0.5, 0.8), (12, 0.5, 0.8), (9, 1.5, 0.8)]
"""(semitones from the base key or None for a rest, beats, velocity): a loud slurred phrase, a soft low one, a quick
high one. The tune of the violin and clarinet rounds (milestones 48-49), whose note ends and late starts were heard
first in it."""
LOW, HIGH = -10, 17
LUFS = -20.0


def base_key(keys) -> int:
    """Where the tune sits so that it spans the keys (its middle on theirs; inside them when they're wide enough)."""
    lo, hi = min(keys), max(keys)
    mid = round((lo + hi) / 2 - (LOW + HIGH) / 2)
    if hi - lo >= HIGH - LOW:
        mid = min(max(mid, lo - LOW), hi - HIGH)
    return int(mid)


def tune(base: int, beat_s: float = 0.5) -> tuple[list[dict], list[tuple[float, float, float]], float]:
    """The tune from `base`: (notes, phrases as (start_s, end_s, velocity), length_s). A rest ends a phrase."""
    t, notes, cuts = 0.0, [], [0.0]
    for k, beats, vel in TUNE:
        if k is None:
            cuts.append(t + beats * beat_s * 0.7)
        else:
            notes.append({"note": base + k, "start": round(t, 4), "dur": round(beats * beat_s * 0.92, 4), "vel": vel})
        t += beats * beat_s
    end = t + 0.6
    bounds = list(zip(cuts, cuts[1:] + [end]))
    phrases = [(a, b, max((n["vel"] for n in notes if a <= n["start"] < b), default=1.0)) for a, b in bounds]
    return notes, phrases, end


def render(patch: dict, notes: list[dict], length_s: float) -> np.ndarray:
    """(2, n) at SR, exactly length_s long."""
    from .schema import Note, Patch
    from .studio import _render_fast
    y = np.asarray(_render_fast(Patch.model_validate(patch), [Note(**n) for n in notes], 120.0, None), float)
    n = int(length_s * SR)
    return np.pad(y, ((0, 0), (0, max(0, n - y.shape[1]))))[:, :n]


def _level_phrases(y: np.ndarray, phrases) -> np.ndarray:
    """Each phrase brought to a loudness in proportion to its velocity, so recording levels don't decide."""
    y = y.copy()
    for a, b, v in phrases:
        s = slice(int(a * SR), int(b * SR))
        y[:, s] *= v / max(1e-9, float(np.sqrt(np.mean(y[:, s] ** 2))))
    return y


def _write(y: np.ndarray, path: Path) -> str:
    from scipy.io import wavfile

    from .analysis import loudness_lufs
    lufs = loudness_lufs(y, SR)
    g = 10 ** ((LUFS - lufs) / 20) if np.isfinite(lufs) else 1.0
    g = min(g, 0.9 / max(1e-9, float(np.abs(y).max())))  # never clip: the quieter of -20 LUFS and a 0.9 peak
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, SR, np.ascontiguousarray((y * g).T.astype(np.float32)))
    return str(path)


def sampler_patch(instrument: str) -> dict:
    return {"name": "samples", "oscillators": [{"type": "sampler", "instrument": instrument}],
            "envelopes": {"amp": {"attack_s": 0.002, "sustain": 1, "release_s": 0.12}}}


def for_instrument(patch: dict, instrument: str, keys, out_dir, name: str, beat_s: float = 0.5) -> dict:
    """The default tune over `keys` (the instrument's sampled keys), played by the instrument and by the patch,
    each phrase at the same loudness in both. Returns {"melody_instrument_wav", "melody_patch_wav", "melody_keys"}."""
    notes, phrases, end = tune(base_key(keys), beat_s)
    out = Path(out_dir)
    got = {}
    for tag, p in (("instrument", sampler_patch(instrument)), ("patch", patch)):
        got[f"melody_{tag}_wav"] = _write(_level_phrases(render(p, notes, end), phrases), out / f"melody-{name}-{tag}.wav")
    got["melody_keys"] = [min(n["note"] for n in notes), max(n["note"] for n in notes)]
    return got


MAX_PHRASE_S = 30.0


PITCH_HOP_S, PITCH_WIN_S = 0.025, 0.09
SLUR_SEMITONES, SLUR_S = 0.7, 0.075
"""A new note starts within a sounding one where the pitch settles this far from the current key for this long:
further and longer than vibrato or a single misread frame."""


def _slurs(mono: np.ndarray, a: int, b: int) -> list[tuple[int, float]]:
    """The keys sounding between samples a and b, split where the pitch moves: [(start sample, midi), ...]."""
    from . import samples
    hop, win = int(PITCH_HOP_S * SR), int(PITCH_WIN_S * SR)
    at = list(range(a, max(a + 1, b - win), hop))
    mid = []
    for i in at:
        f = samples.pitch_hz(mono[i:i + win], SR)
        mid.append(69 + 12 * np.log2(f / 440) if f else None)
    need = max(1, int(round(SLUR_S / PITCH_HOP_S)))
    out, cur, i = [], None, 0
    while i < len(mid):
        run = mid[i:i + need]
        if len(run) == need and all(m is not None for m in run) and np.ptp(run) < 0.5 and (
                cur is None or abs(np.median(run) - cur) > SLUR_SEMITONES):
            cur = float(np.median(run))
            out.append((at[i], cur))
            i += need
        else:
            i += 1
    return out


def transcribe(x: np.ndarray, start: int = 0) -> list[dict]:
    """A recorded phrase's notes, for a patch to play: onsets and ends from audiomatch.find_notes, split again where
    the pitch moves within one (slurred notes have no onset of their own). Times in seconds from `start` (samples).
    A slurred note is held until the next starts (x 0.92, as the tune does); the last of each is lifted 0.1 s before
    it has died away, so release tails line up roughly. Velocity is 0.8 throughout: for_recording levels every note
    to the recording's instead of guessing."""
    from . import audiomatch, samples
    mono = x.mean(0)
    out = []
    for n in audiomatch.find_notes(x):
        if n["start"] < start or (n["start"] - start) / SR > MAX_PHRASE_S:
            continue
        keys = _slurs(mono, n["start"], n["end"])
        if not keys:  # too short to follow: one pitch for the whole note
            f = samples.pitch_hz(mono[n["start"]:n["end"]], SR)
            if not f:
                continue
            keys = [(n["start"], 69 + 12 * np.log2(f / 440))]
        keys[0] = (n["start"], keys[0][1])  # the note starts at its onset, not where its pitch settles
        for j, (s0, m) in enumerate(keys):
            last = j == len(keys) - 1
            e = n["end"] if last else keys[j + 1][0]
            dur = (e - s0) / SR - 0.1 if last else (e - s0) / SR * 0.92
            out.append({"note": int(round(m)), "start": round((s0 - start) / SR, 4), "dur": round(max(0.06, dur), 4),
                        "vel": 0.8, "_end": (e - start) / SR})
    return out


def _level_notes(y: np.ndarray, ref: np.ndarray, notes: list[dict]) -> np.ndarray:
    """Each note at the recording's level over its first 1.5 s (a gain that steps at each onset, 20 ms smooth)."""
    gain = np.ones(y.shape[1])
    starts = [int(n["start"] * SR) for n in notes] + [y.shape[1]]
    for i, n in enumerate(notes):
        a = starts[i]
        b = min(int(n["_end"] * SR), a + int(1.5 * SR), y.shape[1])
        if b - a < int(0.02 * SR):
            continue
        r = np.sqrt(np.mean(ref[:, a:b] ** 2))
        s = np.sqrt(np.mean(y[:, a:b] ** 2))
        gain[a:starts[i + 1]] = r / s if s > 1e-9 else 1.0
    k = int(0.02 * SR)
    gain = np.convolve(np.pad(gain, (k, k), mode="edge"), np.ones(k) / k, "same")[k:-k]
    return y * gain


def for_recording(x: np.ndarray, patches: list[dict], out_dir, stem: str, midi: int, beat_s: float = 0.5) -> dict:
    """Each patch playing the recording's own phrase (from its first note, at most MAX_PHRASE_S), every note at the
    recording's level, beside the phrase itself: {"melody_reference_wav", "melody_wavs": [...], "melody_notes"}.
    A recording of one note has no phrase: the patches play the default tune around `midi` instead, with no
    reference ({"melody_reference_wav": None})."""
    from . import audiomatch
    out = Path(out_dir)
    ns = audiomatch.find_notes(x)
    notes = transcribe(x, max(0, ns[0]["start"] - int(0.05 * SR))) if len(ns) > 1 else []
    if len(notes) > 1:
        first = max(0, ns[0]["start"] - int(0.05 * SR))
        end = max(n["_end"] for n in notes) + 0.3
        ref = x[:, first:first + int(end * SR)]
        ref = np.pad(ref, ((0, 0), (0, int(end * SR) - ref.shape[1])))
        wavs = []
        for i, p in enumerate(patches):
            y = _level_notes(render(p, [{k: v for k, v in n.items() if k != "_end"} for n in notes], end), ref, notes)
            wavs.append(_write(y, out / f"melody-{stem}-{i + 1}.wav"))
        return {"melody_reference_wav": _write(ref, out / f"melody-{stem}-recording.wav"), "melody_wavs": wavs,
                "melody_notes": len(notes)}
    tn, phrases, end = tune(base_key([midi - 12, midi + 12]), beat_s)
    wavs = [_write(_level_phrases(render(p, tn, end), phrases), out / f"melody-{stem}-{i + 1}.wav")
            for i, p in enumerate(patches)]
    return {"melody_reference_wav": None, "melody_wavs": wavs, "melody_notes": len(tn)}
