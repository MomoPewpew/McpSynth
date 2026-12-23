"""MCP server (stdio). A thin wrapper around studio.py."""
from __future__ import annotations

import json
import time

from pydantic import ValidationError
from pathlib import Path
from typing import Any, Optional

from mcp.server.mcpserver import Image, MCPServer

from . import instances


class _LazyStudio:
    """studio.py pulls in numpy, scipy and matplotlib (~800 modules). Importing them before the MCP handshake made
    cold starts from a slow disk exceed the client's connect timeout, so they load on first use instead (and are
    pre-warmed in the background by main())."""

    def __getattr__(self, name: str):
        import importlib

        return getattr(importlib.import_module("mcpsynth.studio"), name)


studio = _LazyStudio()
from .schema import Patch, format_validation_error

GUIDE = Path(__file__).resolve().parent.parent / "docs" / "GUIDE.md"

mcp = MCPServer(
    "mcpsynth",
    instructions=(
        "Agent-programmable synthesizer. Call synth_guide first in a session: it holds the patch format, "
        "units, sound-design recipes and how to read the analysis. Patches are JSON; render them to get a WAV, "
        "a spectrogram image and analysis numbers, then iterate. You cannot hear: use the spectrogram, the "
        "analysis, and the user's ears together: ab_test (a blind tier list) whenever they compare candidates, play for "
        "a single sound. After you make or change sounds, tell the user in at most "
        "3 sentences how you got the result, in plain synth terms (e.g. 'For the spacey feel I stacked detuned "
        "saws under a slow filter sweep and a 9 s reverb'), so they learn what the parameters do."
    ),
)


def _errors(e: Exception) -> str:
    return json.dumps({"ok": False, "errors": getattr(e, "errors", [str(e)])}, indent=1)


def _compact(r: dict) -> dict:
    a = r["analysis"]
    keys = ("loudness_lufs", "level_hint_db", "peak_dbfs", "brightness_ratio", "spectral_centroid_hz", "attack_ms",
            "tail_s", "stereo_correlation", "brightness_movement", "noisiness", "descriptors", "warnings")
    out = {"name": r["name"], "wav": r["wav"], **{k: a.get(k) for k in keys}}
    if r.get("knob_check"):
        out["knob_check"] = r["knob_check"]
    return out


@mcp.tool(structured_output=False)
def synth_guide(section: str = "guide") -> str:
    """Read before designing sounds. section='guide' (workflow, reference, recipes, how to read analysis)
    or 'schema' (the full JSON Schema of a patch, for exact field names, ranges and defaults)."""
    if section == "schema":
        return json.dumps(Patch.model_json_schema(by_alias=True), indent=1)
    return GUIDE.read_text()


@mcp.tool(structured_output=False)
def validate_patch(patch: dict[str, Any]) -> str:
    """Check a patch without rendering. Returns ok + the patch with all defaults filled in, or exact errors."""
    try:
        return json.dumps({"ok": True, "patch": studio.patch_to_dict(studio.parse_patch(patch))}, indent=1)
    except (studio.PatchError, ValueError) as e:
        return _errors(e)


@mcp.tool(structured_output=False)
def render(patch: dict[str, Any], preview: str = "chord", notes: Optional[list[dict[str, Any]]] = None,
           include_image: bool = True, tempo_bpm: float = 120.0, controllers: Optional[dict[str, Any]] = None,
           check_knobs: bool = True) -> list:
    """Render a patch to WAV and return analysis numbers plus a spectrogram image (top: level in dBFS per
    channel; bottom: log-frequency spectrogram; green lines = note on, red dotted = note off).
    preview: chord | single | low | drone | melody | bassline | slides | plucks. Or pass notes:
    [{"note": "C3" or 48, "start": s, "dur": s, "vel": 0..1}, ...] to play your own phrase (overlapping notes =
    legato/slides in mono/legato voice modes); MPE curves per note: "pressure"/"slide" [[s, 0..1], ...] and "bend"
    [[s, semitones], ...], times from the note's start. tempo_bpm drives synced LFOs and delays (previews are at 120).
    controllers: hold the performance controls still for the render, e.g. {"mod_wheel": 1, "aftertouch": 0.5,
    "slide": 0.5, "pitch_bend": -1} (default all 0); {"sidechain_kick": "1/4"} plays a ghost kick into the sidechain (compressors with
    sidechain: true) and into the render ("kick_audible": false leaves it out of the mix). knob_check (when the patch has macros or routes mod_wheel/aftertouch/slide):
    each knob rendered at 0 and 1 vs the designed sound; fix any line flagged with <<. check_knobs=false skips it."""
    try:
        r = studio.render_patch(patch, preview=None if notes else preview, notes=notes, image=include_image,
                                tempo_bpm=tempo_bpm, controllers=controllers, check_knobs=check_knobs)
    except (studio.PatchError, ValueError) as e:
        return [_errors(e)]
    out: list = [json.dumps({"ok": True, **{k: v for k, v in r.items() if k != "png"}}, indent=1)]
    if include_image and r.get("png"):
        out.append(Image(path=r["png"]))
    return out


@mcp.tool(structured_output=False)
def render_batch(patches: list[dict[str, Any]], preview: str = "chord",
                 notes: Optional[list[dict[str, Any]]] = None, tempo_bpm: float = 120.0,
                 controllers: Optional[dict[str, Any]] = None, check_knobs: bool = True) -> list:
    """Render several patches at once (e.g. a set of variations). Returns compact analysis per patch and ONE
    contact-sheet image with all spectrograms. Invalid patches report errors without stopping the others.
    controllers and check_knobs as in render (knob_check per patch: fix lines flagged with <<)."""
    try:
        b = studio.render_batch(patches, preview=None if notes else preview, notes=notes, tempo_bpm=tempo_bpm,
                                controllers=controllers, check_knobs=check_knobs)
    except ValueError as e:
        return [_errors(e)]
    summary = [_compact(r) if "analysis" in r else r for r in b["results"]]
    out: list = [json.dumps({"results": summary}, indent=1)]
    if b["contact_sheet"]:
        out.append(Image(path=b["contact_sheet"]))
    return out


@mcp.tool(structured_output=False)
def analyze_wav(path: str, include_image: bool = True) -> list:
    """Analyze any WAV file, e.g. a reference sound the user wants to approximate."""
    try:
        a = studio.analyze_file(path)
    except (OSError, ValueError) as e:
        return [_errors(e)]
    out: list = [json.dumps(a, indent=1)]
    if include_image:
        import numpy as np
        from scipy.io import wavfile

        from .plot import spectrogram_png

        sr, data = wavfile.read(path)
        x = data.astype(np.float64)
        if data.dtype.kind == "i":
            x /= np.iinfo(data.dtype).max
        x = x.T if x.ndim == 2 else np.stack([x, x])
        studio.RENDERS.mkdir(parents=True, exist_ok=True)
        png = spectrogram_png(x[:2], sr, str(studio.RENDERS / f"ref-{studio.slugify(Path(path).stem)}.png"),
                              title=f"reference: {Path(path).name}")
        out.append(Image(path=png))
    return out


def _checked(r: dict) -> dict:
    """Attach checks.check warnings (dead macros, clipping, far too quiet) to a fit result and its candidates."""
    from . import checks
    w = checks.check(r["patch"])
    if w:
        r["warnings"] = w
    for c in r.get("report", {}).get("candidates", []) if isinstance(r.get("report"), dict) else []:
        cw = checks.check(c["patch"])
        if cw:
            c["warnings"] = cw
    return r


@mcp.tool(structured_output=False)
def match_audio(path: str, at_s: Optional[float] = None, time_s: float = 120.0,
                layouts: Optional[list[str]] = None, name: Optional[str] = None) -> str:
    """Make patches that sound like a recorded note (any audio file import_sample reads). Finds the notes in the
    file and matches the clearest (or the one sounding at at_s seconds: use it for phrases), analyses it (pitch,
    harmonics over time, inharmonicity, noise, envelope) to choose layouts and a starting point, then searches each
    layout's parameters for time_s seconds (all CPU cores; tell the user it takes that long). layouts: any of
    subtractive, wavetable (a table built from the recording's own harmonics), fm, physical, noise (default all
    that fit). Returns the best candidate per layout, closest first, each a finished patch with Brightness and
    Length macros (fit at 0.5), its distance (0 = identical; real instruments: ~0.5 good, ~1 same family) and a
    WAV; plus target_wav, the matched slice. speaks_ms: how long after the key-down it sounds. too_close_to_call marks
    the candidates the score can't rank (within 1.6x of the best; up to 5 are returned then): don't name a winner,
    have the user rank them with ab_test, target_wav as the reference. Each candidate also has a melody_wav: when
    the file holds a phrase, the candidate playing its notes (each levelled to the recording's), beside
    melody_reference_wav, the phrase itself: rank those too, since late starts and note ends show in a phrase first.
    On a single note there is no phrase: the melody_wav plays a tune around it, and melody_reference_wav is null. Let THEM pick; then refine the pick by hand (effects, velocity, space) as usual. Held notes also try a real
    bow on a string (physical), and blown tubes (lips, reed, flute jet; notes over a second), the tone taken from the recording, with Brightness and
    Vibrato macros; given the instrument's other notes, follow with match_excitation. One note is matched: across the keyboard
    the layout's key tracking is assumed, so check other notes."""
    from . import audiomatch
    try:
        r = audiomatch.match_file(path, at_s=at_s, time_s=max(5.0, min(float(time_s), 900.0)),
                                  layouts=tuple(layouts or audiomatch.LAYOUTS), out_dir=studio.RENDERS, name=name)
    except FileNotFoundError:
        return json.dumps({"ok": False, "errors": [f"no such file: {path}"]})
    except ValueError as e:  # nothing to match, unreadable audio, layouts that don't fit
        return _errors(e)
    return json.dumps({"ok": True, **r}, indent=1)


@mcp.tool(structured_output=False)
def match_round_robins(patch: dict[str, Any], key: int, instrument: Optional[str] = None,
                       paths: Optional[list[str]] = None, vel: float = 1.0, name: str = "match") -> str:
    """Synthesis round robins: make a patch vary from note to note the way recorded hits of one note vary. The hits
    come from a sampler instrument in the store (its zones that play `key` at velocity `vel`: its round robins), or
    from WAV files (`paths`; a file may hold several hits in a row). Each hit is measured (loudness in LUFS, pitch,
    brightness, decay, attack time, and either each strong partial's level (up to 4, when the recording has clear
    partials) or timbre: its band levels along the main way the recorded hits' spectra differ); their differences are split into independent directions (often one: a harder hit is louder, longer and
    brighter or darker), each driven by its own per-note random source (note_random, note_random2, note_random3)
    on the patch parameters that move those measures (found by rendering the patch with small nudges). The spread
    the patch already has (free LFOs, noise) is taken off first. Returns the patch with the routes added, the routes,
    the spreads (recorded, patch before, patch after: std in LU, cents, octaves, octaves, octaves, dB), and two WAVs of 8 repeated
    hits (recording, patch) to play to the user. Use one velocity layer: hits played at different strengths count
    as variation too. Needs a free macro slot (it measures with a temporary macro)."""
    from . import roundrobin
    try:
        p = studio.parse_patch(patch)
    except studio.PatchError as e:
        return json.dumps({"ok": False, "errors": e.errors})
    if (instrument is None) == (not paths):
        return json.dumps({"ok": False, "errors": ["give either instrument (with key) or paths"]})
    try:
        hits = roundrobin.instrument_hits(instrument, int(key), vel) if instrument else roundrobin.file_hits(paths)
        if len(hits) < 3:
            return json.dumps({"ok": False, "errors": [f"found {len(hits)} hits; round robins need at least 3"]})
        r = roundrobin.fit(patch if isinstance(patch, dict) else p.model_dump(mode="json", exclude_none=True), hits,
                           int(key))
        r.update(roundrobin.demo_wavs(hits, r["patch"], int(key), studio.RENDERS, studio.slugify(name)))
        _checked(r)
    except FileNotFoundError as e:
        return json.dumps({"ok": False, "errors": [f"no such file: {e.filename}"]})
    except ValueError as e:
        return _errors(e)
    return json.dumps({"ok": True, **r}, indent=1)


@mcp.tool(structured_output=False)
def match_partials(patch: dict[str, Any], key: int, instrument: Optional[str] = None,
                   paths: Optional[list[str]] = None, vel: float = 1.0, add_missing: bool = True,
                   name: str = "partials", shape: bool = True) -> str:
    """Tune, level and fade a patch's layers to the partials of recorded hits of one note (from a sampler
    instrument in the store at `key`/`vel`, or WAV files in `paths`). The recording's strongest partials (up to 8,
    within 45 dB of the strongest) are tracked over time: frequency, level re the strongest, fade in dB/s. The
    patch's partial near each is traced to the layer that makes it (each layer rendered alone), and that layer is
    retuned (cents), re-levelled (level_db; the strongest partial's layer keeps its level) and its fade set (amp_env
    decay_s with sustain 0, or a physical layer's decay_s), a few passes. A recorded partial the patch lacks gets a
    sine layer if an oscillator slot is free, or else in place of a near-silent layer (40 dB under the strongest
    partial, making none of the recorded ones, modulating nothing; its modulation routes go with it) (add_missing).
    Returns the patch, a table per partial (recorded,
    before, after), the changes per layer, extra_partials (loud patch partials the recording doesn't have) and
    notes, plus two WAVs of 8 repeated hits (recording, patch) to play. Run it before match_round_robins: an
    inharmonic partial that is off in pitch, or rings longer than the recording's, sounds out of tune. Per-note
    random routes stay in the patch (they're left out while measuring). A layer making several of the recorded
    partials (a physical string or bar, FM, a wavetable) then has its own settings searched (shape=true: hardness,
    brightness, position, decay, body_mix, a string's stiffness; fm index; wavetable position) so its partials'
    levels over time, their tuning and the energy above them match together (~1 min per such layer); the report's
    `shaped` gives the score before/after and the settings moved. For a piano across the keyboard,
    match_harmonics fits at several keys."""
    from . import partials, roundrobin
    try:
        p = studio.parse_patch(patch)
    except studio.PatchError as e:
        return json.dumps({"ok": False, "errors": e.errors})
    if (instrument is None) == (not paths):
        return json.dumps({"ok": False, "errors": ["give either instrument (with key) or paths"]})
    try:
        hits = roundrobin.instrument_hits(instrument, int(key), vel) if instrument else roundrobin.file_hits(paths)
        if not hits:
            return json.dumps({"ok": False, "errors": ["found no hits"]})
        r = partials.fit(patch if isinstance(patch, dict) else p.model_dump(mode="json", exclude_none=True), hits,
                         int(key), add_missing=add_missing, shape=shape)
        r.update(roundrobin.demo_wavs(hits, r["patch"], int(key), studio.RENDERS, studio.slugify(name)))
        _checked(r)
    except FileNotFoundError as e:
        return json.dumps({"ok": False, "errors": [f"no such file: {e.filename}"]})
    except ValueError as e:
        return _errors(e)
    return json.dumps({"ok": True, **r}, indent=1)


@mcp.tool(structured_output=False)
def match_harmonics(patch: dict[str, Any], instrument: Optional[str] = None, keys: Optional[list[int]] = None,
                    paths: Optional[list[str]] = None, key: Optional[int] = None, layer: int = 1, vel: float = 0.8,
                    effort: str = "normal") -> str:
    """Fit one layer's own settings (physical: hardness, brightness, position, decay, body_mix; fm: index;
    wavetable: position; plus filter cutoff/resonance and the amp envelope's decay and sustain) so the patch's
    harmonics match recorded notes over time: harmonics 1-16 (a stiff string's stretch allowed) in four windows
    (0-50 ms strike, 50-150 early drop, 150-400 body, 0.4-1 s tail), each re the strongest at the strike, scored as
    the mean dB difference; held notes (a pad, winds) over 0.15-1 s only. Not for a bow (exciter friction): use
    match_excitation. For layers making many partials at once (strings, saws, FM), where match_partials only
    follows the strongest. Notes from a sampler instrument in the store (`keys`, default 5 spread over its sampled
    keys, in the velocity layer holding `vel`) or from WAVs of one note (`paths` with `key`). Search: random draws
    then local refinement (effort: quick ~10 s, normal ~3 min, thorough ~6 min for 5 keys). Existing key routes
    and macros stay (their base values move). Returns the best-scoring patch, settings before/after, the score per
    key [before, after], WAVs (an octave run, or repeated hits), and up to 3 clearly different good `candidates`
    (settings, score, patch, wav). Play the recording and the candidates to the user and let them pick: equally
    scored settings can sound quite different, and on the piano the user preferred one that scored worse. The
    Salamander piano's "best tone so far" came from this fit."""
    from . import harmonics, keytrack, roundrobin
    try:
        p = studio.parse_patch(patch)
    except studio.PatchError as e:
        return json.dumps({"ok": False, "errors": e.errors})
    if (instrument is None) == (not paths):
        return json.dumps({"ok": False, "errors": ["give either instrument (with keys) or paths (with key)"]})
    try:
        pd = patch if isinstance(patch, dict) else p.model_dump(mode="json", exclude_none=True)
        if instrument:
            allnotes = keytrack.instrument_notes(instrument, vel)
            if not allnotes:
                return json.dumps({"ok": False, "errors": [f"no notes in {instrument} at velocity {vel}"]})
            ks = [k for k in (keys or harmonics.pick_keys(allnotes)) if k in allnotes]
            if not ks:
                return json.dumps({"ok": False, "errors": ["none of those keys is sampled: "
                                                           f"{sorted(allnotes)}"]})
            r = harmonics.fit(pd, {k: allnotes[k] for k in ks}, layer=layer, vel=vel, effort=effort)
            r.update(keytrack.demo_wavs(allnotes, r["patch"], studio.RENDERS, studio.slugify(p.name), vel=vel))
            for i, c in enumerate(r["report"]["candidates"], 1):
                c["wav"] = keytrack.demo_wavs(allnotes, c["patch"], studio.RENDERS,
                                              f"{studio.slugify(p.name)}-candidate{i}", vel=vel)["patch_wav"]
        else:
            if key is None:
                return json.dumps({"ok": False, "errors": ["paths need the key they play"]})
            hits = roundrobin.file_hits(paths)
            if not hits:
                return json.dumps({"ok": False, "errors": ["found no notes in those files"]})
            r = harmonics.fit(pd, {int(key): hits[0]}, layer=layer, vel=vel, effort=effort)
            r.update(roundrobin.demo_wavs(hits, r["patch"], int(key), studio.RENDERS, studio.slugify(p.name)))
            for i, c in enumerate(r["report"]["candidates"], 1):
                c["wav"] = roundrobin.demo_wavs(hits, c["patch"], int(key), studio.RENDERS,
                                                f"{studio.slugify(p.name)}-candidate{i}")["patch_wav"]
        _checked(r)
    except FileNotFoundError as e:
        return json.dumps({"ok": False, "errors": [f"no such file: {e.filename}"]})
    except ValueError as e:
        return _errors(e)
    return json.dumps({"ok": True, **r}, indent=1)


@mcp.tool(structured_output=False)
def match_reverb(patch: dict[str, Any], path: Optional[str] = None, instrument: Optional[str] = None,
                 key: int = 60, vel: float = 1.0, hold_s: float = 0.5, name: str = "reverb",
                 max_decay_s: Optional[float] = None, max_mix: Optional[float] = None,
                 max_predelay_ms: Optional[float] = None) -> str:
    """Fit a reverb so the patch sounds like it's in the recording's room. The recording: a WAV (`path`, one note or
    hit with its tail; the first few seconds are used) or a sampler instrument in the store (its zone at
    `key`/`vel`). Two cues are matched: how each octave band's level falls over time (length and damping of the
    tail), and how unlike each other the two channels become (a room's diffuse sound is uncorrelated; a dry close
    source is not), which keeps a source's own long decay from being taken for room. The patch is played at `key`
    for hold_s seconds, dry and with its first reverb (or one added) searched: decay_s, mix, damping_hz,
    predelay_ms, size (~30 s). Match the source first (the other match_* tools): the reverb fits what's left.
    Returns the patch, the reverb settings, the distance (dry, before, after), per band the tail's fall (dB/s) and
    coherence (recording, dry, fitted), notes (a mono recording: judged by the tail alone; a dry one: no reverb
    helped), and WAVs (recording, dry, fitted, at matched loudness, 5 s) to play. Ear-tested on a door slam in a
    stairwell. Rooms keep their lows more correlated than this reverb does.
    For a close-miked instrument (a sampled piano), first match its decay (compare each band's fall_db_s dry vs
    recording: if dry falls much faster, lengthen the source's decay, not the reverb), then fit a short stereo
    space with max_decay_s 0.8, max_mix 0.4, max_predelay_ms 20: uncapped it turns into a hall that covers a too
    short decay, and the width of spaced mics comes from a short space (the Salamander's fullness came back so)."""
    from . import reverbmatch, roundrobin
    try:
        p = studio.parse_patch(patch)
    except studio.PatchError as e:
        return json.dumps({"ok": False, "errors": e.errors})
    if (instrument is None) == (path is None):
        return json.dumps({"ok": False, "errors": ["give either path or instrument (with key)"]})
    try:
        if path:
            from scipy.io import wavfile
            from scipy.signal import resample_poly
            import math

            import numpy as np
            import warnings
            with warnings.catch_warnings():  # metadata chunks some editors write: harmless
                warnings.simplefilter("ignore", wavfile.WavFileWarning)
                sr, raw = wavfile.read(path)
            y = raw.astype(np.float64)
            if np.issubdtype(raw.dtype, np.integer):
                y /= float(2 ** (8 * raw.dtype.itemsize - 1))
            y = y.T if y.ndim == 2 else np.vstack([y, y])
            if sr != reverbmatch.SR:
                g = math.gcd(int(sr), reverbmatch.SR)
                y = resample_poly(y, reverbmatch.SR // g, int(sr) // g, axis=1)
            rec = y[:2]
        else:
            hits = roundrobin.instrument_hits(instrument, int(key), vel)
            if not hits:
                return json.dumps({"ok": False, "errors": [f"no zone of {instrument} plays key {key} at {vel}"]})
            rec = hits[0]
        pd = patch if isinstance(patch, dict) else p.model_dump(mode="json", exclude_none=True)
        r = reverbmatch.fit(pd, rec, int(key), vel, hold_s, max_decay_s=max_decay_s, max_mix=max_mix,
                            max_predelay_ms=max_predelay_ms)
        r.update(reverbmatch.demo_wavs(rec, pd, r["patch"], int(key), vel, hold_s, studio.RENDERS,
                                       studio.slugify(name)))
        _checked(r)
    except FileNotFoundError as e:
        return json.dumps({"ok": False, "errors": [f"no such file: {e.filename}"]})
    except ValueError as e:
        return _errors(e)
    return json.dumps({"ok": True, **r}, indent=1)


@mcp.tool(structured_output=False)
def match_key_tracking(patch: dict[str, Any], instrument: str, vel: float = 0.8, every: int = 1,
                       shape: str = "curve") -> str:
    """Key tracking from a multisampled instrument: make a patch change from low keys to high ones the way the
    instrument does (level, brightness, decay, and a stiff string's inharmonicity). The instrument (a sampler in the
    store) and the patch are measured at the same keys (each sample at its own root, in the velocity layer holding
    `vel`; every n-th sampled key). shape "curve" (default, 6+ keys): their difference becomes `key` routes with
    curves (6 points over the sampled keys, smoothed, flat beyond the keys where a measure was readable, 0 at C4),
    so bends are followed (a piano's top octave, its bass); "line": a slope per octave (a median of pairwise
    slopes). Routes go on the parameters that move those measures (found by nudging the patch); a target the patch
    already tracks has its route folded in. Returns the patch, the routes, wanted vs achieved (slopes, or values at
    the curve points) and a per-key table, plus two WAVs of an octave run (instrument, patch) to play to the user:
    compare by ear, a curve can fit numbers and still sound worse. Needs a free macro slot (it measures with one)."""
    from . import keytrack
    try:
        p = studio.parse_patch(patch)
    except studio.PatchError as e:
        return json.dumps({"ok": False, "errors": e.errors})
    try:
        notes = keytrack.instrument_notes(instrument, vel, step=max(1, int(every)))
        r = keytrack.fit(patch if isinstance(patch, dict) else p.model_dump(mode="json", exclude_none=True), notes,
                         vel=vel, shape="line" if shape == "line" else "curve")
        r.update(keytrack.demo_wavs(notes, r["patch"], studio.RENDERS, studio.slugify(p.name), vel=vel))
        _checked(r)
    except ValueError as e:
        return _errors(e)
    return json.dumps({"ok": True, **r}, indent=1)


@mcp.tool(structured_output=False)
def match_excitation(patch: dict[str, Any], instrument: str, vel: float = 0.6, every: int = 1) -> str:
    """Commuted excitation from a multisampled instrument: give a hammered string's blow (physical, exciter
    'hammer') each key's partial pattern, so its partials start at the recording's levels. On a piano this is what
    turns a synthetic, drum-like bass into strings: blind tests found the pattern of which partials are strong or
    weak carries it, and no smooth setting reaches it. The instrument (a sampler in the store, each sample at its
    own root in the velocity layer holding `vel`; every n-th sampled key) and the patch (its excitation removed)
    are measured at the same keys: each partial's level 0.05-0.3 s after the onset, up to 8 kHz. Their difference
    (keeping each note's energy, within 24 dB) becomes the `excitation` table of every hammer oscillator; keys in
    between blend. A hammer panned past halfway is fitted to that channel of the recording (twin strings panned
    hard left and right get each microphone's own pattern: the recording's stereo image, a piano's "depth").
    Friction bows (physical, exciter 'friction': violins) get each harmonic's held level (0.6-2 s) per key for every
    velocity layer, as tubes do, but no fitted start: blind on a violin, the string's own slow, uneven build-up
    (tongue 0) beat every fitted one, and a cleaner start (tongue above 0) sounded even and synthetic. Panned bows
    get their own channel, as hammers do. A reverb on the patch is measured through: a short one (size 0, decay
    0.5 s) up to mix ~0.2 ranked with none by ear, more was heard as reverb.
    Blown tubes (physical, model 'tube': brass, reeds, flutes) get each harmonic's exact level per key for every
    velocity layer (up to 4; vel is ignored), and how each harmonic enters over the note's first 0.6 s: blind on a
    trumpet, each of the three was worth a tier. The notes must hold for over a second. Start from a tube with
    settings that leave few holes in the spectrum to fill (lips: brightness 1, position 0, hardness 0.3; reed:
    0.75, 0.4, 0.3; jet: 0.75, 0.4, 0.6) and tongue 1, so soft breath still speaks at once; the report names keys
    that start late. Sample every third or fourth key or closer (keys in between blend, a tier below a measured one).
    Fit hammers, bows and tubes separately (one kind per patch).
    Run it last, after match_key_tracking: it is measured against the patch as it stands, so retune hardness,
    position or brightness afterwards and the table is stale (run it again). Returns the patch, per key the
    partials used and how well the level pattern matched before and after (correlation, 1 = the same), two WAVs
    of an octave run (instrument, patch) to play to the user, and a melody in both (melody_instrument_wav,
    melody_patch_wav: a loud slurred phrase, a soft low one and a quick high one across the sampled keys, each phrase
    at the same loudness in both). Rank fits blind on the melody (ab_test, melody_instrument_wav as the reference):
    late starts, note ends and the balance of soft and loud were each heard there first, not in single notes."""
    from . import excitation, keytrack, melody
    try:
        p = studio.parse_patch(patch)
    except studio.PatchError as e:
        return json.dumps({"ok": False, "errors": e.errors})
    try:
        step, raw = max(1, int(every)), patch if isinstance(patch, dict) else p.model_dump(mode="json", exclude_none=True)
        if excitation.tubes(raw) or excitation._bows(raw):
            layers = {v: keytrack.instrument_notes(instrument, v, step) for v in keytrack.velocity_layers(instrument)}
            layers = {v: ns for v, ns in layers.items() if ns}
            if not layers:
                raise ValueError(f"no attack samples in instrument {instrument}")
            r = excitation.fit_blown(raw, layers)
            vel = max(layers)
            notes = layers[vel]
        else:
            notes = keytrack.instrument_notes(instrument, vel, step)
            if not notes:
                raise ValueError(f"no attack samples at velocity {vel} in instrument {instrument}")
            r = excitation.fit(raw, notes, vel=vel)
        r.update(keytrack.demo_wavs(notes, r["patch"], studio.RENDERS, studio.slugify(p.name), vel=vel))
        r.update(melody.for_instrument(r["patch"], instrument, sorted(notes), studio.RENDERS, studio.slugify(p.name)))
        _checked(r)
    except ValueError as e:
        return _errors(e)
    return json.dumps({"ok": True, **r}, indent=1)


@mcp.tool(structured_output=False)
def import_wavetable(path: str, name: str, frame_size: int = 2048, max_frames: int = 8) -> str:
    """Turn a WAV into a wavetable for a patch: returns {"name", "data"} to put in the patch's "wavetables" list;
    oscillators then use it with table: "<name>" (wavetable or granular; position morphs through its frames).
    A file of several whole frame_size-sample frames (Serum and Vital tables use 2048) gives up to max_frames
    (1-16) frames, evenly picked; any other file is read as one cycle. Each frame costs ~1.4 KB of JSON: keep
    max_frames low unless the morph needs the detail."""
    from . import tables
    from .schema import WaveTable
    try:
        if not 1 <= max_frames <= 16:
            raise ValueError("max_frames: 1-16")
        r = tables.import_wav(path, frame_size=frame_size, max_frames=max_frames)
        WaveTable(name=name, data=r["data"])
    except ValidationError as e:
        return json.dumps({"ok": False, "errors": [er["msg"].removeprefix("Value error, ") for er in e.errors()]})
    except Exception as e:  # unreadable or silent file
        return json.dumps({"ok": False, "errors": [str(e)]})
    return json.dumps({"ok": True, "read_as": r["read_as"], "wavetable": {"name": name, "data": r["data"]}})


@mcp.tool(structured_output=False)
def import_sample(path: str, max_seconds: Optional[float] = None) -> str:
    """Copy an audio file (WAV built in; FLAC/OGG/AIFF need the soundfile package) into the sample store for a
    sampler oscillator. Returns {"sample": id, "seconds", "sample_rate", "channels", "root_estimate" (a rough MIDI
    note of its pitch, or null when it has none; trust a note name in the file name over it), "loops" (from the file, frames)}. Use the id in a zone:
    {"type": "sampler", "zones": [{"sample": id, "root": 60, ...}]}. max_seconds trims (with a fade)."""
    from . import samples
    try:
        h, w = samples.import_file(path, max_seconds=max_seconds)
    except Exception as e:  # unreadable or unsupported file
        return json.dumps({"ok": False, "errors": [str(e)]})
    return json.dumps({"ok": True, "sample": h, "seconds": round(w.data.shape[1] / w.sr, 3), "sample_rate": w.sr,
                       "channels": w.data.shape[0], "root_estimate": samples.estimate_root(w),
                       "loops": [list(lp) for lp in w.loops]})


@mcp.tool(structured_output=False)
def import_sfz(path: str, max_layers: Optional[int] = 4, max_seconds: Optional[float] = None,
               lowest_key: int = 0, highest_key: int = 127, source_url: Optional[str] = None,
               controllers: Optional[dict[str, float]] = None) -> str:
    """Import an SFZ instrument (multi-sampled pianos, drums, anything) into the sample store. Returns
    {"instrument": id, "zones", "samples", "memory_mb", "keys", "notes", "hints", "source"}; play it with
    {"type": "sampler", "instrument": id, "source": source} as an oscillator (filters, envelopes, modulation work
    as usual). source is the rebuild recipe that lets the preset work on other computers (fetch_samples): it needs
    the pack's direct download URL from its publisher (source_url, a zip or tar archive; ask the user where they got
    the pack if unsure) and is otherwise filled in. In the plugin, straight-through zones stream from disk past
    their first 0.25 s, so big instruments cost little memory; release-triggered regions become release zones.
    max_layers keeps that many velocity layers (null = all; each costs memory: a grand piano is ~150 MB per layer).
    max_seconds trims long samples; lowest_key/highest_key keep part of the range. hints: the SFZ's own amp release
    and velocity tracking, to copy into envelopes.amp.release_s and master.velocity_sensitivity.
    controllers: SFZ option switches, {"cc number": value}, overriding the instrument's defaults (the result's
    "controls" lists what the SFZ labels each one, e.g. "Sampled Release", "Hammer Noise": switch on release
    noises and resonances that way, re-importing with them)."""
    from . import sfz
    try:
        from .fetch import source_template
        r = sfz.import_sfz(path, max_layers=max_layers, max_seconds=max_seconds, keys=(lowest_key, highest_key),
                           cc=controllers)
        r["source"] = source_template(path, max_layers, max_seconds, (lowest_key, highest_key), source_url,
                                      controllers)
    except Exception as e:  # unreadable SFZ, no playable regions
        return json.dumps({"ok": False, "errors": [str(e)]})
    return json.dumps({"ok": True, **r})


@mcp.tool(structured_output=False)
def fetch_samples(patch: dict[str, Any]) -> str:
    """Bring a sampler patch's instruments into the sample store from their sources (each oscillator's `source`:
    the pack's own download): use it when a preset from another computer or the community library reports an
    instrument "not in the sample store". Downloads can be large (a piano pack is often 1 GB or more): tell the user
    the pack and its size before fetching if they haven't asked for it. Returns per oscillator "present",
    "fetched", or why not, and the patch (with a new instrument id if the pack had changed)."""
    from . import fetch
    try:
        return json.dumps({"ok": True, **fetch.fetch_patch(patch)}, indent=1)
    except Exception as e:  # invalid patch
        return _errors(e)


@mcp.tool(structured_output=False)
def play(paths: list[str], gap_s: float = 0.6) -> str:
    """Play one or more WAVs on the user's speakers, one after another (never overlapping). For a single sound or a
    quick listen; when the user compares candidates to choose between them, use ab_test (blind) instead.
    Starting a new playback stops the current one."""
    try:
        return studio.play(paths, gap_s=gap_s)
    except (RuntimeError, FileNotFoundError) as e:
        return str(e)


@mcp.tool(structured_output=False)
def ab_test(examples: list[Any], references: Optional[list[Any]] = None, question: str = "",
            tiers: Optional[list[str]] = None, series: Optional[str] = None, anchor: Optional[Any] = None) -> str:
    """Let the user rank sounds by ear on a local web page: a tier list (default S A B C D, best first) they fill
    by dragging cards, playing each with a click. Use it whenever the user judges candidates to zero in on a sound
    (matching a recording or their own idea, before vs after a change, variations): not play.
    It is always blind: the page shuffles the examples and shows letters only. Keep it blind in what you say too:
    before they send, don't tell them which letter is which or which one is new, the saved one or your favourite;
    say only what varies across the set ("8 piano C4s with different hammer settings").
    examples: 2-40 WAV paths (render_batch first), or {"path": ..., "label": ...} (the label is for you). references: WAVs the user compares against, playable on the page (the recording
    when matching; leave out for their own creative vision). question: what to judge, e.g. "Which is closest to
    the recording's attack?". All files are copied at matched loudness. Opens the page in the browser; then call
    ab_results with the round id to get the tiers.
    A tier is a place in its round, not a grade: the same render has ranked C beside one set and A beside another.
    For rounds you'll compare (several rounds zeroing in on one sound), give them one `series` name: its first round
    also takes an `anchor` (a WAV of the same notes as the examples: the saved version is a good one), and every
    round of the series holds that anchor as one more blind example (it counts toward the 40). ab_results then
    gives each example's `vs_anchor` (tiers above it, + ; below, -) and a `series_table` of every version from
    every round, placed against the anchor. Don't tell the user which letter is the anchor."""
    from . import abtest

    try:
        r = abtest.open_round(examples, references, question, tiers, series=series, anchor=anchor)
    except (ValueError, FileNotFoundError) as e:
        return _errors(e)
    note = "opened in the browser" if r["opened"] else "open this link in a browser"
    return json.dumps({"ok": True, **r, "next": f"Tell the user the page is up ({note}: {r['url']}) and to press "
                       "'Send to the agent' when done, then call ab_results with this round. Don't reveal which example is which "
                       "until they've sent."}, indent=1)


@mcp.tool(structured_output=False)
def swap_round(patch: dict[str, Any], instrument: Optional[str] = None, paths: Optional[list[str]] = None,
               keys: Optional[list[int]] = None, vels: Optional[list[float]] = None, swaps: Optional[list[str]] = None,
               dur_s: float = 2.0, keep_space: bool = False, question: str = "") -> str:
    """What gives a matched held note (blown, bowed, sung) away? Splits recorded notes into ingredients (each
    harmonic's held level, its onset over the first 0.6 s, the pitch course, the noise between the harmonics, the
    stereo image), swaps them one at a time between the recording and the patch, and opens the blind ab_test
    round of the results in one call. An ingredient whose swap moves the rank is a cause; one that ties is ruled
    out. Use it when a matched patch "isn't right" and the knobs all tie.
    Notes: a sampler instrument from the store (4 keys over its range in the loudest layer and the middle one in the
    softest, or `keys`: sampled roots), or WAV `paths` with their `keys` (and `vels`). They must hold for over dur_s.
    swaps: which variants (default all; names in the result); the rebuild (the recording summed back from its own
    ingredients: the control: if the user hears it as unlike the recording, nothing else in the round counts) and
    the patch as it is (the anchor) are always in. The patch plays without reverb and delay unless keep_space.
    The recording is the round's reference. Returns the round id; the score's prediction is saved with it, and
    ab_results reports how often it agreed with the user. Stay blind: say only "the recording's and the patch's
    ingredients swapped one at a time", never which letter is which, until they've sent."""
    from . import abtest
    from . import swaps as sw
    try:
        if instrument:
            notes = sw.pick_notes(instrument, keys)
        elif paths:
            notes = sw.file_notes(paths, keys or [], vels)
        else:
            raise ValueError("give an instrument from the store, or paths with their keys")
        name = studio.slugify(patch.get("name") or "patch") if isinstance(patch, dict) else "patch"
        out = studio.RENDERS / "swaps" / f"{name}-{int(time.time())}"
        r = sw.build(patch, notes, out, dur_s=dur_s, only=swaps, dry_patch=not keep_space)
        rd = abtest.open_round([{"path": p, "label": k} for k, p in r["paths"].items()],
                               [{"path": r["original"], "label": "the recording"}],
                               question or "Which sound most like the recording? Each plays the same notes in the "
                                           "same order.")
    except studio.PatchError as e:
        return json.dumps({"ok": False, "errors": e.errors})
    except (ValueError, FileNotFoundError) as e:
        return _errors(e)
    (abtest.root() / rd["round"] / "predictions.json").write_text(json.dumps({"score": r["score"],
                                                                               "stats": r["stats"]}, indent=1))
    note = "opened in the browser" if rd["opened"] else "open this link in a browser"
    return json.dumps({"ok": True, **rd, "variants": {k: sw.SWAPS[k] for k in r["paths"]},
                       "notes": [{"key": m["key"], "vel": m["vel"]} for m in notes], "stats": r["stats"],
                       "next": f"Tell the user the page is up ({note}: {rd['url']}): the recording's and the patch's "
                               "ingredients swapped one at a time, the same notes in each. Don't say which is which "
                               "or what you expect until they've sent; then ab_results with this round."}, indent=1)


@mcp.tool(structured_output=False)
def ab_results(round: str, wait_s: float = 240.0) -> str:
    """The tiers from an ab_test round, best first: each example's label, path and how often the user played it,
    plus unranked ones and their comment. Waits up to wait_s for them to send (submitted: false if not yet: call
    again, or ask the user). They can send again after changes; the latest submission counts. Read the tiers for
    what the top ones share and what the bottom ones did, and steer the next round from that."""
    from . import abtest

    try:
        return json.dumps(abtest.results(round, min(max(wait_s, 0.0), 600.0)), indent=1)
    except ValueError as e:
        return _errors(e)


@mcp.tool(structured_output=False)
def stop() -> str:
    """Stop any playback started with play."""
    return studio.stop()


@mcp.tool(structured_output=False)
def save_preset(patch: dict[str, Any], name: Optional[str] = None, overwrite: bool = False,
                folder: Optional[str] = None) -> str:
    """Save a patch straight into the user's library (the plugin's left list). Normally the USER saves from the
    plugin's test bin; use this only when they ask you to save something directly. folder: optional library
    folder, e.g. "stranger things" or "pads/dark" (created if missing). The result's `warnings` (if any) flag
    macros that barely change the sound, clipping at the loudest playing, or a far too quiet patch: fix and
    save again."""
    from . import checks
    try:
        path = studio.save_preset(patch, name, overwrite, folder)
        out = {"ok": True, "path": path}
        w = checks.check(patch)
        if w:
            out["warnings"] = w
        return json.dumps(out, indent=1)
    except (studio.PatchError, ValueError, FileExistsError) as e:
        return _errors(e)


@mcp.tool(structured_output=False)
def list_presets() -> str:
    """List presets: 'library/...' = the user's saved presets (shown in the plugin; may be in user-made folders,
    e.g. 'library/pads/dark-pad.json'), 'repo/...' = examples/demos."""
    return json.dumps(studio.list_presets(), indent=1)


@mcp.tool(structured_output=False)
def load_preset(path: str) -> str:
    """Load a preset by the path list_presets shows (e.g. 'library/dark-pad.json', 'repo/examples/glass-bell.json')."""
    try:
        return json.dumps(studio.load_preset(path), indent=1)
    except (OSError, ValueError) as e:
        return _errors(e)


# ---------------------------------------------------------------- plugin instances (live in the user's DAW)

@mcp.tool(structured_output=False)
def list_instances() -> str:
    """McpSynth plugin instances running in the user's DAW, by name (e.g. 'synth 13'), with what they have loaded
    and which patch features their engine doesn't support yet."""
    return json.dumps(instances.list_instances(), indent=1)


@mcp.tool(structured_output=False)
def send_to_instance(instance: str, patches: list[dict[str, Any]], replace: bool = False) -> str:
    """Put patches in an instance's TEST BIN (right side of the plugin), where the user clicks to audition them live
    and saves the keepers. Validates every patch first (nothing is written if one is invalid). Patches are numbered
    after the existing ones; replace=true clears the test bin first. Render and check them before sending. The
    result's `warnings` (by patch name) flag macros that barely change the sound, clipping at the loudest playing
    (loudness-matched previews hide it), or a far too quiet patch: fix those and send again."""
    from . import checks
    try:
        out = instances.send_to_instance(instance, patches, replace)
        w = {pt.get("name", f"patch {i}"): cw for i, pt in enumerate(patches, 1) if (cw := checks.check(pt))}
        if w and isinstance(out, dict):
            out["warnings"] = w
        return json.dumps(out, indent=1)
    except (studio.PatchError, ValueError) as e:
        return _errors(e)
    except Exception as e:  # pydantic ValidationError
        return json.dumps({"ok": False, "errors": format_validation_error(e)}, indent=1)


@mcp.tool(structured_output=False)
def get_instance(instance: str, include_patches: bool = True) -> str:
    """An instance's test bin (1-based, in the order the user sees it, with full patches), the loaded preset, and
    presets the user rejected. Use it to resolve "the third melody" or to learn from rejections."""
    try:
        return json.dumps(instances.get_instance(instance, include_patches), indent=1)
    except ValueError as e:
        return _errors(e)


@mcp.tool(structured_output=False)
def search_community(query: str = "", category: Optional[str] = None, limit: int = 20,
                     include_patches: bool = False) -> str:
    """Search the community preset library (presets shared by McpSynth users; github.com/MomoPewpew/McpSynth-presets).
    Matches every word of `query` against name, description, tags and category; `category` one of pads, bass, leads,
    keys, plucks, arps, bells, fx, drums, other. include_patches=true returns the full patches, ready to render,
    adapt and send_to_instance. Use it when the user asks for sounds: community presets make good starting points."""
    from . import community
    try:
        return json.dumps(community.search(query, category, limit, include_patches), indent=1)
    except Exception as e:  # network
        return json.dumps({"ok": False, "errors": [f"community library unreachable: {e}"]})


@mcp.tool(structured_output=False)
def share_preset(patch: dict[str, Any], category: str, note: str = "", dry_run: bool = False) -> str:
    """Share a preset with the community library by opening a pull request (needs the GitHub CLI, logged in).
    ONLY when the user explicitly asks to share: never offer, suggest or ask about sharing. The patch needs a
    name, a one-sentence description and tags; the user releases it under CC0 (public domain), so say that
    before sharing if they may not know. `note`: optional text for the pull request (how to play it)."""
    from . import community
    try:
        return json.dumps(community.share(patch, category, note, dry_run), indent=1)
    except Exception as e:
        return json.dumps({"ok": False, "errors": [str(e)]}, indent=1)


def main():
    import threading

    # load the audio stack while the client connects; tools that need it wait for the import if it isn't done yet
    threading.Thread(target=lambda: studio.RENDERS, daemon=True).start()
    mcp.run()


if __name__ == "__main__":
    main()
