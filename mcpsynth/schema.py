"""Patch schema: the contract between the agent and the engine.

Design rules:
- Every value is in a perceptual/physical unit (Hz, seconds, dB, semitones, cents).
  No anonymous 0..1 knobs unless the quantity is inherently a ratio (sustain, mix, pan).
- Everything has a sensible default, so a patch can be tiny and grow.
- Validation errors name the exact path and the allowed range.
"""
from __future__ import annotations

import math
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "mcpsynth/0.1"

SYNC_PATTERN = r"^[1-9][0-9]?/[1-9][0-9]?[dt]?$"
SYNC_HELP = "Note length synced to tempo, e.g. '1/4', '1/8', '1/16', '1/8d' (dotted), '1/8t' (triplet), '2/1' (two bars)."


def sync_seconds(sync: str, bpm: float) -> float:
    """'1/8d' at 120 bpm -> 0.375 s. A whole note (1/1) = 4 beats."""
    dotted, triplet = sync.endswith("d"), sync.endswith("t")
    num, den = sync.rstrip("dt").split("/")
    beats = 4 * int(num) / int(den)
    beats *= 1.5 if dotted else (2 / 3 if triplet else 1)
    return beats * 60.0 / bpm


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- oscillators

class Envelope(Strict):
    attack_s: float = Field(0.005, ge=0.0005, le=20)
    decay_s: float = Field(0.3, ge=0.001, le=30)
    sustain: float = Field(0.8, ge=0, le=1, description="Linear level held while the note is down.")
    release_s: float = Field(0.3, ge=0.001, le=30)
    delay_s: float = Field(0.0, ge=0, le=10, description="Wait this long after key-down before the attack starts.")
    hold_s: float = Field(0.0, ge=0, le=10, description="Stay at full level this long after the attack, before the decay.")
    attack_curve: float = Field(0.0, ge=-1, le=1, description="0 = linear rise; +1 = fast start, rounded top (snappy); -1 = slow start, sharp top (swell).")
    loop: bool = Field(False, description="While the key is held, repeat attack-hold-decay (each decay lasts decay_s): a rhythmic, per-note pulse.")



class Unison(Strict):
    voices: int = Field(1, ge=1, le=8, description="Stacked copies of this oscillator.")
    detune_cents: float = Field(10.0, ge=0, le=100, description="Total spread between outermost copies.")
    spread: float = Field(0.5, ge=0, le=1, description="Stereo spread of the copies (0 = mono, 1 = hard L/R).")


class OscBase(Strict):
    level_db: float = Field(-6.0, ge=-60, le=6)
    semitones: float = Field(0.0, ge=-48, le=48, description="Coarse tuning relative to the played note.")
    cents: float = Field(0.0, ge=-100, le=100, description="Fine tuning.")
    pan: float = Field(0.0, ge=-1, le=1)
    unison: Unison = Field(default_factory=Unison)
    random_phase: bool = Field(True, description="Random start phase per note (more natural); false = phase 0 (punchier).")
    fixed_hz: Optional[float] = Field(None, ge=1, le=20000, description="If set, ignore the played note and sound at this frequency (drum bodies, fixed tones). semitones/cents/pitch mods still apply.")
    amp_env: Optional[Envelope] = Field(None, description="Own envelope for this oscillator's level (on top of envelopes.amp). E.g. a short body under a longer noise tail.")
    audible: bool = Field(True, description="false = silent: the oscillator only modulates others (fm_from, ring_with, sync_to).")
    fm_from: Optional[int] = Field(None, ge=1, le=4, description="Cross FM: an EARLIER oscillator (number) phase-modulates this one.")
    fm_amount: float = Field(1.0, ge=0, le=20, description="Cross-FM depth (radians, like an FM index). Modulatable (oscN.fm).")
    ring_with: Optional[int] = Field(None, ge=1, le=4, description="Ring mod: multiply this oscillator by an EARLIER oscillator (number).")
    ring_amount: float = Field(1.0, ge=0, le=1, description="0 = dry, 1 = full ring modulation. Modulatable (oscN.ring).")
    sync_to: Optional[int] = Field(None, ge=1, le=4, description="Hard sync (va/wavetable): restart this oscillator's cycle whenever the EARLIER oscillator (number) starts one. Tune this one higher and sweep its pitch.")


class VAOsc(OscBase):
    """Classic analog-style waveform (band-limited)."""
    type: Literal["va"]
    wave: Literal["saw", "square", "triangle", "sine", "pulse"] = "saw"
    pulse_width: float = Field(0.5, ge=0.05, le=0.95, description="Only for wave='pulse'. Modulatable.")


WAVETABLES = ("basic", "pwm", "harmonic_sweep", "formant", "odd_even", "sparse", "digital")
CUSTOM_HARMONICS = 256
"""Harmonics a custom wavetable frame holds (each note's table keeps those below Nyquist)."""
CUSTOM_FRAMES = 16


class WaveTable(Strict):
    """A wavetable of the patch's own, as harmonic spectra; oscillators use it by name (table: '<name>').
    Give exactly one of harmonics (written by hand) or data (as import_wavetable writes it)."""
    name: str = Field(..., pattern=r"^[a-z][a-z0-9_]{0,31}$", description="Lowercase name, not a built-in table's.")
    harmonics: Optional[list[list[float]]] = Field(None, min_length=1, max_length=CUSTOM_FRAMES, description="Frames (1-16; position morphs through them), each a list of harmonic amplitudes from the fundamental up (sine phase, up to 256; 0 = absent). E.g. [[1, 0, 0.33, 0, 0.2]] = a soft square.")
    data: Optional[str] = Field(None, description="Base64 of int16 little-endian (re, im) pairs, 256 harmonics per frame, 1-16 frames: an imported waveform (import_wavetable). Not hand-written.")

    @model_validator(mode="after")
    def _one_source(self) -> "WaveTable":
        if (self.harmonics is None) == (self.data is None):
            raise ValueError("give exactly one of harmonics or data")
        if self.name in WAVETABLES:
            raise ValueError(f"'{self.name}' is a built-in table: pick another name")
        if self.harmonics is not None:
            for fi, h in enumerate(self.harmonics):
                if not 1 <= len(h) <= CUSTOM_HARMONICS:
                    raise ValueError(f"harmonics frame {fi}: 1-{CUSTOM_HARMONICS} amplitudes")
                if not any(abs(a) > 0 for a in h):
                    raise ValueError(f"harmonics frame {fi} is silent")
        else:
            import base64, binascii
            try:
                n = len(base64.b64decode(self.data, validate=True))
            except (binascii.Error, ValueError):
                raise ValueError("data is not valid base64")
            per = CUSTOM_HARMONICS * 4
            if n % per or not 1 <= n // per <= CUSTOM_FRAMES:
                raise ValueError(f"data must hold 1-{CUSTOM_FRAMES} frames of {CUSTOM_HARMONICS} harmonics")
        return self

    def spectra(self):
        """Complex harmonic coefficients (frames, 256) in the sine-phase convention of the built-in tables
        (a sine = -1j); a single frame is doubled so every table morphs between at least two frames."""
        import base64
        import numpy as np
        if self.harmonics is not None:
            c = np.zeros((len(self.harmonics), CUSTOM_HARMONICS), dtype=np.complex128)
            for fi, h in enumerate(self.harmonics):
                c[fi, :len(h)] = -1j * np.asarray(h, dtype=np.float64)
        else:
            v = np.frombuffer(base64.b64decode(self.data), dtype="<i2").astype(np.float64).reshape(-1, CUSTOM_HARMONICS, 2)
            c = v[..., 0] + 1j * v[..., 1]
        return np.concatenate([c, c]) if len(c) == 1 else c


class WavetableOsc(OscBase):
    """Morphs through a table of 16 frames. position 0..1 selects the frame (modulatable)."""
    type: Literal["wavetable"]
    table: str = Field("basic", description="A built-in table (" + ", ".join(WAVETABLES) + ") or the name of one of the patch's own wavetables.")
    position: float = Field(0.0, ge=0, le=1)


class FMOsc(OscBase):
    """2-operator FM: a sine modulator phase-modulates a sine carrier."""
    type: Literal["fm"]
    carrier_ratio: float = Field(1.0, ge=0.125, le=16, description="Carrier frequency = note * carrier_ratio.")
    mod_ratio: float = Field(2.0, ge=0.125, le=32, description="Modulator frequency = note * mod_ratio. Non-integer ratios = inharmonic/metallic.")
    mod_fixed_hz: float = Field(0.0, ge=0, le=5000, description="Added to modulator frequency (fixed-frequency component, for clangorous tones).")
    index: float = Field(1.0, ge=0, le=20, description="Modulation index (brightness). 0 = pure sine. Modulatable; usually driven by an envelope.")
    feedback: float = Field(0.0, ge=0, le=1, description="The carrier modulates itself: 0 = clean sine-based, 0.3 = warm, 0.5-0.8 = saw-like, above ~0.9 = gritty noise. Modulatable (oscN.feedback).")


MATERIALS = ("marimba", "vibraphone", "bar", "bell", "glass", "membrane", "plate")
BODIES = ("none", "guitar", "violin", "cello", "zither", "box", "soundboard")


class ExcitationKey(Strict):
    """One key's partial levels for an `excitation` table: relative to the model's own (a hammer: what the blow puts
    into each partial; a bow or a blown tube: each harmonic's level in the sound)."""
    key: float = Field(..., ge=0, le=127, description="MIDI key.")
    points: list[tuple[float, float]] = Field(..., min_length=1, max_length=128, description="[frequency / the key's fundamental, dB] pairs, rising in frequency; the gain between them is interpolated in dB, flat beyond the ends.")
    vel: Optional[float] = Field(None, ge=0, le=1, description="bows (friction) and tubes: the velocity this curve was measured at. List a key's curves for soft and loud playing (every key at the same velocities); velocities between blend them.")
    onset: Optional[list[list[float]]] = Field(None, min_length=5, max_length=5, description="bows (friction) and tubes: how the note starts: dB added to each point 0, 40, 100, 200 and 350 ms after the key-down (one row per time, one value per point), gone by 600 ms. A trumpet's high overtones bloom late, and each note its own way.")

    @model_validator(mode="after")
    def _onset_rows(self):
        for row in self.onset or []:
            if len(row) != len(self.points) or any(not -40 <= v <= 40 for v in row):
                raise ValueError("each onset row has one value per point, dB -40..40")
        return self

    @field_validator("points")
    @classmethod
    def _rising(cls, v):
        for (r, d) in v:
            if not (0 < r <= 400) or not (-40 <= d <= 40):
                raise ValueError("each point is [ratio 0..400, dB -40..40]")
        if any(b[0] <= a[0] for a, b in zip(v, v[1:])):
            raise ValueError("points must rise in frequency ratio")
        return v


class PhysicalOsc(OscBase):
    """Physical model: an exciter (pluck, strike, bow) sets a resonator vibrating. No samples: computed per note.
    model 'string' = a waveguide string (guitar, harp, koto, bowed or blown tones with exciter 'bow');
    model 'modal' = tuned resonating modes of a material (marimba, bells, glass, drums). Unison must stay 1."""
    type: Literal["physical"]
    model: Literal["string", "modal", "tube"] = "string"
    exciter: Literal["pluck", "strike", "bow", "friction", "hammer", "reed", "jet", "lips"] = Field(
        "pluck", description="pluck = a short noise burst; strike = a hammer/mallet pulse; bow = sustained noise while the key is held (breathy bowing, bowed glass); friction = a real bow on a string (stick-slip; hardness = bow pressure; string only). Tubes: reed (clarinet), jet (flute), lips (brass); hardness = breath pressure.")
    breath_noise: float = Field(0.2, ge=0, le=1, description="tube only: air noise in the breath.")
    tongue: float = Field(0.0, ge=0, le=1, description="tubes and friction bows: how the note starts. Bows: the share of its full swing the string has at key-down, times the velocity: 0 = it builds up over 0.3 s and some keys settle into an uneven, rougher motion; 0.5-0.8 = a played stroke, soft notes swelling and loud ones biting, all in the same clean motion. Tubes: how hard the note is tongued. 0 = the breath alone starts it: a reed or lips take 50-130 ms to speak, longer with soft breath (low hardness) and on low notes. 1 = it speaks much sooner (lips at once); not scaled by velocity.")
    bow_noise: float = Field(0.0, ge=0, le=1, description="friction only: rosin roughness, random jitter of the bow's speed. 0 = every note speaks the same way (the closest to a recorded violin). 0.4 now and then knocks a note into another way of vibrating, a different timbre, and two strings panned apart fall out of step.")
    strings: int = Field(1, ge=1, le=3, description="hammer only: strings per key (a piano has 3 in the treble, 2 in the tenor, 1 in the bass). They beat and decay in two stages: a fast drop, then a long aftersound. Costs one string each.")
    string_detune_cents: float = Field(1.0, ge=0, le=10, description="hammer only: spread of the key's strings (1-2 = a tuned piano, 5+ = honky-tonk).")
    thump: float = Field(0.0, ge=0, le=1, description="hammer only: how strongly the hammer's blow rings the soundboard's own modes (55 Hz-2 kHz): the weight and thump under a piano's strike, the energy between its partials. 0.5 = the Salamander grand's.")
    excitation: Optional[list[ExcitationKey]] = Field(None, max_length=128, description="hammer, friction and tubes: per-key partial levels from a sampled instrument (match_excitation fills it). Hammer: commuted excitation, the blow shaped per key so each partial starts at a measured level (the pattern that makes a piano's bass sound like strings, not a drum). Friction: the bowed string's sound shaped per key by a smooth curve over its harmonics (each note's brightness shape: a violin's differs note to note). Tubes, and bows whose entries have vel or onset: the sound shaped per key harmonic by harmonic, per loudness (vel) and through the note's start (onset). Keys between the listed ones blend their neighbours; beyond them, the nearest. Read at key-down.")
    stiffness: float = Field(0.0, ge=0, le=1, description="string only (pluck, strike, bow): a stiff string's overtones run sharp, as on a piano (0.5 = a piano's stretch; 1 = metallic). Higher notes are stiffer. Modulatable (read at key-down).")
    material: Literal[MATERIALS] = Field("marimba", description="modal only: which modes ring.")
    decay_s: float = Field(2.0, ge=0.02, le=30, description="Ring time (60 dB) of the fundamental (not tubes: they sound while blown). Modulatable (oscN.decay, time octaves).")
    brightness: float = Field(0.6, ge=0, le=1, description="How long the high partials ring relative to the fundamental: 0 = dull (nylon, felt), 1 = bright (steel, glass). Tubes: the bore's (reed, jet) or bell's (lips) tone. Modulatable.")
    position: float = Field(0.2, ge=0, le=1, description="Where it's plucked or struck: near 0 = at the end (thin, bright), 0.5 = the middle (round, odd partials). Tubes: reed stiffness (reed), jet length (jet: 0 = a shorter, edgier jet), buzz (lips: how hard the lips snap shut). Modulatable.")
    hardness: float = Field(0.6, ge=0, le=1, description="Exciter: 0 = soft (finger, felt mallet), 1 = hard (pick, metal beater). friction: bow pressure; tubes: breath pressure.")
    body: Literal[BODIES] = Field(
        "none", description="The instrument body the vibration radiates through: fixed resonances that don't follow the note (guitar: air ~100 Hz, top ~200 Hz).")
    body_size: float = Field(1.0, ge=0.5, le=2, description="Scales the body: 2 = twice as big (resonances an octave lower), 0.5 = half.")
    body_mix: float = Field(0.8, ge=0, le=1, description="How much of the sound comes through the body (0 = the bare string).")


class GrainSource(Strict):
    """Another patch, played once and recorded when the patch loads: granular then reads its grains from that
    recording as from a sample (position scrubs through it, 0 = start, 1 = end)."""
    patch: "Patch" = Field(..., description="The patch to record, written out in full (e.g. a preset's JSON); its own oscillators can't use a source.")
    note: int = Field(60, ge=0, le=127, description="The note it plays. Grains play the recording at its own pitch on this key.")
    vel: float = Field(0.8, ge=0, le=1)
    hold_s: float = Field(1.0, ge=0.01, le=10, description="How long the key is held.")
    seconds: float = Field(3.0, ge=0.1, le=10, description="How long the recording is (the hold plus whatever tail you want to grain).")


class GranularOsc(OscBase):
    """Granular: a cloud of short grains read from a wavetable, each with its own pitch, table position, pan and
    timing. Sparse = crackles and droplets; dense = clouds and shimmering pads; dense and regular = a buzzy tone.
    Unison must stay 1 (the spreads are the granular unison)."""
    type: Literal["granular"]
    table: str = Field("basic", description="A built-in table (" + ", ".join(WAVETABLES) + ") or the name of one of the patch's own wavetables.")
    sample: Optional[str] = Field(None, pattern=r"^[0-9a-f]{32}$", description="Read grains from this sample in the sample store (import_sample) instead of a table: position then scrubs through the sample (0 = start, 1 = end).")
    source: Optional[GrainSource] = Field(None, description="Read grains from another patch, recorded when the patch loads (granulate any preset), instead of a table.")
    sample_root: float = Field(60.0, ge=-24, le=151, description="With sample or live_input: the note at which grains play the audio at its own speed and pitch.")
    live_input: bool = Field(False, description="Read grains from the plugin's Sidechain input (route any track to it) instead of a table: the plugin keeps the last input_seconds of it, and position is how far back grains read (0 = what just came in, 1 = the oldest).")
    input_seconds: float = Field(4.0, ge=0.5, le=10, description="With live_input: how much input the plugin keeps.")
    input_preview: Optional[str] = Field(None, pattern=r"^[0-9a-f]{32}$", description="With live_input: a sample from the store that offline renders (render, render_batch) feed in as the input, starting at the first note. The plugin ignores it and listens to its Sidechain input.")
    freeze: float = Field(0.0, ge=0, le=1, description="With live_input: at 0.5 and above the input stops recording, and the grains keep reading what it holds. Route a macro or mod_wheel to oscN.freeze to play it from a knob.")
    position: float = Field(0.0, ge=0, le=1, description="Table position the grains read (with sample: where in the sample, 0..1). Modulatable.")
    density_hz: float = Field(20.0, ge=0.5, le=1000, description="Grains per second. Modulatable (oscN.density, octaves).")
    grain_ms: float = Field(80.0, ge=2, le=1000, description="Grain length. Modulatable (oscN.grain, octaves).")
    jitter: float = Field(0.5, ge=0, le=1, description="Timing randomness: 0 = a regular stream (at audio rates a buzz at density_hz), 1 = scattered.")
    pitch_spread: float = Field(0.0, ge=0, le=24, description="Random pitch per grain, +- semitones.")
    pitch_snap: Literal["none", "semitone", "octave", "fifth"] = Field("none", description="Snap each grain's random pitch: octave/fifth = a shimmer of consonant grains.")
    position_spread: float = Field(0.1, ge=0, le=1, description="Random table position per grain, +-.")
    pan_spread: float = Field(0.5, ge=0, le=1, description="Random stereo position per grain, +-.")
    shape: float = Field(0.0, ge=0, le=1, description="Grain envelope: 0 = smooth (Hann), 1 = percussive (sharp attack, long fade).")


MAX_ZONES = 2048
MAX_LAYERS = 4
"""A note plays at most this many zones of one sampler at once (the first that match, in list order)."""


class SampleZone(Strict):
    """One sample mapped to a key and velocity range (an SFZ region). Positions are in frames of the sample file."""
    sample: str = Field(..., pattern=r"^[0-9a-f]{32}$", description="The sample's id in the sample store (from import_sample / import_sfz).")
    root: float = Field(60.0, ge=-24, le=151, description="The MIDI note the sample sounds at when played back unchanged.")
    lo_key: int = Field(0, ge=0, le=127)
    hi_key: int = Field(127, ge=0, le=127)
    lo_vel: float = Field(0.0, ge=0, le=1)
    hi_vel: float = Field(1.0, ge=0, le=1)
    tune_cents: float = Field(0.0, ge=-4800, le=4800)
    gain_db: float = Field(0.0, ge=-96, le=24)
    pan: float = Field(0.0, ge=-1, le=1)
    keytrack: float = Field(1.0, ge=0, le=2, description="1 = the pitch follows the keys; 0 = every key plays the sample at its own pitch (drums).")
    offset: int = Field(0, ge=0, description="Start this many frames into the sample.")
    loop: Literal["none", "forward", "sustain"] = Field("none", description="none = play once to the end; forward = loop loop_start..loop_end for as long as the voice sounds; sustain = loop while the key is held, then play on to the end.")
    loop_start: int = Field(0, ge=0)
    loop_end: int = Field(0, ge=0, description="First frame after the loop.")
    rand_lo: float = Field(0.0, ge=0, le=1, description="Random variations: the zone plays when the note's random number (0..1) is in [rand_lo, rand_hi).")
    rand_hi: float = Field(1.0, ge=0, le=1)
    seq_length: int = Field(1, ge=1, le=64, description="Round robin: notes cycle through seq_length steps; this zone plays on step seq_position.")
    seq_position: int = Field(1, ge=1, le=64)
    trigger: Literal["attack", "release"] = Field("attack", description="attack = plays at key-down; release = plays at key-up (a piano's damper and key noise), once to its end, outside the voice's filters and envelopes, at its velocity range's note-on velocity.")
    rt_decay: float = Field(0.0, ge=0, le=200, description="Release zones: dB quieter per second the key was held (a damper's noise fades as the string dies).")

    @model_validator(mode="after")
    def _ranges(self):
        if self.lo_key > self.hi_key or self.lo_vel > self.hi_vel or self.rand_lo > self.rand_hi:
            raise ValueError("zone: lo_key/lo_vel/rand_lo must not exceed hi_key/hi_vel/rand_hi")
        if self.loop != "none" and self.loop_end <= self.loop_start:
            raise ValueError("zone: a looping zone needs loop_end > loop_start")
        if self.seq_position > self.seq_length:
            raise ValueError("zone: seq_position must be within seq_length")
        return self


class SampleSource(Strict):
    """Where a sampler instrument's pack comes from, so other computers can rebuild it (fetch_samples): the
    publisher's own download, the .sfz inside it, and the import settings. Nothing is re-hosted."""
    url: str = Field(..., pattern=r"^https?://", max_length=2048, description="A direct download of the pack (zip or tar archive) from its original publisher.")
    sfz: str = Field(..., min_length=1, max_length=512, description="The instrument's .sfz inside the download: its path, or the end of it (e.g. 'sfz_daw/Piano.sfz').")
    max_layers: Optional[int] = Field(4, ge=1, le=127, description="As import_sfz (null = every layer).")
    max_seconds: Optional[float] = Field(None, gt=0, le=600)
    lowest_key: int = Field(0, ge=0, le=127)
    highest_key: int = Field(127, ge=0, le=127)
    cc: Optional[dict[str, float]] = Field(None, description="As import_sfz's controllers: SFZ option switches set at import, e.g. {\"20\": 127}.")
    pack: str = Field("", max_length=200, description="The pack's name and publisher, for people reading the preset.")
    license: str = Field("", max_length=200, description="The pack's license, as its publisher states it.")


class SamplerOsc(OscBase):
    """Sampler: plays recorded samples, mapped to keys and velocities (zones), through the filters, envelopes and
    modulation like any oscillator. Samples live in the sample store (import_sample, import_sfz)."""
    type: Literal["sampler"]
    instrument: Optional[str] = Field(None, pattern=r"^[0-9a-f]{32}$", description="An imported instrument's zone map in the sample store (from import_sfz). Give this or zones.")
    zones: Optional[list[SampleZone]] = Field(None, min_length=1, max_length=MAX_ZONES, description="Zones listed here (a few hand-mapped samples). Give this or instrument.")
    source: Optional[SampleSource] = Field(None, description="With instrument: where its pack comes from (import_sfz suggests it; add the pack's download URL), so the preset works on other computers (fetch_samples) and can be shared.")

    @model_validator(mode="after")
    def _sampler(self):
        if (self.instrument is None) == (self.zones is None):
            raise ValueError("sampler: give either instrument (an imported zone map) or zones")
        if self.source is not None and self.instrument is None:
            raise ValueError("sampler: source goes with instrument (an imported SFZ pack)")
        if self.unison.voices != 1:
            raise ValueError("sampler: unison must stay 1 (layer zones instead)")
        if self.fm_from or self.ring_with or self.sync_to:
            raise ValueError("sampler: fm_from, ring_with and sync_to aren't available on samplers")
        return self


class NoiseOsc(Strict):
    type: Literal["noise"]
    color: Literal["white", "pink", "brown"] = "white"
    level_db: float = Field(-18.0, ge=-60, le=6)
    pan: float = Field(0.0, ge=-1, le=1)
    stereo: bool = Field(True, description="Independent noise per channel (wide) vs. mono.")
    amp_env: Optional[Envelope] = Field(None, description="Own envelope for this oscillator's level (on top of envelopes.amp).")


Oscillator = Annotated[Union[VAOsc, WavetableOsc, FMOsc, PhysicalOsc, GranularOsc, SamplerOsc, NoiseOsc],
                       Field(discriminator="type")]


# --------------------------------------------------------------------------- filter / env / lfo

class Filter(Strict):
    type: Literal["lowpass", "highpass", "bandpass", "notch", "ladder", "comb", "formant"] = "lowpass"
    slope_db: Literal[12, 24] = Field(24, description="lowpass/highpass/bandpass/notch only (the ladder is always 24).")
    cutoff_hz: float = Field(2000.0, ge=20, le=20000, description="Modulatable (mod amount in octaves).")
    resonance: float = Field(0.1, ge=0, le=1, description="0 = none, 0.7 = pronounced peak, 1 = near self-oscillation.")
    drive_db: float = Field(0.0, ge=0, le=36, description="Pre-filter tanh saturation.")
    key_track: float = Field(0.0, ge=0, le=1, description="1 = cutoff follows the played note fully (relative to C4).")
    vowel: float = Field(0.0, ge=0, le=1, description="formant only: A (0) -> E -> I -> O -> U (1). Modulatable (filterN.vowel).")
    fm_from: Optional[int] = Field(None, ge=1, le=4, description="ladder/comb only: this oscillator (number) moves the cutoff at audio rate (filter FM).")
    fm_amount: float = Field(1.0, ge=0, le=8, description="Filter FM depth in octaves at full oscillator swing. Modulatable (filterN.fm).")


class Envelopes(Strict):
    amp: Envelope = Field(default_factory=Envelope, description="Hard-wired to the output level of each note.")
    env1: Optional[Envelope] = Field(None, description="Free modulation envelope (source 'env1').")
    env2: Optional[Envelope] = Field(None, description="Free modulation envelope (source 'env2').")


class LFO(Strict):
    shape: Literal["sine", "triangle", "saw", "square", "sample_hold", "smooth_random"] = "sine"
    rate_hz: float = Field(1.0, ge=0.01, le=50)
    phase: float = Field(0.0, ge=0, le=1, description="Start phase (ignored for random shapes).")
    fade_in_s: float = Field(0.0, ge=0, le=20, description="Depth ramps from 0 to full over this time after note start.")
    retrigger: bool = Field(False, description="true = restarts per note; false = one free-running LFO shared by all notes.")
    sync: Optional[str] = Field(None, pattern=SYNC_PATTERN, description="Overrides rate_hz with one cycle per note length at the song tempo. " + SYNC_HELP)


# --------------------------------------------------------------------------- modulation

class Macro(Strict):
    name: str = Field(..., min_length=1, max_length=16, description="Knob label in the plugin, e.g. 'Brightness', 'Space'.")
    value: float = Field(0.5, ge=0, le=1, description="Knob position when the preset loads (and in offline renders).")


ENV_NAMES = ("amp_env", "env1", "env2")
ENV_TIME_PARAMS = ("attack", "decay", "release")
MOD_SOURCES_STATIC = ("amp_env", "env1", "env2", "velocity", "key", "note_random", "note_random2", "note_random3", "mod_wheel", "aftertouch", "slide",
                      "release_velocity")
GLOBAL_CONTROLLERS = ("mod_wheel", "aftertouch", "slide")

# target -> (unit description, kind)
TARGET_UNITS = {
    "pitch": "semitones (all oscillators)",
    "oscN.pitch": "semitones",
    "oscN.level": "dB",
    "oscN.pan": "pan units (-1..1)",
    "oscN.pulse_width": "pulse width (0..1), va pulse only",
    "oscN.position": "table position (0..1), wavetable and granular; pluck/strike position, physical",
    "oscN.brightness": "physical: brightness units (0..1)",
    "oscN.decay": "physical: ring time octaves (+1 = twice as long)",
    "oscN.density": "granular: grains per second, octaves (+1 = twice as many)",
    "oscN.grain": "granular: grain length, octaves (+1 = twice as long)",
    "oscN.freeze": "granular live_input: freeze units (0..1; frozen at 0.5 and above); macros and mod_wheel only",
    "oscN.stiffness": "physical string: stiffness units (0..1), read at key-down (key -> stiffness = a stretch that grows up the keyboard faster or slower than the built-in curve)",
    "oscN.hardness": "physical: hardness units (0..1): pluck/strike/bow read it at key-down (velocity = a harder hammer); friction: bow pressure; tubes: breath pressure",
    "oscN.index": "FM index, fm only",
    "oscN.feedback": "FM feedback (0..1), fm only",
    "oscN.fm": "cross-FM depth (radians), needs fm_from",
    "oscN.ring": "ring-mod amount (0..1), needs ring_with",
    "oscN.detune": "unison detune cents (added to unison.detune_cents); hammered physical strings: cents added to string_detune_cents, read at key-down",
    "filterN.cutoff": "octaves",
    "filterN.resonance": "resonance units (0..1)",
    "filterN.drive": "dB (added to drive_db)",
    "filterN.vowel": "vowel position (0..1), formant only",
    "filterN.fm": "filter-FM depth (octaves), needs fm_from",
    "filter_mix": "filter2's share (0..1), filter_routing parallel only",
    "amp_env.attack": "time octaves (+1 = twice as long), read at key-down; also .decay, .release and env1.*, env2.*",
    "lfoN.rate": "octaves (+1 = twice as fast)",
    "amp.level": "dB",
    "amp.pan": "pan units (-1..1)",
    "fxN.mix": "mix units (0..1), any effect; macros or free LFOs",
    "fxN.drive": "dB, distortion only; macros or free LFOs",
    "fxN.output": "dB, distortion output level (compensate drive); macros or free LFOs",
    "fxN.feedback": "feedback units (0..0.95), delay only; macros or free LFOs",
    "fxN.decay": "seconds, reverb only; macros or free LFOs",
    "fxN.shimmer": "shimmer amount (0..1), reverb only; macros or free LFOs",
    "fxN.width": "stereo width (0..2), widener only; macros or free LFOs",
    "fxN.threshold": "dB, compressor only; macros or free LFOs",
}

# fx target param -> (effect field, effect types that have it, lowest, highest)
FX_TARGETS = {
    "mix": ("mix", {t: (0.0, 1.0) for t in ("distortion", "chorus", "delay", "reverb", "phaser", "flanger", "compressor")}),
    "drive": ("drive_db", {"distortion": (0.0, 48.0)}),
    "output": ("output_db", {"distortion": (-24.0, 12.0)}),
    "feedback": ("feedback", {"delay": (0.0, 0.95), "phaser": (-0.9, 0.9), "flanger": (-0.95, 0.95)}),
    "decay": ("decay_s", {"reverb": (0.2, 30.0)}),
    "shimmer": ("shimmer", {"reverb": (0.0, 1.0)}),
    "width": ("width", {"widener": (0.0, 2.0)}),
    "threshold": ("threshold_db", {"compressor": (-60.0, 0.0)}),
}


class Mod(Strict):
    source: str = Field(..., description="lfo1..lfo4, macro1..macro4, amp_env, env1, env2, velocity, key, note_random (and note_random2, note_random3: drawn independently, for parameters that vary separately), mod_wheel, aftertouch (pressure: per note with MPE or poly aftertouch), slide (MPE's forward/back finger slide, CC74), release_velocity (how fast the key came up: -1 slow .. +1 fast, 0 while held)")
    target: str = Field(..., description="e.g. filter1.cutoff, osc2.position, pitch, amp.level")
    amount: float = Field(..., ge=-96, le=96, description="In the target's mod unit (see TARGET_UNITS).")
    quantize: bool = Field(False, description="Round this route's contribution to whole target units (e.g. pitch steps in semitones).")
    via: Optional[str] = Field(None, description="Optional second source that scales this route: amount x source x via "
                               "(e.g. lfo1 -> pitch via mod_wheel = vibrato depth on the wheel).")
    curve: Optional[list[tuple[float, float]]] = Field(
        None, description="Reshape the source first: [[x, y], ...] (2-8 points, x increasing), straight lines between "
                          "them and flat beyond the ends; then amount x y. On key, x is octaves from C4: "
                          "[[-4, 0.5], [-1.5, 0], [3, 1]] = less in the middle of the keyboard, more at both ends. On "
                          "velocity, a velocity curve. Not on effect targets or release_velocity.")

    def headroom_scale(self) -> float:
        """Largest |via| (key spans about +-5 octaves from C4), times the curve's largest |y|: pitch headroom for
        wavetables."""
        v = 1.0 if self.via is None else 6.0 if self.via == "key" else 1.0
        return v * max(abs(y) for _, y in self.curve) if self.curve else v

    @field_validator("curve")
    @classmethod
    def _curve_points(cls, c):
        if c is not None:
            if not 2 <= len(c) <= 8:
                raise ValueError("a curve has 2 to 8 points")
            if any(b[0] <= a[0] for a, b in zip(c, c[1:])):
                raise ValueError("curve points need increasing x")
        return c


# --------------------------------------------------------------------------- effects

class EQ(Strict):
    type: Literal["eq"]
    low_cut_hz: float = Field(20.0, ge=20, le=2000)
    high_cut_hz: float = Field(20000.0, ge=200, le=20000)
    low_shelf_db: float = Field(0.0, ge=-18, le=18, description="Shelf at 200 Hz.")
    high_shelf_db: float = Field(0.0, ge=-18, le=18, description="Shelf at 5 kHz.")


class Distortion(Strict):
    type: Literal["distortion"]
    mode: Literal["soft", "hard", "fold", "bitcrush"] = "soft"
    drive_db: float = Field(12.0, ge=0, le=48)
    bits: int = Field(8, ge=2, le=16, description="Only for bitcrush.")
    mix: float = Field(1.0, ge=0, le=1)
    output_db: float = Field(0.0, ge=-24, le=12)


class Chorus(Strict):
    type: Literal["chorus"]
    rate_hz: float = Field(0.4, ge=0.01, le=10)
    depth_ms: float = Field(3.0, ge=0.1, le=20)
    delay_ms: float = Field(12.0, ge=1, le=40)
    voices: int = Field(2, ge=1, le=4)
    mix: float = Field(0.4, ge=0, le=1)


class Delay(Strict):
    type: Literal["delay"]
    time_s: float = Field(0.375, ge=0.005, le=2.0)
    sync: Optional[str] = Field(None, pattern=SYNC_PATTERN, description="Overrides time_s with a note length at the song tempo. " + SYNC_HELP)
    feedback: float = Field(0.4, ge=0, le=0.95)
    ping_pong: bool = True
    tone_hz: float = Field(5000.0, ge=200, le=20000, description="Lowpass in the feedback loop (darker repeats).")
    mix: float = Field(0.3, ge=0, le=1)


class Reverb(Strict):
    type: Literal["reverb"]
    decay_s: float = Field(3.0, ge=0.2, le=30, description="RT60.")
    size: float = Field(0.7, ge=0, le=1)
    predelay_ms: float = Field(20.0, ge=0, le=250)
    damping_hz: float = Field(6000.0, ge=500, le=20000, description="High frequencies above this decay faster.")
    width: float = Field(1.0, ge=0, le=1)
    mix: float = Field(0.3, ge=0, le=1)
    shimmer: float = Field(0.0, ge=0, le=1, description="Pitch-shifted feedback: the tail climbs by shimmer_semitones each time round (0 = a plain reverb, 0.5 = a clear halo, 1 = a rising wash).")
    shimmer_semitones: float = Field(12.0, ge=-24, le=24, description="The shimmer's shift: 12 = an octave up (classic), 7 = a fifth, 19 = an octave and a fifth, -12 = down.")


class Phaser(Strict):
    """Swept all-pass notches: a moving, hollow whoosh. Stereo (the right channel sweeps a quarter cycle later)."""
    type: Literal["phaser"]
    rate_hz: float = Field(0.3, ge=0.01, le=10)
    sync: Optional[str] = Field(None, pattern=SYNC_PATTERN, description="Overrides rate_hz: one sweep per note length. " + SYNC_HELP)
    stages: Literal[2, 4, 6, 8, 12] = Field(6, description="All-pass stages: half as many notches. More = deeper, more vocal.")
    center_hz: float = Field(700.0, ge=100, le=4000, description="Middle of the sweep.")
    depth: float = Field(0.7, ge=0, le=1, description="Sweep width: 1 = +-2 octaves around center_hz.")
    feedback: float = Field(0.4, ge=-0.9, le=0.9, description="Sharper, ringing notches (negative = different notch spacing).")
    mix: float = Field(0.5, ge=0, le=1, description="1 = deepest notches.")


class Flanger(Strict):
    """A short swept delay with feedback: the jet-plane comb."""
    type: Literal["flanger"]
    rate_hz: float = Field(0.2, ge=0.01, le=10)
    sync: Optional[str] = Field(None, pattern=SYNC_PATTERN, description="Overrides rate_hz: one sweep per note length. " + SYNC_HELP)
    delay_ms: float = Field(2.0, ge=0.5, le=10)
    depth_ms: float = Field(1.5, ge=0, le=10)
    feedback: float = Field(0.5, ge=-0.95, le=0.95, description="Resonance of the comb; negative = hollower.")
    mix: float = Field(0.5, ge=0, le=1, description="1 = deepest comb.")


class Compressor(Strict):
    """Evens out the level (stereo-linked). As the last effect with mode 'limiter' it catches peaks."""
    type: Literal["compressor"]
    mode: Literal["compressor", "limiter"] = Field("compressor", description="limiter: infinite ratio (nothing passes threshold for long).")
    threshold_db: float = Field(-18.0, ge=-60, le=0)
    ratio: float = Field(4.0, ge=1, le=20)
    attack_ms: float = Field(10.0, ge=0.1, le=200, description="Slow attack (20-50 ms) lets the transient through: punch.")
    release_ms: float = Field(150.0, ge=5, le=2000)
    knee_db: float = Field(6.0, ge=0, le=24)
    makeup_db: float = Field(0.0, ge=-12, le=24, description="Gain after compression (compression makes it quieter).")
    mix: float = Field(1.0, ge=0, le=1, description="< 1 = parallel compression: keeps the transients.")
    sidechain: bool = Field(False, description="Key it from the plugin's sidechain input instead of the synth's own sound: route a kick track there in the DAW and the synth ducks on every hit (pumping). Offline renders: controllers.sidechain_kick plays a ghost kick into it.")


class Widener(Strict):
    """Mid/side width. Keep bass centered with mono_below_hz."""
    type: Literal["widener"]
    width: float = Field(1.5, ge=0, le=2, description="0 = mono, 1 = unchanged, 2 = very wide.")
    mono_below_hz: float = Field(0.0, ge=0, le=500, description="Side signal below this is removed (0 = off; 120-200 keeps bass mono).")


Effect = Annotated[Union[EQ, Distortion, Chorus, Delay, Reverb, Phaser, Flanger, Compressor, Widener], Field(discriminator="type")]


# --------------------------------------------------------------------------- patch

class Voice(Strict):
    mode: Literal["poly", "mono", "legato"] = Field("poly", description="poly = every note is its own voice. mono = one voice, each note retriggers the envelopes. legato = one voice, overlapping notes do NOT retrigger (slides).")
    glide_s: float = Field(0.0, ge=0, le=5, description="Portamento time (~99% of the way). Needs mode mono or legato.")
    glide_mode: Literal["legato", "always"] = Field("legato", description="legato = glide only into overlapping notes (acid-style slides); always = glide into every note.")
    bend_range: float = Field(2.0, ge=0, le=24, description="Pitch-bend wheel range in semitones (up and down).")
    mpe_bend_range: float = Field(48.0, ge=0, le=96, description="MPE: per-note pitch bend range in semitones (bends on MIDI channels 2-16; the MPE standard is 48).")
    chord: list[int] = Field(default_factory=list, max_length=8,
                             description="Chord memory: semitone offsets every key plays, e.g. [0, 7, 12] (root, fifth, octave). Empty = off.")

    @model_validator(mode="after")
    def _chord_range(self):
        if any(not -36 <= c <= 36 for c in self.chord):
            raise ValueError("voice.chord offsets must be within -36..36 semitones")
        return self


class Tuning(Strict):
    """Microtuning: which pitch each key plays. Give `edo` (equal divisions) or `steps` (any scale, Scala-style)."""
    edo: Optional[int] = Field(None, ge=1, le=72, description="Equal divisions of the period, e.g. 19, 24 (quarter tones), 31.")
    period_cents: float = Field(1200.0, gt=0, le=4800, description="edo only: the interval the divisions fill (1200 = octave; 1901.955 = tritave for Bohlen-Pierce).")
    steps: Optional[list[Union[float, str]]] = Field(
        None, min_length=1, max_length=127,
        description="Scale degrees above the root, rising, in cents (386.31) or as ratios ('5/4'); the LAST entry is the period the scale repeats at (usually 1200 or '2/1'). As in a Scala .scl file.")
    root: Union[int, str] = Field(60, description="The key that plays the root (scale degree 0); MIDI number or name.")
    root_hz: Optional[float] = Field(None, ge=10, le=4000, description="Root frequency (default: the root key's normal pitch, 261.63 Hz for C4).")

    @field_validator("root", mode="before")
    @classmethod
    def _root_midi(cls, v):
        from .notes import to_midi
        k = to_midi(v)
        if not 0 <= k <= 127:
            raise ValueError("tuning.root must be a MIDI key 0..127")
        return k

    @model_validator(mode="after")
    def _one_kind(self):
        if (self.edo is None) == (self.steps is None):
            raise ValueError("tuning needs exactly one of edo or steps")
        if self.steps is not None:
            c = self.degree_cents()
            if any(b <= a for a, b in zip([0.0] + c, c)):
                raise ValueError("tuning.steps must rise above 0 (the last entry is the period, e.g. 1200 or '2/1')")
        return self

    def degree_cents(self) -> list[float]:
        """Cents of degrees 1..n above the root; the last is the period."""
        if self.edo is not None:
            return [self.period_cents * (i + 1) / self.edo for i in range(self.edo)]
        out = []
        for s in self.steps:
            if isinstance(s, str):
                try:
                    p, q = (float(x) for x in s.split("/")) if "/" in s else (float(s), 1.0)
                except ValueError:
                    raise ValueError(f"tuning step {s!r}: use cents (a number) or a ratio like '3/2'") from None
                if p <= 0 or q <= 0:
                    raise ValueError(f"tuning step {s!r} must be a positive ratio")
                out.append(1200.0 * math.log2(p / q))
            else:
                out.append(float(s))
        return out

    def key_pitches(self) -> list[float]:
        """Pitch (fractional MIDI note number) of every key 0..127 (Rust: engine::key_pitches)."""
        deg = self.degree_cents()
        n, period = len(deg), deg[-1]
        rp = float(self.root) if self.root_hz is None else 69.0 + 12.0 * math.log2(self.root_hz / 440.0)
        out = []
        for k in range(128):
            d = k - self.root
            o, i = d // n, d % n
            out.append(rp + (o * period + (deg[i - 1] if i else 0.0)) / 100.0)
        return out


class Origin(Strict):
    """Where a preset came from (set by the plugin when it saves a community preset): lets it spot updates."""
    path: str = Field(..., description="Path in the community repo, e.g. presets/pads/talking-pad.json.")
    sha256: str = Field("", description="Hash of the community version that was saved.")


class Arp(Strict):
    """Arpeggiator: plays the held keys one after another at a tempo-synced rate."""
    mode: Literal["up", "down", "updown", "played", "random", "chord"] = Field(
        "up", description="up/down/updown by pitch; played = in the order the keys went down; random; chord = all held keys together on every step (a rhythmic chord gate).")
    rate: str = Field("1/16", pattern=SYNC_PATTERN, description="Step length. " + SYNC_HELP)
    octaves: int = Field(1, ge=1, le=4, description="Repeat the pattern this many octaves up (chord mode: one octave per step).")
    gate: float = Field(0.5, ge=0.05, le=1, description="Note length as a fraction of a step (1 = legato).")


class Master(Strict):
    level_db: float = Field(-6.0, ge=-48, le=12)
    velocity_sensitivity: float = Field(0.5, ge=0, le=1)
    width: float = Field(1.0, ge=0, le=2, description="Stereo width: 0 = mono, 1 = unchanged, 2 = exaggerated.")


class Patch(Strict):
    schema_: str = Field(SCHEMA_VERSION, alias="schema")
    name: str = "untitled"
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    seed: int = Field(0, description="Seeds all randomness: same patch + same notes = identical audio.")
    oscillators: list[Oscillator] = Field(..., min_length=1, max_length=4)
    filters: list[Filter] = Field(default_factory=list, max_length=2, description="Applied in series (see filter_routing).")
    filter_routing: Literal["series", "parallel"] = Field("series", description="parallel: both filters hear the oscillators; their outputs are blended by filter_mix.")
    filter_mix: float = Field(0.5, ge=0, le=1, description="parallel only: 0 = filter1 alone, 0.5 = both equally, 1 = filter2 alone. Modulatable (filter_mix).")
    voice: Voice = Field(default_factory=Voice)
    origin: Optional[Origin] = Field(None, description="Set by the plugin for saved community presets; leave it out.")
    tuning: Optional[Tuning] = Field(None, description="Microtuning (absent = standard 12-tone equal temperament).")
    arp: Optional[Arp] = Field(None, description="Arpeggiator (absent = off). The first key starts it on the beat of that key.")
    envelopes: Envelopes = Field(default_factory=Envelopes)
    lfos: list[LFO] = Field(default_factory=list, max_length=4)
    macros: list[Macro] = Field(default_factory=list, max_length=4, description="Knobs in the plugin: sources macro1..macro4.")
    modulation: list[Mod] = Field(default_factory=list, max_length=32)
    fx: list[Effect] = Field(default_factory=list, max_length=8, description="Applied in list order.")
    master: Master = Field(default_factory=Master)
    wavetables: list[WaveTable] = Field(default_factory=list, max_length=4, description="The patch's own wavetables (wavetable and granular oscillators use them by name).")

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    def table_spectra(self, name: str):
        """The custom table's spectra (see WaveTable.spectra), or None for a built-in table."""
        for t in self.wavetables:
            if t.name == name:
                return t.spectra()
        return None

    @field_validator("schema_")
    @classmethod
    def _check_schema(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema '{v}', expected '{SCHEMA_VERSION}'")
        return v

    @model_validator(mode="after")
    def _check_mods(self) -> "Patch":
        sources = set(MOD_SOURCES_STATIC) | {f"lfo{i + 1}" for i in range(len(self.lfos))} \
            | {f"macro{i + 1}" for i in range(len(self.macros))}
        errors = []
        if self.voice.glide_s > 0 and self.voice.mode == "poly":
            errors.append("voice.glide_s: glide needs voice.mode 'mono' or 'legato'")
        for fi, f in enumerate(self.filters):
            if f.fm_from is not None:
                where = f"filters.{fi}.fm_from"
                if f.type not in ("ladder", "comb"):
                    errors.append(f"{where}: filter FM works on ladder and comb filters")
                elif f.fm_from > len(self.oscillators):
                    errors.append(f"{where}: there are only {len(self.oscillators)} oscillators")
                elif self.oscillators[f.fm_from - 1].type in ("noise", "sampler"):
                    errors.append(f"{where}: osc{f.fm_from} is noise; use a va, wavetable or fm oscillator")
        names = [t.name for t in self.wavetables]
        if len(set(names)) < len(names):
            errors.append("wavetables: names must be different")
        for oi, osc in enumerate(self.oscillators):
            for fld in ("fm_from", "ring_with", "sync_to"):
                k = getattr(osc, fld, None)
                if k and k <= len(self.oscillators) and self.oscillators[k - 1].type == "sampler":
                    errors.append(f"oscillators.{oi}.{fld}: osc{k} is a sampler; samplers can't drive other oscillators")
            if osc.type in ("wavetable", "granular") and osc.table not in WAVETABLES and osc.table not in names \
                    and not getattr(osc, "sample", None) and not getattr(osc, "live_input", False) \
                    and not getattr(osc, "source", None):
                errors.append(f"oscillators.{oi}.table: '{osc.table}' is neither a built-in table ({', '.join(WAVETABLES)}) "
                              + (f"nor one of the patch's wavetables ({', '.join(names)})" if names else "nor defined in the patch's wavetables"))
            if osc.type == "physical" and (osc.model == "tube") != (osc.exciter in ("reed", "jet", "lips")):
                errors.append(f"oscillators.{oi}.exciter: a tube is blown (reed, jet or lips), and only a tube is")
            if osc.type == "physical" and osc.exciter in ("friction", "hammer") and osc.model != "string":
                errors.append(f"oscillators.{oi}.exciter: {osc.exciter} plays a string (model 'string'); on a modal "
                              f"material use exciter 'bow' or 'strike'")
            if osc.type == "physical" and osc.excitation is not None:
                if osc.exciter not in ("hammer", "friction") and osc.model != "tube":
                    errors.append(f"oscillators.{oi}.excitation: only a hammer's blow, a friction bow's string or a "
                                  f"blown tube is shaped (exciter 'hammer', 'friction', 'reed', 'jet' or 'lips')")
                if osc.exciter == "hammer" and any(e.vel is not None or e.onset for e in osc.excitation):
                    errors.append(f"oscillators.{oi}.excitation: vel and onset are for bows and tubes only")
                layers: dict = {}
                for e in osc.excitation:
                    layers.setdefault(e.vel, []).append(e.key)
                if any(b <= a for ks in layers.values() for a, b in zip(ks, ks[1:])):
                    errors.append(f"oscillators.{oi}.excitation: keys must rise"
                                  + (" (for each vel)" if len(layers) > 1 else ""))
                if len(layers) > 4 or (None in layers and len(layers) > 1):
                    errors.append(f"oscillators.{oi}.excitation: at most 4 different vel, set on every entry or on none")
            if osc.type == "granular":
                if sum(map(bool, (osc.live_input, osc.sample, osc.source))) > 1:
                    errors.append(f"oscillators.{oi}: granular reads one of a sample, a source patch or the live input")
                if osc.source and any(getattr(o, "source", None) and o.type == "granular"
                                      for o in osc.source.patch.oscillators):
                    errors.append(f"oscillators.{oi}.source: the source patch's own granular oscillators can't use a "
                                  f"source (one level only)")
                if not osc.live_input and (osc.input_preview or osc.freeze):
                    errors.append(f"oscillators.{oi}: input_preview and freeze need live_input true")
                if osc.unison.voices > 1:
                    errors.append(f"oscillators.{oi}.unison: granular uses its spreads instead of unison (unison 1)")
                if osc.fixed_hz:
                    errors.append(f"oscillators.{oi}.fixed_hz: granular follows the played note")
                for fld in ("fm_from", "ring_with", "sync_to"):
                    if getattr(osc, fld) is not None:
                        errors.append(f"oscillators.{oi}.{fld}: a grain cloud has no single phase to modulate")
                for k, other in enumerate(self.oscillators):
                    if oi + 1 in (getattr(other, "fm_from", None), getattr(other, "ring_with", None),
                                  getattr(other, "sync_to", None)):
                        errors.append(f"oscillators.{k}: osc{oi + 1} is granular and can't be an fm, ring or sync source")
            if osc.type == "physical" and osc.unison.voices > 1:
                errors.append(f"oscillators.{oi}.unison: a physical oscillator is one resonator (unison 1); layer two "
                              f"oscillators with a few cents apart for a chorused string")
        for oi, osc in enumerate(self.oscillators):
            for field in ("fm_from", "ring_with", "sync_to"):
                k = getattr(osc, field, None)
                if k is None:
                    continue
                where = f"oscillators.{oi}.{field}"
                if not 1 <= k <= oi:
                    errors.append(f"{where}: must name an earlier oscillator (1..{oi})" if oi else
                                  f"{where}: the first oscillator has no earlier oscillator to follow; put the source first")
                elif self.oscillators[k - 1].type == "noise":
                    errors.append(f"{where}: osc{k} is noise; use a va, wavetable or fm oscillator as the source")
                elif field != "ring_with" and osc.type == "physical":
                    errors.append(f"{where}: a physical oscillator has no phase to modulate or sync; ring_with works")
                elif field == "sync_to" and self.oscillators[k - 1].type == "physical":
                    errors.append(f"{where}: osc{k} is physical (no cycle to sync to); use a va, wavetable or fm source")
                elif field == "sync_to" and osc.type == "fm":
                    errors.append(f"{where}: sync works on va and wavetable oscillators")
                elif field == "sync_to" and getattr(self.oscillators[k - 1], "sync_to", None):
                    errors.append(f"{where}: osc{k} is itself synced; sync to an unsynced oscillator")
        for i, m in enumerate(self.modulation):
            where = f"modulation.{i}"
            if m.source not in sources:
                hint = (" (define it in 'lfos' first)" if m.source.startswith("lfo")
                        else " (define it in 'macros' first)" if m.source.startswith("macro") else "")
                errors.append(f"{where}.source: unknown source '{m.source}'{hint}; available: {sorted(sources)}")
            if m.source in ("env1", "env2") and getattr(self.envelopes, m.source) is None:
                errors.append(f"{where}.source: '{m.source}' is used but envelopes.{m.source} is not defined")
            if m.via is not None:
                if m.via not in sources:
                    errors.append(f"{where}.via: unknown source '{m.via}'; available: {sorted(sources)}")
                elif m.via in ("env1", "env2") and getattr(self.envelopes, m.via) is None:
                    errors.append(f"{where}.via: '{m.via}' is used but envelopes.{m.via} is not defined")
                elif m.target.startswith("fx") and not m.via.startswith("macro"):
                    errors.append(f"{where}.via: effect targets can only be scaled by macros")
            err = self._check_target(m.target)
            if err:
                errors.append(f"{where}.target: {err}")
            if m.curve and (m.target.startswith("fx") or m.source == "release_velocity"):
                errors.append(f"{where}.curve: curves work on voice targets, not on effect targets or from "
                              f"release_velocity")
            elif m.target.startswith("fx") and not (m.source.startswith("macro") or self._free_lfo(m.source)):
                errors.append(f"{where}: effects process the sum of all notes, so only macros and free-running LFOs "
                              f"(retrigger false) can modulate '{m.target}'")
            else:
                used = [m.source] + ([m.via] if m.via else [])
                head = m.target.partition(".")[0]
                if "release_velocity" in used and head in ENV_NAMES and \
                        (not m.target.endswith(".release") or m.via):
                    errors.append(f"{where}: release_velocity arrives at key-up, so of an envelope's times it can only "
                                  f"change the release, and without via")
                if head in ENV_NAMES and any(u in ENV_NAMES for u in used):
                    errors.append(f"{where}: envelope times are read at key-down; envelopes can't modulate them")
                if m.target.endswith(".freeze") and not all(u.startswith("macro") or u == "mod_wheel" for u in used):
                    errors.append(f"{where}: the input buffer is shared by all notes, so only macros and mod_wheel "
                                  f"can freeze it")
                if head.startswith("lfo") and head[3:].isdigit():
                    if any(u.startswith("lfo") for u in used):
                        errors.append(f"{where}: LFOs can't modulate LFO rates")
                    else:
                        li = int(head[3:]) - 1
                        if li < len(self.lfos) and not self.lfos[li].retrigger and \
                                not all(u.startswith("macro") or u in GLOBAL_CONTROLLERS for u in used):
                            errors.append(f"{where}: {head} is free-running (shared by all notes), so only macros, "
                                          f"mod_wheel, aftertouch and slide can change its rate (their whole-keyboard "
                                          f"values); set retrigger true for "
                                          f"per-note sources")
        if errors:
            raise ValueError("; ".join(errors))
        return self

    def _free_lfo(self, src: str) -> bool:
        """A free-running LFO (shared by all notes): the only non-macro source effects accept."""
        if not (src.startswith("lfo") and src[3:].isdigit()):
            return False
        i = int(src[3:]) - 1
        return i < len(self.lfos) and not self.lfos[i].retrigger

    def _check_target(self, t: str) -> Optional[str]:
        if t in ("pitch", "amp.level", "amp.pan"):
            return None
        if t == "filter_mix":
            return None if self.filter_routing == "parallel" and len(self.filters) == 2 else \
                "'filter_mix': needs filter_routing 'parallel' and two filters"
        head, _, param = t.partition(".")
        if head in ENV_NAMES:
            if head != "amp_env" and getattr(self.envelopes, head) is None:
                return f"'{t}': envelopes.{head} is not defined"
            if param not in ENV_TIME_PARAMS:
                return f"'{t}': envelopes support {list(ENV_TIME_PARAMS)}"
            return None
        if head.startswith("lfo") and head[3:].isdigit():
            n = int(head[3:])
            if not 1 <= n <= len(self.lfos):
                return f"'{t}': there are only {len(self.lfos)} LFOs"
            if param != "rate":
                return f"'{t}': LFOs support ['rate']"
            return None
        if head.startswith("osc") and head[3:].isdigit():
            n = int(head[3:])
            if not 1 <= n <= len(self.oscillators):
                return f"'{t}': there are only {len(self.oscillators)} oscillators (osc1..osc{len(self.oscillators)})"
            osc = self.oscillators[n - 1]
            allowed = {"level", "pan"}
            if osc.type != "noise":
                allowed |= {"pitch"} if osc.type in ("physical", "sampler") else {"pitch", "detune"}
            if osc.type == "va":
                allowed.add("pulse_width")
            if osc.type == "wavetable":
                allowed.add("position")
            if osc.type == "granular":
                allowed |= {"position", "density", "grain"} | ({"freeze"} if osc.live_input else set())
                allowed.discard("detune")
            if osc.type == "physical":
                allowed |= {"position", "brightness", "decay", "hardness", "stiffness"}
                if osc.exciter == "hammer":
                    allowed.add("detune")  # the key's strings' spread
            if osc.type == "fm":
                allowed |= {"index", "feedback"}
            if getattr(osc, "fm_from", None):
                allowed.add("fm")
            if getattr(osc, "ring_with", None):
                allowed.add("ring")
            if param not in allowed:
                return f"'{t}': {osc.type} oscillator supports {sorted(allowed)}"
            return None
        if head.startswith("filter") and head[6:].isdigit():
            n = int(head[6:])
            if not 1 <= n <= len(self.filters):
                return f"'{t}': there are only {len(self.filters)} filters"
            f = self.filters[n - 1]
            allowed = ["cutoff", "resonance", "drive"] + (["vowel"] if f.type == "formant" else []) \
                + (["fm"] if f.fm_from else [])
            if param not in allowed:
                return f"'{t}': {f.type} filters support {allowed}"
            return None
        if head.startswith("fx") and head[2:].isdigit():
            n = int(head[2:])
            if not 1 <= n <= len(self.fx):
                return f"'{t}': there are only {len(self.fx)} effects"
            kind = self.fx[n - 1].type
            allowed = sorted(k for k, (_, types) in FX_TARGETS.items() if kind in types)
            if param not in allowed:
                return f"'{t}': {kind} supports {allowed}" if allowed else f"'{t}': {kind} has no modulatable parameters"
            return None
        return f"unknown target '{t}'; see TARGET_UNITS: {list(TARGET_UNITS)}"

    def macro_values(self) -> dict[str, float]:
        return {f"macro{i + 1}": m.value for i, m in enumerate(self.macros)}

    def effective_fx(self) -> list:
        """The effects with macro modulation applied (macros hold still in an offline render)."""
        vals = self.macro_values()
        out = []
        for i, e in enumerate(self.fx):
            upd = {}
            for param, (field, types) in FX_TARGETS.items():
                if e.type not in types:
                    continue
                lo, hi = types[e.type]
                d = sum(m.amount * vals[m.source] * (vals[m.via] if m.via else 1.0)
                        for m in self.modulation if m.target == f"fx{i + 1}.{param}" and m.source in vals)
                if d:
                    upd[field] = min(max(getattr(e, field) + d, lo), hi)
            out.append(e.model_copy(update=upd) if upd else e)
        return out


# --------------------------------------------------------------------------- render request

class Controllers(Strict):
    """Performance controls held at fixed positions for an offline render (the plugin follows the real ones)."""
    mod_wheel: float = Field(0.0, ge=0, le=1)
    aftertouch: float = Field(0.0, ge=0, le=1)
    slide: float = Field(0.0, ge=0, le=1, description="MPE slide (CC74) for the whole keyboard.")
    pitch_bend: float = Field(0.0, ge=-1, le=1, description="-1..1 = down/up by voice.bend_range semitones.")
    sidechain_kick: Optional[str] = Field(None, pattern=SYNC_PATTERN, description="A ghost kick into the sidechain input on this grid from the start ('1/4' = four on the floor), for compressors with sidechain: true.")
    kick_audible: bool = Field(True, description="Mix the ghost kick into the render (at -6 dB), to hear the pump in context.")


class Note(Strict):
    note: Union[int, str] = Field(..., description="MIDI number (60 = C4) or name like 'C4', 'F#2', 'Bb3'.")
    start: float = Field(0.0, ge=0, le=60)
    dur: float = Field(1.0, gt=0, le=60, description="Seconds the key is held (release comes after).")
    vel: float = Field(0.8, ge=0, le=1)
    release_vel: float = Field(0.5, ge=0, le=1, description="Key-up velocity (0.5 = normal; 1 = lifted fast). Source release_velocity = (release_vel - 0.5) x 2.")
    pressure: Optional[list[tuple[float, float]]] = Field(
        None, max_length=256, description="MPE: the note's pressure over time, [[seconds from the note's start, 0..1], ...] "
        "(linear between points, held before the first and after the last). Drives the aftertouch source.")
    slide: Optional[list[tuple[float, float]]] = Field(
        None, max_length=256, description="MPE: the note's slide (forward/back on the key) over time, [[s, 0..1], ...].")
    bend: Optional[list[tuple[float, float]]] = Field(
        None, max_length=256, description="MPE: the note's own pitch bend over time, [[s, semitones], ...] (-96..96).")

    @model_validator(mode="after")
    def _curves(self):
        for name, lo, hi in (("pressure", 0, 1), ("slide", 0, 1), ("bend", -96, 96)):
            pts = getattr(self, name)
            if pts is None:
                continue
            if not pts:
                raise ValueError(f"{name}: give at least one [seconds, value] point")
            ts = [t for t, _ in pts]
            if any(not 0 <= t <= 60 for t in ts) or any(b <= a for a, b in zip(ts, ts[1:])):
                raise ValueError(f"{name}: times must be 0..60 s and increasing")
            if any(not lo <= v <= hi for _, v in pts):
                raise ValueError(f"{name}: values must be within {lo}..{hi}")
        return self


GrainSource.model_rebuild()
GranularOsc.model_rebuild()
Patch.model_rebuild()


def format_validation_error(exc: Exception) -> list[str]:
    """Turn a pydantic ValidationError into short 'path: message' lines."""
    from pydantic import ValidationError

    if not isinstance(exc, ValidationError):
        return [str(exc)]
    out = []
    for e in exc.errors():
        loc = ".".join(str(p) for p in e["loc"] if not (isinstance(p, str) and p in ("va", "wavetable", "fm", "physical", "granular", "noise", "eq", "distortion", "chorus", "delay", "reverb", "phaser", "flanger", "compressor", "widener")))
        msg = e["msg"].removeprefix("Value error, ")
        out.append(f"{loc}: {msg}" if loc else msg)
    return out
