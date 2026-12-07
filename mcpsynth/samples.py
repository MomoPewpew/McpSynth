"""The sample store: audio for sampler oscillators, kept as WAV files named by content hash.

Presets refer to a sample by its hash, so they stay small. The folder is ~/.mcpsynth/samples (MCPSYNTH_DATA moves
the data folder; MCPSYNTH_SAMPLE_DIR overrides just this one). The plugin reads the same folder.

Decoding is defined here and mirrored by the Rust engine (rust/core/src/samples.rs), so both play identical values:
PCM 8/16/24/32-bit and float 32/64 WAV, mono or stereo (more channels: the first two), at the rate in the header
(some packs use off-standard rates to tune their samples).
"""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

HASH_LEN = 32
"""Hex digits of sha256 that name a sample."""


def sample_dir() -> Path:
    d = os.environ.get("MCPSYNTH_SAMPLE_DIR")
    if d:
        return Path(d)
    return Path(os.environ.get("MCPSYNTH_DATA", Path.home() / ".mcpsynth")) / "samples"


@dataclass
class Wav:
    data: np.ndarray  # float32, (channels, frames), 1 or 2 channels
    sr: float
    bits: int
    loops: list = field(default_factory=list)  # [(start, end exclusive)] from a 'smpl' chunk


def read_wav_bytes(b: bytes) -> Wav:
    if len(b) < 12 or b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, fmt, data, loops = 12, None, None, []
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == 0xFFFE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            data = body
        elif cid == b"smpl" and len(body) >= 36:
            n = struct.unpack("<I", body[28:32])[0]
            for k in range(n):
                o = 36 + 24 * k
                if o + 24 <= len(body):
                    _, typ, st, en, _, _ = struct.unpack("<IIIIII", body[o:o + 24])
                    loops.append((st, en + 1))
        pos += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError("WAV without fmt or data chunk")
    tag, ch, sr, bits = fmt
    if ch < 1:
        raise ValueError("WAV with no channels")
    bps = bits // 8
    frames = len(data) // (bps * ch)
    raw = np.frombuffer(data[:frames * bps * ch], dtype=np.uint8)
    if tag == 1 and bits == 8:
        x = ((raw.astype(np.float64) - 128.0) / 128.0).astype(np.float32)
    elif tag == 1 and bits == 16:
        x = (raw.view("<i2").astype(np.float64) / 32768.0).astype(np.float32)
    elif tag == 1 and bits == 24:
        t = raw.reshape(-1, 3).astype(np.int32)
        v = t[:, 0] | (t[:, 1] << 8) | (t[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = (v.astype(np.float64) / 8388608.0).astype(np.float32)
    elif tag == 1 and bits == 32:
        x = (raw.view("<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
    elif tag == 3 and bits == 32:
        x = raw.view("<f4").astype(np.float32)
    elif tag == 3 and bits == 64:
        x = raw.view("<f8").astype(np.float32)
    else:
        raise ValueError(f"unsupported WAV encoding (format {tag}, {bits}-bit)")
    x = x.reshape(frames, ch).T[:2]
    return Wav(np.ascontiguousarray(x), float(sr), bits, loops)


def write_wav_bytes(x: np.ndarray, sr: float, bits: int) -> bytes:
    """PCM 16- or 24-bit WAV of x (channels, frames), clipped to -1..1; sr may be fractional-free off-standard."""
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    ch, frames = x.shape
    if bits <= 16:
        bits, v = 16, np.round(x.T * 32767.0).astype("<i2").tobytes()
    else:
        bits = 24
        q = np.round(x.T * 8388607.0).astype(np.int32).reshape(-1)
        v = np.stack([q & 255, (q >> 8) & 255, (q >> 16) & 255], axis=1).astype(np.uint8).tobytes()
    bps = bits // 8
    fmt = struct.pack("<HHIIHH", 1, ch, int(round(sr)), int(round(sr)) * ch * bps, ch * bps, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(v)) + v
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _decode_any(path: Path) -> Wav:
    """WAV directly; other formats (FLAC, OGG, AIFF) through the optional soundfile package."""
    b = path.read_bytes()
    if b[:4] == b"RIFF":
        return read_wav_bytes(b)
    try:
        import soundfile  # noqa: PLC0415
    except ImportError:
        raise ValueError(f"{path.name}: only WAV is built in; to import {path.suffix or 'this format'} files, "
                         f"install the soundfile package into McpSynth's Python environment "
                         f"(pip install soundfile)") from None
    info = soundfile.info(str(path))
    x, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
    bits = 16 if "16" in info.subtype or "08" in info.subtype else 24
    return Wav(np.ascontiguousarray(x.T[:2]), float(sr), bits, [])


def _store_bytes(b: bytes) -> str:
    h = hashlib.sha256(b).hexdigest()[:HASH_LEN]
    d = sample_dir()
    dst = d / f"{h}.wav"
    if not dst.exists():
        d.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".part")
        with os.fdopen(fd, "wb") as f:
            f.write(b)
        os.replace(tmp, dst)
    return h


def import_file(path, max_seconds: float | None = None, fade_s: float = 0.5) -> tuple[str, Wav]:
    """Copy an audio file into the store. WAVs that need no change are stored byte for byte; others (other
    formats, or trimmed to max_seconds with a fade-out) are written as 16/24-bit PCM WAV at the original rate.
    Returns (hash, decoded audio)."""
    path = Path(path)
    w = _decode_any(path)
    raw = path.read_bytes()
    keep = raw[:4] == b"RIFF" and w.data.shape[0] <= 2 and _channels(raw) <= 2
    if max_seconds is not None and w.data.shape[1] > int(max_seconds * w.sr):
        n = int(max_seconds * w.sr)
        f = min(int(fade_s * w.sr), n)
        x = w.data[:, :n].astype(np.float64)
        if f > 0:
            x[:, n - f:] *= np.cos(np.linspace(0, np.pi / 2, f)) ** 2
        b = write_wav_bytes(x, w.sr, w.bits)
    elif keep:
        b = raw
    else:
        b = write_wav_bytes(w.data, w.sr, w.bits)
    h = _store_bytes(b)
    return h, (read_wav_bytes(b) if b is not raw else w)


def _channels(raw: bytes) -> int:
    i = raw.find(b"fmt ")
    return struct.unpack("<H", raw[i + 10:i + 12])[0] if i >= 0 else 0


def exists(h: str) -> bool:
    return (sample_dir() / f"{h}.wav").is_file()


@lru_cache(maxsize=4096)
def _load(h: str, d: str) -> Wav:
    p = Path(d) / f"{h}.wav"
    if not p.is_file():
        raise ValueError(f"sample {h} is not in the sample store ({d}); import it with import_sample or import_sfz")
    w = read_wav_bytes(p.read_bytes())
    w.data.setflags(write=False)
    return w


def load(h: str) -> Wav:
    return _load(h, str(sample_dir()))


def estimate_root(w: Wav) -> float | None:
    """A rough guess at the sample's pitch as a MIDI note (fractional), by harmonic product spectrum over its first
    half second after the attack; None when it has no clear pitch (drums, noise). Very low or very inharmonic
    notes (a piano's bottom octave) can come out a harmonic off: file names usually say the note."""
    x = w.data.mean(axis=0).astype(np.float64)
    a = int(np.argmax(np.abs(x) > 0.1 * (np.abs(x).max() + 1e-12)))
    seg = x[a + int(0.03 * w.sr):a + int(0.53 * w.sr)]
    if len(seg) < int(0.1 * w.sr):
        return None
    nfft = 1 << 18
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), nfft))
    fr = np.fft.rfftfreq(nfft, 1 / w.sr)
    lo, hi = np.searchsorted(fr, 25.0), np.searchsorted(fr, 4200.0)
    hps = np.log(sp[lo:hi] + 1e-12).copy()
    for h in (2, 3, 4):
        idx = np.arange(lo, hi) * h
        hps += np.log(np.where(idx < len(sp), sp[np.minimum(idx, len(sp) - 1)], 1e-12) + 1e-12)
    k = lo + int(np.argmax(hps))
    # a subharmonic with almost nothing at it: the pitch is an octave up
    band = lambda c: sp[max(c - 3, 0):c + 4].max()  # noqa: E731
    while 2 * k < hi and band(k) < 0.1 * band(2 * k):
        k = 2 * k - 3 + int(np.argmax(sp[2 * k - 3:2 * k + 4]))
    peak = sp[k]
    if peak < 8 * np.median(sp[lo:hi]):
        return None
    # parabolic refinement on the magnitude peak
    y0, y1, y2 = np.log(sp[k - 1:k + 2] + 1e-12)
    dk = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if y0 - 2 * y1 + y2 != 0 else 0.0
    f0 = (k + dk) * w.sr / nfft
    return round(float(69 + 12 * np.log2(f0 / 440.0)), 2)


def store_zones(zones: list[dict]) -> str:
    """Store an instrument's zone map (JSON, content-hashed like the samples); returns its id."""
    import json
    b = json.dumps(zones, separators=(",", ":"), sort_keys=True).encode()
    h = hashlib.sha256(b).hexdigest()[:HASH_LEN]
    d = sample_dir()
    dst = d / f"{h}.json"
    if not dst.exists():
        d.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".part")
        with os.fdopen(fd, "wb") as f:
            f.write(b)
        os.replace(tmp, dst)
    return h


@lru_cache(maxsize=256)
def _load_zones(h: str, d: str) -> tuple:
    import json
    from .schema import SampleZone
    p = Path(d) / f"{h}.json"
    if not p.is_file():
        raise ValueError(f"instrument {h} is not in the sample store ({d}); import it with import_sfz, or "
                         f"fetch_samples if the patch's sampler has a source")
    return tuple(SampleZone.model_validate(z) for z in json.loads(p.read_text()))


def load_zones(h: str) -> tuple:
    return _load_zones(h, str(sample_dir()))


def store_size_bytes() -> int:
    d = sample_dir()
    return sum(f.stat().st_size for f in d.glob("*.wav")) if d.is_dir() else 0


__all__ = ["sample_dir", "read_wav_bytes", "write_wav_bytes", "import_file", "load", "exists", "HASH_LEN"]
