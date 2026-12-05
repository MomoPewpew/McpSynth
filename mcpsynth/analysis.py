"""Audio analysis: numbers plus plain-language descriptors the agent can reason with.

None of this replaces listening. It is good at catching outright failures
(silence, clipping, harshness, mud, mono collapse) and at describing coarse
shape (attack, brightness, movement, width, tail).
"""
from __future__ import annotations

import numpy as np
from scipy import signal

BANDS = [("sub", 20, 60), ("bass", 60, 250), ("low_mid", 250, 1000),
         ("mid", 1000, 4000), ("presence", 4000, 8000), ("air", 8000, 20000)]


def _db(x, floor=-120.0):
    return float(max(floor, 20 * np.log10(max(float(x), 1e-12))))


def _k_weight(x, sr):
    def biquad(kind, G, f0, Q):
        A = 10 ** (G / 40)
        w0 = 2 * np.pi * f0 / sr
        c, alpha = np.cos(w0), np.sin(w0) / (2 * Q)
        if kind == "shelf":
            sa = 2 * np.sqrt(A) * alpha
            b = [A * ((A + 1) + (A - 1) * c + sa), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sa)]
            a = [(A + 1) - (A - 1) * c + sa, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sa]
        else:
            b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
            a = [1 + alpha, -2 * c, 1 - alpha]
        return np.array(b) / a[0], np.array(a) / a[0]

    b1, a1 = biquad("shelf", 3.999843853973347, 1681.974450955533, 0.7071752369554196)
    b2, a2 = biquad("hp", 0, 38.13547087602444, 0.5003270373238773)
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=-1), axis=-1)


def loudness_lufs(x: np.ndarray, sr: int) -> float:
    """BS.1770 integrated loudness (gated)."""
    y = _k_weight(x, sr)
    blk, hop = int(0.4 * sr), int(0.1 * sr)
    if y.shape[-1] < blk:
        y = np.pad(y, ((0, 0), (0, blk - y.shape[-1])))
    z = np.array([np.mean(y[:, i:i + blk] ** 2, axis=-1).sum() for i in range(0, y.shape[-1] - blk + 1, hop)])
    lk = -0.691 + 10 * np.log10(z + 1e-20)
    z = z[lk > -70]
    if len(z) == 0:
        return -120.0
    rel = -0.691 + 10 * np.log10(z.mean()) - 10
    z2 = z[-0.691 + 10 * np.log10(z) > rel]
    return float(-0.691 + 10 * np.log10(z2.mean()))


def _inband_flatness(f: np.ndarray, P: np.ndarray, w: np.ndarray) -> float:
    """Spectral flatness measured only inside each frame's occupied band (5-95% of its energy, widened by
    a factor 1.5 each side so a lone sine isn't 'flat'). Full-band flatness calls band-passed noise tonal
    because the empty spectrum outside the band dominates."""
    cum = np.cumsum(P, axis=0)
    cum /= cum[-1:] + 1e-30
    lo = f[np.argmax(cum >= 0.05, axis=0)] / 1.5
    hi = f[np.argmax(cum >= 0.95, axis=0)] * 1.5
    mask = (f[:, None] >= np.maximum(lo, f[1])) & (f[:, None] <= hi)
    logp = np.where(mask, np.log(P + 1e-20), 0.0)
    cnt = np.maximum(mask.sum(0), 1)
    geo = np.exp(logp.sum(0) / cnt)
    ari = np.where(mask, P, 0.0).sum(0) / cnt
    return float(((geo / (ari + 1e-20)) * w).sum())


def _frame_periodicity(mono: np.ndarray, sr: int) -> float:
    """Median normalized autocorrelation peak over 40 ms frames within 30 dB of the loudest frame.
    ~1 = waveform repeats (pitched, even if dynamic), low = noise."""
    n = int(0.04 * sr)
    hop = n // 2
    lo, hi = int(sr / 2000), int(sr / 25)
    starts = range(0, max(len(mono) - n, 1), hop)
    e = np.array([np.sum(mono[i:i + n] ** 2) for i in starts])
    win = np.hanning(n)
    vals = []
    for i, ei in zip(starts, e):
        if ei <= e.max() * 1e-3:
            continue
        fr = mono[i:i + n]
        if len(fr) < n:
            continue
        fr = (fr - fr.mean()) * win
        ac = signal.correlate(fr, fr, mode="full", method="fft")[n - 1:]
        vals.append(float(np.max(ac[lo:hi]) / (ac[0] + 1e-20)))
    return float(np.median(vals)) if vals else 0.0


def analyze(audio: np.ndarray, sr: int, notes: list | None = None) -> dict:
    """audio: (2, N) float. notes: list of Note (for attack / held-section / tail measures)."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x])
    mono = x.mean(0)
    n = x.shape[-1]
    peak = float(np.max(np.abs(x))) if n else 0.0
    res: dict = {"duration_s": round(n / sr, 3)}
    warnings: list[str] = []

    res["peak_dbfs"] = round(_db(peak), 1)
    res["loudness_lufs"] = round(loudness_lufs(x, sr), 1)
    clipped = int(np.sum(np.abs(x) >= 1.0))
    res["clipped_samples"] = clipped
    if peak < 1e-5:
        res["warnings"] = ["SILENT: output is effectively silent"]
        return res
    if clipped:
        warnings.append(f"CLIPPING: {clipped} samples at or above 0 dBFS; lower master.level_db by at least {res['peak_dbfs']:.1f} dB")
    dc = float(np.abs(mono.mean()))
    if dc > 0.01:
        warnings.append(f"DC offset {dc:.3f}")

    # loudness hint toward a comfortable preview level (-16 LUFS)
    # never suggest a gain that would push peaks above -1 dBFS (short percussive hits measure quiet but peak high)
    res["level_hint_db"] = round(min(-16 - res["loudness_lufs"], -1 - res["peak_dbfs"]), 1)

    # ---- spectrum (STFT on mono)
    nfft, hop = 4096, 1024
    f, t, Z = signal.stft(mono, sr, nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=True)
    P = np.abs(Z) ** 2
    frame_e = P.sum(0)
    active = frame_e > frame_e.max() * 1e-5  # within 50 dB of loudest frame
    Pa = P[:, active]
    w = frame_e[active] / frame_e[active].sum()
    cent = (f[:, None] * Pa).sum(0) / (Pa.sum(0) + 1e-20)
    res["spectral_centroid_hz"] = round(float((cent * w).sum()))
    cum = np.cumsum(Pa.sum(1))
    res["rolloff85_hz"] = round(float(f[np.searchsorted(cum, 0.85 * cum[-1])]))
    # noisiness needs fine frequency resolution: at low notes harmonics are only a few 4096-point bins apart
    fn, _, Zn = signal.stft(mono, sr, nperseg=16384, noverlap=16384 - 2048, boundary=None, padded=True)
    Pn = np.abs(Zn) ** 2
    en = Pn.sum(0)
    act_n = en > en.max() * 1e-5
    flat = _inband_flatness(fn, Pn[:, act_n], en[act_n] / en[act_n].sum())
    per = _frame_periodicity(mono, sr)
    # noise is spectrally flat AND non-repeating; dynamic pitched sounds (basses, kicks) are flat-ish but repeat
    res["noisiness"] = round(flat * (1 - per), 3)
    res["spectral_flatness"] = round(flat, 3)
    res["periodicity"] = round(per, 3)
    tot = Pa.sum() + 1e-20
    res["band_energy_pct"] = {name: round(100 * float(Pa[(f >= lo) & (f < hi)].sum() / tot), 1) for name, lo, hi in BANDS}

    # centroid trajectory: 8 snapshots across the active region
    act_idx = np.nonzero(active)[0]
    segs = np.array_split(act_idx, min(8, len(act_idx)))
    traj = []
    for sidx in segs:
        Ps = P[:, sidx].sum(1)
        traj.append(int(round(float((f * Ps).sum() / (Ps.sum() + 1e-20)))))
    res["centroid_over_time_hz"] = traj
    res["brightness_movement"] = round(float(np.std(cent) / (np.mean(cent) + 1e-9)), 3)

    # ---- envelope / dynamics
    win = int(0.01 * sr)
    env = np.sqrt(np.maximum(signal.convolve(mono ** 2, np.ones(win) / win, mode="same"), 0))
    env_db = 20 * np.log10(env + 1e-9)
    first_start = min((nt.start for nt in notes), default=0.0) if notes else 0.0
    first_end = min((nt.start + nt.dur for nt in notes), default=n / sr) if notes else n / sr
    last_off = max((nt.start + nt.dur for nt in notes), default=n / sr) if notes else n / sr
    a0, a1 = int(first_start * sr), max(int(first_end * sr), int(first_start * sr) + 1)
    seg = env[a0:a1]
    if len(seg):
        pk = int(np.argmax(seg))
        reach = np.nonzero(seg >= 0.9 * seg[pk])[0]
        res["attack_ms"] = round(1000 * reach[0] / sr, 1) if len(reach) else None
        res["first_note_peak_at_ms"] = round(1000 * pk / sr, 1)
    res["crest_factor_db"] = round(_db(peak) - _db(np.sqrt(np.mean(mono ** 2))), 1)
    # transient: ratio of fast-envelope peak to the sustain that follows it
    if len(seg) > int(0.3 * sr):
        res["transient_db"] = round(_db(seg[: int(0.1 * sr)].max()) - _db(np.median(seg[int(0.15 * sr):])), 1)

    # level movement while notes are held (after the attack)
    h0 = a0 + int(min(0.5, (a1 - a0) / sr * 0.3) * sr)
    held = env_db[h0:int(last_off * sr)]
    held = held[held > env_db.max() - 40]
    if len(held) > win:
        hs = signal.decimate(held, 10) if len(held) > 100 else held
        res["level_movement_db"] = round(float(np.std(hs)), 2)

    # tail after last note-off, down to -60 dB re peak
    loff = int(last_off * sr)
    thresh = env.max() * 1e-3
    after = np.nonzero(env[loff:] > thresh)[0]
    res["tail_s"] = round(after[-1] / sr, 2) if len(after) else 0.0

    # ---- stereo
    l, r = x[0], x[1]
    corr = float(np.corrcoef(l, r)[0, 1]) if np.std(l) > 0 and np.std(r) > 0 else 1.0
    mid, side = (l + r) / 2, (l - r) / 2
    res["stereo_correlation"] = round(corr, 3)
    res["side_to_mid_db"] = round(_db(np.sqrt(np.mean(side ** 2))) - _db(np.sqrt(np.mean(mid ** 2))), 1)
    if corr < -0.2:
        warnings.append("PHASE: strongly negative L/R correlation; will collapse badly in mono")

    # ---- plain-language descriptors
    d = []
    c = res["spectral_centroid_hz"]
    if notes and res["noisiness"] <= 0.07:
        # brightness relative to the pitches played (register-independent): centroid / geometric-mean f0
        from .notes import midi_to_hz, to_midi
        f0 = float(np.exp(np.mean([np.log(midi_to_hz(to_midi(nt.note))) for nt in notes])))
        br = c / f0
        res["brightness_ratio"] = round(br, 2)
        # calibrated: sine/triangle ~1.0-1.1, saw lowpassed @500 Hz ~1.2, @1500 Hz ~1.7, raw square ~2.4, raw saw ~3.2
        d.append("pure/very dark" if br < 1.1 else "dark" if br < 1.35 else "warm" if br < 2.2 else "bright" if br < 4.5 else "very bright")
    else:
        d.append("very dark" if c < 400 else "dark" if c < 900 else "warm" if c < 1800 else "bright" if c < 3500 else "very bright")
    am = res.get("attack_ms")
    if am is not None:
        d.append("percussive attack" if am < 15 else "fast attack" if am < 60 else "soft attack" if am < 400 else "slow swell")
    bm = res["brightness_movement"]
    lm = res.get("level_movement_db", 0)
    d.append("static timbre" if bm < 0.08 and lm < 1 else "gently moving" if bm < 0.25 and lm < 3 else "strongly evolving")
    d.append("narrow/mono" if corr > 0.95 else "moderately wide" if corr > 0.6 else "very wide")
    # calibrated: pads/keys/808/kick < 0.01, distorted or acid basses 0.02-0.06, hats/noise textures 0.08-0.1, snare 0.5
    d.append("noisy" if res["noisiness"] > 0.07 else "breathy/gritty" if res["noisiness"] > 0.02 else "tonal")
    if res["tail_s"] > 2:
        d.append(f"long tail ({res['tail_s']} s)")
    res["descriptors"] = d

    be = res["band_energy_pct"]
    if be["presence"] + be["air"] > 35:
        warnings.append("HARSH?: over 35% of energy above 4 kHz")
    if res["loudness_lufs"] < -40:
        warnings.append(f"VERY QUIET: {res['loudness_lufs']} LUFS; raise master.level_db by ~{res['level_hint_db']} dB")
    res["warnings"] = warnings
    return res
