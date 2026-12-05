"""Spectrogram + envelope image: the agent's way of 'seeing' a sound."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402


def spectrogram_png(audio: np.ndarray, sr: int, path: str, title: str = "", notes=None, subtitle: str = "") -> str:
    x = np.asarray(audio, dtype=np.float64)
    mono = x.mean(0)
    n = x.shape[-1]
    dur = n / sr

    fig = plt.figure(figsize=(12, 7), dpi=100, facecolor="#111111")
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 4], hspace=0.08)
    ax_env = fig.add_subplot(gs[0])
    ax_sp = fig.add_subplot(gs[1], sharex=ax_env)
    for ax in (ax_env, ax_sp):
        ax.set_facecolor("#111111")
        ax.tick_params(colors="#cccccc", labelsize=9)
        for s in ax.spines.values():
            s.set_color("#444444")

    # level envelope per channel in dBFS
    hop = max(1, int(0.005 * sr))
    m = max(1, n // hop)
    t_env = np.arange(m) * hop / sr
    for ch, col, lab in ((0, "#4fc3f7", "L"), (1, "#ffb74d", "R")):
        frames = np.abs(x[ch][: m * hop].reshape(m, -1)).max(1)
        ax_env.plot(t_env, 20 * np.log10(frames + 1e-9), color=col, lw=0.9, label=lab)
    ax_env.set_ylim(-60, 3)
    ax_env.axhline(0, color="#ff5252", lw=0.6, ls="--")
    ax_env.set_ylabel("dBFS", color="#cccccc", fontsize=9)
    ax_env.legend(loc="upper right", fontsize=8, facecolor="#222222", labelcolor="#cccccc", edgecolor="#444444")
    plt.setp(ax_env.get_xticklabels(), visible=False)

    nfft = 2048
    f, t, Z = signal.stft(mono, sr, nperseg=nfft, noverlap=nfft - nfft // 4)
    S = 20 * np.log10(np.abs(Z) + 1e-10)
    vmax = S.max()
    keep = f >= 25
    ax_sp.pcolormesh(t, f[keep], S[keep], shading="auto", cmap="magma", vmin=vmax - 80, vmax=vmax, rasterized=True)
    ax_sp.set_yscale("log")
    ax_sp.set_ylim(30, min(20000, sr / 2))
    ticks = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    ax_sp.set_yticks([tk for tk in ticks if tk < sr / 2])
    ax_sp.set_yticklabels([f"{tk // 1000}k" if tk >= 1000 else str(tk) for tk in ticks if tk < sr / 2])
    ax_sp.set_ylabel("Hz", color="#cccccc", fontsize=9)
    ax_sp.set_xlabel("seconds", color="#cccccc", fontsize=9)
    ax_sp.set_xlim(0, dur)

    if notes:
        for nt in notes:
            for ax in (ax_env, ax_sp):
                ax.axvline(nt.start, color="#69f0ae", lw=0.6, alpha=0.6)
                ax.axvline(nt.start + nt.dur, color="#ff8a80", lw=0.6, alpha=0.4, ls=":")

    fig.suptitle(title, color="#ffffff", fontsize=13, x=0.06, ha="left", y=0.97)
    if subtitle:
        fig.text(0.06, 0.925, subtitle, color="#aaaaaa", fontsize=9, ha="left")
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return path


def contact_sheet(pngs: list[str], labels: list[str], path: str, cols: int = 2) -> str:
    """Tile several spectrogram PNGs into one image (for batch renders)."""
    import math

    rows = math.ceil(len(pngs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4.1 * rows), dpi=80, facecolor="#111111", squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, p, lab in zip(axes.flat, pngs, labels):
        ax.imshow(plt.imread(p))
        ax.set_title(lab, color="#ffffff", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
