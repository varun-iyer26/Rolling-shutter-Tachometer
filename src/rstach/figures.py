"""Figures, drawn after scoring. Blue is the video's estimates, gray the log's rotor speeds.

Every function saves `<base>.png` and `<base>.pdf`.
"""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .numerics import interp_columns  # noqa: E402
from .sync import log_to_video, resample, video_to_log  # noqa: E402

BLUE, ORANGE, INK, MUTED, LIGHT = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
SPECTRUM_COLORS = LinearSegmentedColormap.from_list("spectrum", ["#ffffff", "#9cc6f5"])
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": LIGHT,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
    }
)


def _save(fig, base):
    fig.savefig(base + ".png", bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)


def speeds(base, title, windows, reference, sync, spectra, cfg):
    """Rotor speed against time: estimates over logged speeds, on the video's own spectrum.

    Parameters
    ----------
    base, title : str
    windows : list of Window
    reference : (t, speeds) or None
        Logged rotor speeds, Hz, on the log clock, s.
    sync : dict or None
        From `sync.match`; needed to draw `reference`.
    spectra : dict or None
        The estimator's `spectra`: t [windows], f [frequencies] and F [windows, frequencies].
    cfg : dict
    """
    fig, ax = plt.subplots(figsize=(7, 3.2))
    start = windows[0].t0 if windows else 0
    end = windows[-1].t1 if windows else 0
    lo, hi = cfg["fmin"], cfg["fmax"]
    if reference is not None and sync:
        logged = _plot_reference(ax, reference, sync, start, end)
        logged = logged[logged > cfg["min_rotor_hz"]]
        if len(logged):
            lo, hi = max(lo, logged.min() - 60), min(hi, np.quantile(logged, 0.995) + 60)
    if spectra and len(spectra["F"]):
        _plot_spectra(ax, spectra, start)
    _plot_estimates(ax, windows, start, lo, hi)
    ax.set(ylim=(lo, hi), xlabel="Video time (s)", ylabel="Rotor speed (Hz)")
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    _save(fig, base)


def _plot_reference(ax, reference, sync, start, end):
    """Draw the logged speeds, averaged over 0.1 s; returns those inside the plotted time."""
    t, f = log_to_video(sync, reference[0]), reference[1]
    shown = (t >= start) & (t <= end)
    if not shown.any():
        return np.zeros(0)
    n = max(1, int(0.1 / np.median(np.diff(t))))
    final = f[shown][-n:].mean(0)
    label_y, gap = {}, 11.0  # labels at the right end, kept apart
    for k in np.argsort(final):
        label_y[k] = max(final[k], max(label_y.values()) + gap) if label_y else final[k]
    for k in range(f.shape[1]):
        smooth = np.convolve(f[:, k], np.ones(n) / n, "same")[shown][::n]
        label = "rotors, eRPM log" if k == 0 else None
        ax.plot(t[shown][::n] - start, smooth, color=MUTED, lw=0.9, label=label, zorder=2)
        ax.annotate(
            f"M{k + 1}",
            (t[shown][-1] - start, label_y[k]),
            xytext=(3, 0),
            textcoords="offset points",
            color=INK,
            fontsize=7,
            va="center",
        )
    return f[shown]


def _plot_spectra(ax, spectra, start):
    F = spectra["F"]
    if spectra.get("evidence"):
        # Log Bayes factors: share of the window's largest, mapped to 1-10 for the color scale.
        largest = np.maximum(np.nanmax(F, 1), 5.0)[:, None]
        level = 1 + 9 * np.clip(F, 0, None) / largest
    else:
        level = F / np.nanmedian(F, 1)[:, None]
    ax.pcolormesh(
        spectra["t"] - start,
        spectra["f"],
        np.log10(np.clip(level, 1, None)).T,
        cmap=SPECTRUM_COLORS,
        rasterized=True,
        shading="nearest",
        zorder=0,
    )


def _plot_estimates(ax, windows, start, lo, hi):
    """Filled markers for called windows, open ones for the rest; notes the calls outside lo..hi."""
    t = np.array([(w.t0 + w.t1) / 2 for w in windows]) - start
    f = np.array([w.f for w in windows])
    called = np.array([w.called for w in windows])
    outside = np.isfinite(f) & ((f < lo) | (f > hi))
    inside = np.isfinite(f) & ~outside
    for chosen, label, style in (
        (called & inside, "video only, called", dict(ms=5, mec="white", color=BLUE, zorder=4)),
        (~called & inside, "video only, no call", dict(ms=4, mec=BLUE, mfc="white", zorder=3)),
    ):
        ax.plot(t[chosen], f[chosen], "o", mew=0.8, label=label, **style)
    n = (outside & called).sum()
    if n:
        text = f"{n} called estimate(s) outside the plotted range"
        ax.set_title(text, loc="right", fontsize=7, color=MUTED)


def sync_plot(base, title, t_video, rate, motion, sync):
    """Camera rotation rate from video and gyro, and the match against trial offset.

    `t_video` and `rate` are from `egomotion.rates`, `motion` from `logs.motion` and `sync` from
    `sync.match`.
    """
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7, 2.4), gridspec_kw=dict(width_ratios=[2.2, 1])
    )
    if np.isfinite(sync["offset"]):
        t, camera = resample(t_video, rate)
        t_gyro, gyro = resample(motion["t"], np.radians(motion["gyro"]))
        aligned = interp_columns(video_to_log(sync, t), t_gyro, gyro, left=np.nan, right=np.nan)
        turned = aligned @ sync["matrix"].T
        # Show the camera axis that moves most.
        axis = int(np.argmax(np.nanstd(turned, 0))) if np.isfinite(turned).any() else 0
        left.plot(t - t[0], np.degrees(camera[:, axis]), color=BLUE, lw=1, label="video")
        left.plot(
            t - t[0],
            np.degrees(turned[:, axis]),
            color=ORANGE,
            lw=1,
            ls=(0, (4, 2)),
            label="gyro, turned into camera axes",
        )
        left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2)
        right.plot(sync["lags"], sync["curve"], color=BLUE, lw=1)
    left.set(xlabel="Video time (s)", ylabel="Camera rate (deg/s)")
    right.set(xlabel="Trial offset (s)", ylabel="Match, R²", ylim=(0, 1))
    left.set_title(title, loc="left", fontsize=9)
    fig.tight_layout()
    _save(fig, base)


def null_plot(base, title, summary, tolerance_hz):
    """Hit rates of the control runs of `score.score` against the measured one."""
    if "_shift" not in summary and "_shuffle" not in summary:
        return
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for key, color, label in (
        ("_shift", BLUE, "eRPM slid in time"),
        ("_shuffle", ORANGE, "windows shuffled"),
    ):
        if key in summary:
            n = len(summary[key])
            ax.hist(
                summary[key],
                np.linspace(0, 1, 21),
                weights=np.full(n, 1 / n),
                histtype="step",
                color=color,
                lw=1.6,
                label=label,
            )
    ax.axvline(summary["hit_rate"], color=INK, lw=1.6, label="measured")
    ax.set(
        xlabel=f"Share of calls within {tolerance_hz:g} Hz of a rotor",
        ylabel="Share of control runs",
        xlim=(-0.02, 1.02),
    )
    ax.set_title(title, loc="left", fontsize=9)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=3, columnspacing=1, handlelength=1.4
    )
    _save(fig, base)


def overall(base, points, tolerance_hz):
    """Estimate against rotor speed for every called, scored window of every flight.

    `points` is a list of (nearest rotor speed, estimate), Hz.
    """
    if not len(points):
        return
    rotor, estimate = np.array(points).T
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    lo = min(rotor.min(), estimate.min()) - 10
    hi = max(rotor.max(), estimate.max()) + 10
    ax.fill_between(
        [lo, hi],
        [lo - tolerance_hz, hi - tolerance_hz],
        [lo + tolerance_hz, hi + tolerance_hz],
        color=LIGHT,
        lw=0,
    )
    ax.plot(rotor, estimate, "o", color=BLUE, ms=4, mec="white", mew=0.6)
    ax.set(
        xlim=(lo, hi),
        ylim=(lo, hi),
        xlabel="Nearest rotor, eRPM log (Hz)",
        ylabel="Video-only estimate (Hz)",
        aspect="equal",
    )
    ax.set_title(
        f"{len(rotor)} called windows; band is ±{tolerance_hz:g} Hz", loc="left", fontsize=8
    )
    _save(fig, base)
