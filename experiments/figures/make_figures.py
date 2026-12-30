"""Draw the figures of the paper from the stored result files.

    python make_figures.py                        # all figures, text set by LaTeX as in the paper
    python make_figures.py --no-latex             # without a LaTeX installation, other fonts
    python make_figures.py heldout traces         # some figures

Each figure is written as PDF and PNG to experiments/figures/output. The data come from the result
folders of experiments/theory, experiments/simulation and experiments/heldout, and from two files
beside this script, which make_inputs.py computes from the dataset:

accspec.npz
    Accelerometer spectrogram of flight 16a for figure "traces".
band_measured.txt
    Information that the estimator uses at each frequency on recorded tracks, for figure "info".
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
THEORY = EXPERIMENTS / "theory" / "results"
SIMULATION = EXPERIMENTS / "simulation" / "results"
HELDOUT = EXPERIMENTS / "heldout" / "results"
sys.path[:0] = [str(EXPERIMENTS / "theory"), str(EXPERIMENTS / "heldout")]
from core import R2, chi, estimator_share, infl, rho_shift  # noqa: E402
from window_tables import guided, moving_windows, peaks, steady_windows  # noqa: E402

BLUE, ORANGE, GREEN, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BLACK, GRAY = "#191919", "#666666"
WIDTH = 6.5  # text width of the paper, in
FONT_SIZE = 8.5  # pt
HOLLOW = dict(ms=4, mfc="w")  # white marker with a colored edge


def set_style(latex):
    """Set fonts and line styles. Without LaTeX, the STIX fonts of matplotlib are used."""
    if latex:
        preamble = r"\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}"
        fonts = {"text.usetex": True, "text.latex.preamble": preamble, "font.family": "serif"}
    else:
        fonts = {"font.family": "STIXGeneral", "mathtext.fontset": "stix"}
    sizes = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize")
    plt.rcParams.update(
        fonts
        | {key: FONT_SIZE for key in sizes}
        | {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRAY,
            "axes.linewidth": 0.6,
            "axes.labelcolor": BLACK,
            "text.color": BLACK,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.labelcolor": BLACK,
            "ytick.labelcolor": BLACK,
            "lines.linewidth": 1.4,
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "legend.borderaxespad": 0.2,
            "figure.constrained_layout.use": True,
        }
    )


def text(label):
    """Label written for LaTeX, converted if LaTeX is not used."""
    if plt.rcParams["text.usetex"]:
        return label
    return label.replace(r"\%", "%").replace("--", "\N{EN DASH}").replace("$>$", ">")


def label_panels(axes, offsets=None):
    """Write a), b), ... at the lower left of the panels. Offsets are in points below the axes."""
    for i, axis in enumerate(axes):
        axis.annotate(
            "abcdef"[i] + ")",
            xy=(0, 0),
            xycoords="axes fraction",
            xytext=(-6, offsets[i] if offsets else -25),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=FONT_SIZE,
        )


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    """Rows of a CSV file as dicts of text. Lines that start with # are comments."""
    with open(path, newline="") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def principle():
    """One sample per frame against one sample per group of rows."""
    frame_rate, readout = 120.0, 7.9e-3  # frames/s, s

    def camera_angle(t, f=200.0):
        return np.cos(2 * np.pi * f * t + 0.6)

    t = np.linspace(0, 0.0335, 2000)
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 1.7), sharey=True)
    frame_times = np.arange(5) / frame_rate
    left.plot(t * 1e3, camera_angle(t), color=BLUE, label="200 Hz")
    left.plot(t * 1e3, camera_angle(t, 80), "--", color=ORANGE, label="80 Hz")
    left.plot(
        frame_times * 1e3,
        camera_angle(frame_times),
        "o",
        color=BLACK,
        ms=4.5,
        zorder=5,
        label="one sample per frame",
    )
    right.plot(t * 1e3, camera_angle(t), color="#b9d3f3", lw=1)
    for k in range(4):
        start = k / frame_rate
        rows = start + np.linspace(0, 1, 13) * readout
        right.axvspan(start * 1e3, (start + readout) * 1e3, color="#f0f0f0", lw=0, zorder=0)
        label = "one sample per row group" if k == 0 else None
        right.plot(rows * 1e3, camera_angle(rows), "o", color=BLUE, ms=2.8, label=label)
        middle = (start + readout / 2) * 1e3
        right.text(middle, 1.17, f"frame {k + 1}", ha="center", fontsize=FONT_SIZE, color=GRAY)
    for axis in (left, right):
        axis.set(xlim=(-0.4, 34), ylim=(-1.2, 2.0), yticks=[-1, 0, 1], xlabel="Time, ms")
        axis.legend(loc="upper right", ncol=3, columnspacing=1, handletextpad=0.4)
    left.set_ylabel("Normalized camera angle")
    label_panels((left, right))
    return fig


def info():
    """Information left after the camera motion is removed, from the closed forms and checks."""
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.05))
    kept, moving, band, overlap = axes.ravel()

    S = np.linspace(0.02, 5, 500)
    for degree, color, line, label in (
        (0, BLUE, "-", "constant"),
        (1, ORANGE, "--", "linear"),
        (2, GREEN, "-.", "quadratic"),
    ):
        kept.plot(S, chi(S, degree), line, color=color, label=label)
    kept.set(xlabel="Vibration cycles per readout", ylabel="Tone kept")
    kept.set(xlim=(0, 5), ylim=(0, 1.02), yticks=[0, 0.5, 1])
    kept.legend(loc="lower right")

    x = np.linspace(0, 2.5, 400)
    moving.plot(x, rho_shift(x), color=BLUE, label="amplitude")
    moving.plot(x, 1 / infl(np.maximum(x, 0.003)), "--", color=ORANGE, label="speed")
    # Numerical check: columns 2, 3 and 5 hold cycles, amplitude information, speed variance ratio.
    simulated = np.array(read_json(THEORY / "v11.json")["uniform"])
    cycles = np.abs(simulated[:, 2])
    moving.plot(cycles, simulated[:, 3], "o", color=BLUE, **HOLLOW)
    moving.plot(cycles, 1 / simulated[:, 5], "s", color=ORANGE, **HOLLOW)
    moving.set(xlabel="Phase offset, cycles", ylabel="Information kept")
    moving.set(xlim=(0, 2.5), ylim=(0, 1.05), yticks=[0, 0.5, 1])
    moving.legend(loc="lower right")

    f = np.linspace(180, 360, 721)
    frame_rate, block = 120.0, 1 / 12  # frames/s, s
    derived = estimator_share(f, frame_rate, block) / estimator_share(200.0, frame_rate, block)
    band.plot(f, derived, color=BLUE, label="derived")
    measured = np.loadtxt(HERE / "band_measured.txt")
    band.plot(*measured.T, "o", color=ORANGE, label="recorded tracks", **HOLLOW)
    band.set(xlabel="Frequency, Hz", ylabel="Information used")
    band.set(xlim=(180, 360), ylim=(0, 1.75), yticks=[0, 0.5, 1, 1.5])
    band.legend(loc="upper right", ncol=2)

    # Overlap at 60 frames/s of a 320 Hz tone with its aliases at 380 Hz and, mirrored, 340 Hz.
    share = np.linspace(0.01, 1, 300)
    S = 320 / 60 * share
    overlap.plot(share, R2(S, 380 / 60 * share, 2), color=BLUE, label="next alias")
    overlap.plot(share, R2(S, -340 / 60 * share, 2), "--", color=ORANGE, label="mirror alias")
    # Numerical check. Columns: degree, tone, alias, mirrored, share, R^2 from formula and from fit.
    rows = [r for r in read_json(THEORY / "v3.json")["scalar"] if r[:3] == [2, 320, 380]]
    overlap.plot([r[4] for r in rows], [r[6] for r in rows], "o", color=BLUE, **HOLLOW)
    overlap.set(xlabel="Readout share of frame interval", ylabel="Alias overlap")
    overlap.set(xlim=(0, 1), ylim=(0, 1.02), yticks=[0, 0.5, 1])
    overlap.legend(loc="upper right")
    label_panels(axes.ravel())
    return fig


def alias():
    """Energy of the alias candidates against the assumed readout time, development flights."""
    fig, (energy, collapsed, selected) = plt.subplots(1, 3, figsize=(WIDTH, 2.0))
    window = next(
        r for r in read_json(THEORY / "v6_02a.json") if r["mask"] == "all" and r["t0"] == 17
    )
    readout = np.arange(-12.0, 12.01, 0.5)  # ms
    styles = iter(((BLUE, "-", "o"), (ORANGE, "--", "s"), (GREEN, "-.", "^"), (YELLOW, ":", "D")))
    for f, sign in sorted(window["al"], key=lambda a: abs(a[0] - window["f"])):
        if round(f / 10) * 10 not in (80, 160, 200, 320):
            continue
        color, line, marker = next(styles)
        profile = np.array(window["prof"][f"{f:.2f}"]) / window["Smax"]
        energy.plot(readout, profile, line, color=color, label=f"{f:.0f} Hz")
        slope = sign * f * readout * 1e-3
        k = abs(slope) <= 3
        collapsed.plot(slope[k], profile[k], marker, ms=3.2, mfc="w", mew=0.9, color=color)
    energy.set(xlabel="Assumed readout time, ms", ylabel="Normalized energy")
    energy.set(xlim=(-12, 12), xticks=[-10, -5, 0, 5, 10], ylim=(0, 1.55), yticks=[0, 0.5, 1])
    energy.legend(loc="upper center", ncol=2, columnspacing=1)

    common = np.array(window["Sprof"]) / window["Smax"]
    collapsed.plot(np.arange(-3, 3.01, 0.05), common, color="#c2c2c2", lw=1, zorder=0)
    collapsed.set(xlabel="Signed cycles per readout", ylabel="Normalized energy")
    collapsed.set(xlim=(-3, 3), ylim=(0, 1.55), yticks=[0, 0.5, 1])

    # Columns 0, 1 and 3: assumed readout (ms), windows that select 200 Hz, number from Eq. (15).
    rows = np.array(read_json(THEORY / "v6b.json")["rows"])
    rows = rows[rows[:, 0] < 0]
    selected.plot(-rows[:, 0], rows[:, 1], "o-", color=BLUE, ms=4, label="measured")
    selected.plot(-rows[:, 0], rows[:, 3], "s--", color=ORANGE, label="predicted", **HOLLOW)
    selected.set(xlabel="Assumed readout magnitude, ms", ylabel="Windows selecting 200 Hz")
    selected.set(xlim=(2.5, 12.5), ylim=(0, 40), yticks=[0, 10, 20, 30])
    selected.legend(loc="upper right", ncol=2, columnspacing=1)
    label_panels((energy, collapsed, selected))
    return fig


def heldout():
    """Results on the held-out flights: steady flight, moving flight, and image speed."""
    fig, (steady, moving, by_speed) = plt.subplots(
        1, 3, figsize=(WIDTH, 2.2), width_ratios=[1, 1.25, 1]
    )
    _draw_steady(steady)
    windows = moving_windows()
    _draw_flight_shares(moving, windows)
    _draw_speed_dependence(by_speed, windows)
    label_panels((steady, moving, by_speed), offsets=(-25, -25, -46))
    return fig


def _draw_steady(axis):
    rows = steady_windows()
    estimate = np.array([r["RSTach_A"] for r in rows])
    nearest = np.array([min(peaks(r), key=lambda p: abs(p - r["RSTach_A"])) for r in rows])
    both = np.r_[nearest, estimate]
    limits = [both.min() - 2, both.max() + 2]
    axis.plot(limits, limits, color=GRAY, lw=0.7)
    axis.plot(nearest, estimate, "o", ms=3.2, mfc="none", mew=0.8, color=BLUE)
    axis.set(xlim=limits, ylim=limits)
    axis.set(xlabel="Accelerometer peak, Hz", ylabel="Video estimate, Hz")
    axis.set_aspect("equal", adjustable="box")


def _draw_flight_shares(axis, windows):
    """One circle per flight, moved up or down at random so that circles stay visible."""
    methods = {
        "RSTach_A": "RSTach",
        "constant": "constant guess",
        "frame_unfolded": "frame rate",
        "rowline": "row lines",
        "rowband": "row bands",
    }
    flights = sorted({r["flight"] for r in windows})
    rng = np.random.default_rng(0)
    for i, method in enumerate(methods):
        share = [
            100 * np.mean([r["err_" + method] < 5 for r in windows if r["flight"] == f])
            for f in flights
        ]
        y = len(methods) - 1 - i
        jitter = rng.uniform(-0.2, 0.2, len(flights))
        color = BLUE if method == "RSTach_A" else GRAY
        axis.plot(share, y + jitter, "o", ms=3, mfc="none", mew=0.7, color=color)
        axis.plot([np.mean(share)] * 2, [y - 0.36, y + 0.36], color=BLACK, lw=2)
    axis.set(yticks=range(len(methods)), yticklabels=list(methods.values())[::-1])
    axis.set(xlabel=text(r"Moving windows within 5 Hz, \%"), xlim=(0, 72))
    axis.set_ylim(-0.6, len(methods) - 0.4)
    axis.tick_params(axis="y", length=0)


def _draw_speed_dependence(axis, windows):
    edges = [0, 100, 300, 600, 1000, 1e4]  # px/s
    speed = np.array([r["speed_px_s"] for r in windows])
    bins = [(speed >= lo) & (speed < hi) for lo, hi in zip(edges, edges[1:])]

    def percent(values):
        return [100 * np.mean(values[k]) for k in bins]

    x = range(len(bins))
    for method, label, color, line, marker in (
        ("RSTach_A", "RSTach", BLUE, "-", "o"),
        ("constant", "constant", GRAY, "--", "s"),
        ("rowline", "row lines", GREEN, "-.", "^"),
    ):
        hit = np.array([r["err_" + method] < 5 for r in windows])
        axis.plot(x, percent(hit), line, marker=marker, color=color, label=label, **HOLLOW)
    axis.plot(x, percent(_chance(windows)), ":", color="#999999", lw=1.4, label="chance")
    axis.set(xlabel="Image speed, px/s", ylabel=text(r"Within 5 Hz, \%"), ylim=(0, 78))
    names = ["0--100", "100--300", "300--600", "600--1000", "$>$1000"]
    axis.set_xticks(x, [text(n) for n in names], rotation=35, ha="right", rotation_mode="anchor")
    axis.legend(loc="upper right")


def _chance(windows, repetitions=300):
    """Chance of a hit in each window if the answers of its flight are assigned at random."""
    rng = np.random.default_rng(1)
    flight = np.array([r["flight"] for r in windows])
    answer = np.array([r["RSTach_A"] for r in windows])
    truth = np.array([guided(r) for r in windows])
    chance = np.zeros(len(windows))
    for name in sorted(set(flight)):
        k = np.where(flight == name)[0]
        for _ in range(repetitions):
            error = np.abs(answer[rng.permutation(k)][:, None] - truth[k]).min(1)
            chance[k] += (error < 5) / repetitions
    return chance


def traces():
    """Speed tracks around three example windows, the first over the accelerometer spectrogram."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.15))
    spectrogram = np.load(HERE / "accspec.npz")
    times, power = spectrogram["T"], spectrogram["S"]
    level = 10 * np.log10(power / power.max(0))  # dB relative to the strongest line at each time
    axes[0].pcolormesh(
        times - times[0],
        spectrogram["F"],
        level,
        cmap="Greys",
        vmin=-25,
        vmax=0,
        shading="nearest",
        rasterized=True,
    )
    for axis, name in zip(axes, ("good_steady", "good_moving", "failed")):
        rows = read_csv(HELDOUT / "examples" / f"{name}_track.csv")
        columns = {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}
        t = columns["t_s"] - columns["t_s"][0]
        if name != "good_steady":
            for j in range(4):
                label = "rotor reference" if j == 0 else None
                axis.plot(t, columns[f"guided{j}_hz"], color="#a8a8a8", lw=0.9, label=label)
        video, called = columns["video_track_hz"], columns["called"] > 0
        axis.plot(
            t[called],
            video[called],
            "o",
            ms=3.4,
            color=BLUE,
            mec="w",
            mew=0.4,
            label="video, called",
        )
        axis.plot(
            t[~called],
            video[~called],
            "o",
            ms=3.4,
            mfc="w",
            mew=0.9,
            color=BLUE,
            label="video, not called",
        )
        axis.set(xlabel="Time, s", ylim=axis.get_ylim())
    axes[0].set(xlim=(0, 9.5), ylim=(165, 220), ylabel="Frequency, Hz")
    label_panels(axes)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    return fig


def sim():
    """Simulated detection against vibration amplitude and against the camera mount."""
    fig, (amplitude, mount) = plt.subplots(1, 2, figsize=(WIDTH, 1.8))
    rows = [r for r in read_csv(SIMULATION / "hit_vs_amplitude.csv") if r["config"] == "main"]
    for estimator, label, color, marker, line in (
        ("guided", "motor log supplied", GREEN, "^", "-."),
        ("path", "video only", ORANGE, "s", "--"),
    ):
        x, hit, lower, upper = np.array(
            [
                [float(r[k]) for k in ("px_geomean", "hit", "lo", "hi")]
                for r in rows
                if r["estimator"] == estimator
            ]
        ).T
        amplitude.errorbar(
            x,
            100 * hit,
            100 * np.abs([lower - hit, upper - hit]),
            fmt=marker,
            ls=line,
            color=color,
            lw=1.2,
            elinewidth=0.7,
            label=label,
            **HOLLOW,
        )
    amplitude.set(xscale="log", xlabel="Vibration amplitude at the image, px")
    amplitude.set(ylabel=text(r"Windows detected, \%"), ylim=(0, 105))
    amplitude.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    amplitude.legend(loc="lower right")

    rows = [
        r
        for r in read_csv(SIMULATION / "first_flight_prediction.csv")
        if r["gyro_filter_correction"] == "2nd-order"
        and r["throttle"] == "still"
        and r["mount_hz"] != "rigid"
    ]
    for config, label, color, marker, line in (
        ("f120r8", "120 frames/s", BLUE, "o", "-"),
        ("main", "60 frames/s", ORANGE, "s", "--"),
    ):
        chosen = [r for r in rows if r["config"] == config]
        x = [float(r["mount_hz"]) for r in chosen]
        y = [100 * float(r["window_hit_rate"]) for r in chosen]
        mount.plot(x, y, line, marker=marker, color=color, lw=1.2, label=label, **HOLLOW)
    mount.set(xlabel="Natural frequency of the camera mount, Hz", xlim=(30, 310))
    mount.set(ylabel=text(r"Windows detected, \%"), ylim=(0, 105))
    mount.legend(loc="lower right")
    label_panels((amplitude, mount))
    return fig


FIGURES = {f.__name__: f for f in (principle, info, alias, heldout, traces, sim)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("figures", nargs="*", help=f"any of {', '.join(FIGURES)} (default: all)")
    parser.add_argument("--no-latex", action="store_true", help="do not use LaTeX for the text")
    parser.add_argument("--output", type=Path, default=HERE / "output", help="output folder")
    args = parser.parse_args()
    unknown = set(args.figures) - set(FIGURES)
    if unknown:
        parser.error(f"unknown figure: {', '.join(sorted(unknown))}")
    if not args.no_latex and not shutil.which("latex"):
        parser.error("LaTeX is not installed; use --no-latex")
    set_style(latex=not args.no_latex)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.figures or FIGURES:
        fig = FIGURES[name]()
        fig.savefig(args.output / f"{name}.pdf")
        fig.savefig(args.output / f"{name}.png", dpi=130)
        plt.close(fig)
        print(args.output / f"{name}.pdf")


if __name__ == "__main__":
    main()
