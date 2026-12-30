"""Further tables from the published window tables, computed after the held-out result was known.

    python analysis.py

No estimate is changed or run again. The comparison of modes A and B, the baselines and the row
slope were listed as secondary outcomes in the evaluation plan. The bootstrap intervals, the split
by exposure and course, and the entries whose key contains POSTHOC were added after scoring. The
output is results/heldout_analysis.json in the data folder.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from rstach_frozen.paths import RESULTS
from rstach_frozen.score import chance_rate
from window_tables import (
    fixed_exposure,
    flight_number,
    guided,
    moving_windows,
    peaks,
    steady_windows,
)

METHODS = ("RSTach_A", "rowline", "rowband", "frame_unfolded", "constant")
READOUT = 7.25e-3  # magnitude of the readout time in mode A, s


def share(hits):
    """Share of true values, or nan if there are none to count."""
    hits = list(hits)
    return np.mean(hits) if hits else np.nan


def by_flight(rows, flights):
    """Rows grouped by flight."""
    return {f: [r for r in rows if r["flight"] == f] for f in flights}


def bootstrap_mean(values, rng, n=5000):
    """Mean over flights with a 95 % bootstrap interval.

    Returns [mean, lower, upper, number of flights]. Flights without a value are left out.
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    lower, upper = np.percentile(means, 2.5), np.percentile(means, 97.5)
    return [round(float(x), 3) for x in (v.mean(), lower, upper)] + [len(v)]


def moving_table(moving, flights, rng):
    """Shares of moving windows within 5 Hz of a guided track, averaged over flights.

    Parameters
    ----------
    moving : dict
        Moving windows of every flight.
    flights : list of str
        Flights to average.
    rng : numpy.random.Generator
        The entries draw from it in a fixed order, so a seed reproduces the published intervals.
    """
    groups = [moving[f] for f in flights]
    called = [[r for r in rows if r["called"]] for rows in groups]

    def within(method, limit, groups):
        return [share(r["err_" + method] < limit for r in rows) for rows in groups]

    table = {m: bootstrap_mean(within(m, 5, groups), rng) for m in METHODS}
    chance = [chance_rate([r["RSTach_A"] for r in g], [guided(r) for r in g], 50) for g in groups]
    table["chance"] = bootstrap_mean(chance, rng)
    table["called"] = bootstrap_mean([share(r["called"] for r in g) for g in groups], rng)
    table["called_within5"] = bootstrap_mean(within("RSTach_A", 5, called), rng)
    table["called_within10"] = bootstrap_mean(within("RSTach_A", 10, called), rng)
    table["called_constant10"] = bootstrap_mean(within("constant", 10, called), rng)
    return table


def flight_groups(flights):
    """Groups of flights by exposure, pilot and course. The first group holds all flights."""

    def select(condition):
        return [f for f in flights if condition(f)]

    def oval(f):  # piloted flights on ellipses and lemniscates
        return f[9] == "p" and flight_number(f) <= 12

    def piloted_track(f):
        return f[9:].startswith("p-track")

    return {
        "all": flights,
        "fixed 2.5 ms": select(fixed_exposure),
        "auto exposure": select(lambda f: not fixed_exposure(f)),
        "01p-12p fixed": select(lambda f: oval(f) and fixed_exposure(f)),
        "01p-12p auto": select(lambda f: oval(f) and not fixed_exposure(f)),
        "RATM piloted fixed": select(lambda f: piloted_track(f) and fixed_exposure(f)),
        "RATM piloted auto": select(lambda f: piloted_track(f) and not fixed_exposure(f)),
        "RATM autonomous": select(lambda f: f[9:].startswith("a-track")),
    }


def compare_modes(moving, steady, flights, rng):
    """Mode A (one readout time) against mode B (own readout time) on the same flights."""
    windows = [r for f in flights for r in steady[f]]
    return {
        m: dict(
            moving5=bootstrap_mean(
                [share(r["err_" + m] < 5 for r in moving[f]) for f in flights], rng
            ),
            steady_within3_peak=float(share(r["e_peak_" + m] < 3 for r in windows)),
            steady_alias3=float(share(r["alias_" + m] < 3 for r in windows)),
        )
        for m in ("RSTach_A", "RSTach_B")
    }


def single_peak_tracking(steady):
    """Tracking within a flight where only one accelerometer line is present. Post hoc.

    Returns, for each flight with 3 or more such windows, its number, their count, the correlation
    of estimate and line, the median error, and the median error of a constant that knows the mean
    of the flight (Hz).
    """
    out = []
    for flight, rows in steady.items():
        rows = [r for r in rows if r["n_peaks"] == 1]
        if len(rows) < 3:
            continue
        line = np.array([r["acc_line"] for r in rows])
        out.append(
            (
                flight[7:10],
                len(rows),
                float(np.corrcoef(line, [r["RSTach_A"] for r in rows])[0, 1]),
                float(np.median([r["e_line_RSTach_A"] for r in rows])),
                float(np.median(np.abs(line - line.mean()))),
            )
        )
    return out


def nearest_peak_tracking(steady):
    """Median error to the nearest peak, RSTach and flight-mean constant, Hz. Post hoc."""
    out = []
    for flight, rows in steady.items():
        if not rows:
            continue
        mean = np.mean([r["acc_line"] for r in rows])
        constant = np.median([np.abs(peaks(r) - mean).min() for r in rows])
        error = np.median([r["e_peak_RSTach_A"] for r in rows])
        out.append((flight[7:10], round(float(error), 2), round(float(constant), 2)))
    return out


def analyze():
    """All tables, as a dict."""
    rng = np.random.default_rng(1)
    rows = moving_windows()
    flights = sorted({r["flight"] for r in rows})
    moving, steady = by_flight(rows, flights), by_flight(steady_windows(), flights)
    windows = [r for f in flights for r in steady[f]]
    far = [r for r in windows if r["e_line_RSTach_A"] > 1]
    slope = [r["RSTach_A"] * READOUT for r in windows]
    return {
        "moving_within5_mean_over_flights_with_boot95": {
            name: moving_table(moving, group, rng) for name, group in flight_groups(flights).items()
        },
        "A_vs_B_12_RATM_flights": compare_modes(
            moving, steady, [f for f in flights if "trackRATM" in f], rng
        ),
        "steady: windows > 1 Hz from the strongest line": dict(
            n=len(far),
            of=len(windows),
            within_1Hz_of_another_peak=sum(r["e_peak_RSTach_A"] < 1 for r in far),
        ),
        "steady row slope f*Tr (cycles), mean and sd": [
            float(np.mean(slope)),
            float(np.std(slope)),
        ],
        "POSTHOC single-peak windows: flight, n, r, median error, own-mean error": (
            single_peak_tracking(steady)
        ),
        "POSTHOC nearest-peak error: flight, RSTach, flight-mean constant": (
            nearest_peak_tracking(steady)
        ),
    }


def print_moving(tables):
    """Print the means and intervals of the moving windows for every group of flights."""
    print("Moving windows within 5 Hz of a guided track, %, mean over flights (95 % interval)")
    print(f"{'':20s}" + "".join(f"{m:>19s}" for m in (*METHODS, "chance")))
    for name, table in tables.items():
        cells = [table[m] for m in (*METHODS, "chance")]
        text = [f"{100 * m:.1f} ({100 * lo:.1f}-{100 * hi:.1f})" for m, lo, hi, _ in cells]
        print(f"{name:20s}" + "".join(f"{t:>19s}" for t in text))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=RESULTS, help="output folder")
    args = parser.parse_args()
    out = analyze()
    print("Computed after the held-out result was known.\n")
    print_moving(out["moving_within5_mean_over_flights_with_boot95"])
    for key, value in list(out.items())[1:]:
        print(f"\n{key}")
        for item in value.items() if isinstance(value, dict) else value:
            print("  ", item)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "heldout_analysis.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\nWritten to {path}")


if __name__ == "__main__":
    main()
