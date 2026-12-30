"""Post hoc tables: exposure, course, calls, and how strict the steady-flight rule is.

    python posthoc_tables.py

Everything here was chosen after the held-out result was known. It uses the published window tables;
no estimate is changed or run again. The readout times of mode B are added if the estimate files are
in the data folder. The output is results/posthoc_tables.json in the data folder.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from rstach_frozen.paths import HELDOUT_FLIGHTS, RESULTS, estimate_file
from window_tables import (
    fixed_exposure,
    guided,
    moving_windows,
    peaks,
    read_table,
    steady_windows,
)

FEW_PEAKS = 5


def print_steady_flights(flights):
    """Median error to the strongest accelerometer line in each flight with steady windows."""
    print("Steady flight, median error to the strongest line, Hz")
    print("flight windows RSTach row lines constant own mean | RSTach/constant RSTach/own mean")
    for o in flights:
        if o["n_steady"]:
            error, constant, own = (
                o["med_line_" + k] for k in ("RSTach_A", "constant", "own_mean")
            )
            print(
                f"{o['flight'][7:10]:6s} {o['n_steady']:7.0f} {error:6.2f} "
                f"{o['med_line_rowline']:9.2f} {constant:8.2f} {own:8.2f} | "
                f"{error / constant:15.3f} {error / own:15.3f}"
            )


def print_comparisons(flights):
    """Flights in which one column of the flight table is larger than another, with the means."""

    def compare(label, rows, a, b):
        difference = [o[a] - o[b] for o in rows]
        mean_a, mean_b = np.mean([o[a] for o in rows]), np.mean([o[b] for o in rows])
        wins, untied = sum(d > 0 for d in difference), sum(d != 0 for d in difference)
        print(f"{label:45s} {mean_a:.3f} against {mean_b:.3f}, higher in {wins} of {untied} untied")

    track = [o for o in flights if "RATM" in o["flight"]]
    oval = [o for o in flights if "RATM" not in o["flight"]]
    fixed = [o for o in flights if fixed_exposure(o["flight"])]
    automatic = [o for o in flights if not fixed_exposure(o["flight"])]
    print("\nMoving flight, mean over flights of the share of windows within 5 Hz")
    for name, rows in (
        ("fixed exposure", fixed),
        ("automatic exposure", automatic),
        ("race track", track),
        ("ellipse and lemniscate", oval),
        ("the same, automatic exposure", [o for o in oval if o in automatic]),
    ):
        compare(f"{name}: RSTach, constant", rows, "mov5_RSTach_A", "mov5_constant")
        compare(f"{name}: RSTach, chance", rows, "mov5_RSTach_A", "chance5")
    compare("race track: mode A, mode B", track, "mov5_RSTach_A", "mov5_RSTach_B")
    compare("race track: mode B, constant", track, "mov5_RSTach_B", "mov5_constant")
    compare("race track, any alias: A, B", track, "alias5_RSTach_A", "alias5_RSTach_B")
    compare("speed track, separate windows", flights, "mov5_RSTach_A", "mov5_RSTach_A_window")
    compare("within 10 Hz: RSTach, constant", flights, "mov10_RSTach_A", "mov10_constant")
    called = [o for o in flights if np.isfinite(o["called_right5"])]
    compare("called windows: RSTach, constant", called, "called_right5", "called_const5")
    compare("called, within 10 Hz", called, "called_right10", "called_const10")


def print_calls(moving):
    """Calls and errors in moving windows, pooled over flights and split at 300 Hz."""

    def within(rows, method, limit):
        return np.mean([r["err_" + method] < limit for r in rows])

    print("\nMoving windows by mean commanded speed, pooled over flights")
    for name, rows in (
        ("below 300 Hz", [r for r in moving if r["cmd_mean"] < 300]),
        ("300 Hz and above", [r for r in moving if r["cmd_mean"] >= 300]),
    ):
        called = [r for r in rows if r["called"]]
        print(
            f"{name:17s} {len(rows)} windows, within 5 Hz: RSTach {within(rows, 'RSTach_A', 5):.3f}"
            f", constant {within(rows, 'constant', 5):.3f}; {len(called)} called, of these "
            f"{within(called, 'RSTach_A', 5):.3f} within 5 Hz and "
            f"{within(called, 'RSTach_A', 10):.3f} within 10 Hz"
        )
    called = [r for r in moving if r["called"]]
    print(
        f"called: {len(called)} of {len(moving)} windows, "
        f"{sum(r['err_RSTach_A'] >= 5 for r in called)} wrong by 5 Hz or more, "
        f"{sum(r['err_RSTach_A'] >= 10 for r in called)} by 10 Hz or more"
    )
    grid = np.arange(62, 468, 0.1)
    accepted = [(np.abs(grid[:, None] - guided(r)).min(1) < 5).sum() * 0.1 for r in moving]
    spread = [np.ptp(guided(r)) for r in moving]
    print(f"median width of the bands accepted by the 5 Hz rule: {np.median(accepted):.1f} Hz")
    print(f"median spread of the four guided tracks: {np.median(spread):.1f} Hz")


def print_peak_counts(steady):
    """Number of accelerometer peaks within 10 dB of the strongest."""
    count = np.array([len(peaks(r)) for r in steady])
    lower, upper = np.percentile(count, [25, 75])
    print(
        f"\nAccelerometer peaks per steady window: median {np.median(count):g}, quartiles "
        f"{lower:g} and {upper:g}, maximum {count.max()}; {(count > 10).sum()} of {len(count)} "
        f"windows have more than 10 and {(count > 20).sum()} more than 20"
    )


def nearest_peak_rule(steady):
    """How often different answers fall near one of the accepted accelerometer peaks.

    Returns, for every kind of answer, the share of windows within 0.5, 1 and 3 Hz of a peak, in all
    steady windows and in those with at most five peaks, and the median error in Hz.
    """
    rng = np.random.default_rng(0)
    accepted = [peaks(r) for r in steady]
    few = [len(p) <= FEW_PEAKS for p in accepted]
    answers = [r["RSTach_A"] for r in steady]
    lo, hi = min(answers), max(answers)

    def errors(f, p):
        return np.abs(np.asarray(f)[:, None] - p).min(1)

    def others(row):
        same = [r for r in steady if r["flight"] == row["flight"] and r is not row]
        return [r["RSTach_A"] for r in same]

    table = {
        "uniform 150-249 Hz (search band of the reference)": [
            errors(rng.uniform(150, 249, 4000), p) for p in accepted
        ],
        f"uniform {lo:.0f}-{hi:.0f} Hz (range of the RSTach answers)": [
            errors(rng.uniform(lo, hi, 4000), p) for p in accepted
        ],
        "RSTach answers moved to other steady windows of the same flight": [
            errors(others(r), p) for r, p in zip(steady, accepted)
        ],
    }
    for m in ("RSTach_A", "RSTach_B", "rowline", "rowband", "constant"):
        table[m] = [np.array([r["e_peak_" + m]]) for r in steady]

    out = {}
    for name, rows in table.items():
        out[name] = {}
        for h in (0.5, 1, 3):
            hit = [(e < h).mean() for e in rows]
            hit_few = [x for x, is_few in zip(hit, few) if is_few]
            out[name][f"<{h}"] = [round(float(np.mean(hit)), 3), round(float(np.mean(hit_few)), 3)]
        out[name]["median error"] = round(float(np.median([np.median(e) for e in rows])), 2)
    print("\nShare of steady windows within 0.5, 1 and 3 Hz of an accelerometer peak")
    print(f"(in brackets: the {sum(few)} windows with at most {FEW_PEAKS} peaks)")
    for name, row in out.items():
        cells = "  ".join(f"{row[f'<{h}'][0]:.3f} ({row[f'<{h}'][1]:.3f})" for h in (0.5, 1, 3))
        print(f"{name:64s} {cells}  median error {row['median error']:.2f} Hz")
    return out


def readout_times():
    """Readout time (ms) with its 95 % interval for every flight with a mode B estimate."""
    out = {}
    for flight in sorted(HELDOUT_FLIGHTS):
        path = estimate_file("B", flight)
        if path.exists():
            data = np.load(path)
            # The trailing dash is part of the key in the published file.
            out[f"Tr {flight[7:10]}-"] = [float(data["Tr"]) * 1e3, *(data["Tr_ci"] * 1e3)]
    if not out:
        print("\nNo mode B estimates in the data folder, so the readout times are left out.")
        return out
    print("\nReadout time from each flight's own video, ms (95 % interval)")
    for key, (value, lower, upper) in out.items():
        print(f"{key[3:6]} {value:.2f} ({lower:.2f} to {upper:.2f})")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=RESULTS, help="output folder")
    args = parser.parse_args()
    flights, moving, steady = read_table("heldout_flights"), moving_windows(), steady_windows()
    print("Post hoc: computed after the held-out result was known.\n")
    print_steady_flights(flights)
    print_comparisons(flights)
    print_calls(moving)
    print_peak_counts(steady)
    out = nearest_peak_rule(steady) | readout_times()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "posthoc_tables.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nWritten to {path}")


if __name__ == "__main__":
    main()
