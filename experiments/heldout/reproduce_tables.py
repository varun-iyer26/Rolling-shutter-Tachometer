"""Recompute the held-out numbers quoted in the paper from the published result files.

    python reproduce_tables.py
    python reproduce_tables.py --strict    # exit with status 1 if a number differs

Only files in experiments/heldout/results are read: the tables of 0.5 s and 1 s windows, the flight
tables, and one stored analysis file. Each value is printed beside the one in the paper, rounded in
the same way, and marked OK or DIFFERENT.

A window counts as within 0.5 Hz only if its error is below 0.5 Hz. Estimates and accelerometer
peaks both lie on a 0.05 Hz grid, so errors of exactly 0.5 Hz occur, and the rounded values in the
tables decide these correctly. In heldout_summary.json the comparison was made before rounding,
where floating-point noise counts some of them as hits (106 instead of 103 windows for RSTach).
"""

import argparse
import json
import sys

import numpy as np
from analysis import by_flight, moving_table, share
from rstach_frozen.paths import PUBLISHED
from run_score import sign_test
from window_tables import fixed_exposure, moving_windows, peaks, read_table, steady_windows

METHODS = {
    "RSTach_A": "RSTach",
    "rowline": "row lines",
    "rowband": "row bands",
    "frame_unfolded": "frame rate",
    "constant": "constant guess",
}

# Median error to the nearest peak (Hz), windows within 0.5 and 3 Hz of it, median error to the
# strongest line (Hz), windows within 0.5 Hz of it, for the 131 steady windows.
PAPER_STEADY = {
    "RSTach_A": (0.20, 103, 131, 0.70, 58),
    "rowline": (0.20, 109, 124, 0.45, 68),
    "rowband": (0.25, 102, 119, 0.70, 60),
    "frame_unfolded": (2.10, 47, 71, 19.26, 24),
    "constant": (1.33, 39, 105, 13.08, 4),
}
# Mean over flights of the share of moving windows within 5 Hz, its 95 % interval (%), and the
# number of flights in which RSTach is higher.
PAPER_MOVING = {
    "RSTach_A": (32.3, 25.9, 39.0, None),
    "rowline": (13.7, 9.0, 19.3, 24),
    "rowband": (10.3, 7.7, 13.2, 24),
    "frame_unfolded": (19.8, 16.0, 23.9, 21),
    "constant": (24.1, 19.1, 29.2, 18),
    "chance": (16.4, 13.3, 19.7, 24),
}

NOT_RECOMPUTED = (
    "2 of 26 motors-off development windows called, and the call threshold set for 80 % of called "
    "development windows within 10 Hz: the window tables of the development flights are not "
    "published. The evaluation plan states both values.",
    "Fixed readout time of -7.25 ms, the median over the development flights: it needs their "
    "tracks (run_tracks.py, readout.estimate_readout).",
    "Readout times estimated from each held-out video: they need the tracks (run_heldout.py B). "
    "The values above come from the stored file posthoc_tables.json.",
)


class Report:
    """Prints each computed value beside the paper's and counts the differences."""

    def __init__(self):
        self.checked = self.different = 0

    def section(self, title):
        print(f"\n{title}\n{'':58s}{'computed':>10s}{'paper':>10s}")

    def check(self, name, value, paper, decimals=0):
        """Compare after rounding to the number of decimals printed in the paper."""
        a, b = f"{value:.{decimals}f}", f"{paper:.{decimals}f}"
        self.checked += 1
        self.different += a != b
        print(f"{name:58s}{a:>10s}{b:>10s}  {'OK' if a == b else 'DIFFERENT'}")


def shuffled_steady_hits(steady, limit):
    """Expected number of hits if every window gets the answer of a random other window.

    The other window comes from the same flight. The expectation is exact, not simulated.
    """
    total = 0.0
    for rows in by_flight(steady, sorted({r["flight"] for r in steady})).values():
        for row in rows:
            others = [r["RSTach_A"] for r in rows if r is not row]
            total += np.mean([np.abs(f - peaks(row)).min() < limit for f in others])
    return total


def check_steady(report, steady):
    """Table 2, left part, and the text on steady flight."""
    report.section("Steady flight, windows of 1 s")
    report.check("windows", len(steady), 131)
    report.check("flights with steady windows", len({r["flight"] for r in steady}), 6)
    for key, name in METHODS.items():
        peak = np.array([r["e_peak_" + key] for r in steady])
        line = np.array([r["e_line_" + key] for r in steady])
        paper = PAPER_STEADY[key]
        report.check(f"{name}: median error, nearest peak, Hz", np.median(peak), paper[0], 2)
        report.check(f"{name}: within 0.5 Hz of a peak", (peak < 0.5).sum(), paper[1])
        report.check(f"{name}: within 3 Hz of a peak", (peak < 3).sum(), paper[2])
        report.check(f"{name}: median error, strongest line, Hz", np.median(line), paper[3], 2)
        report.check(f"{name}: within 0.5 Hz of the strongest line", (line < 0.5).sum(), paper[4])
    report.check("chance: within 0.5 Hz of a peak", shuffled_steady_hits(steady, 0.5), 21)
    report.check("chance: within 3 Hz of a peak", shuffled_steady_hits(steady, 3), 89)
    report.check("median number of peaks", np.median([len(peaks(r)) for r in steady]), 4)
    far = [r for r in steady if r["e_line_RSTach_A"] > 1]
    near = sum(r["e_peak_RSTach_A"] < 1 for r in far)
    report.check("RSTach: more than 1 Hz from the strongest line", len(far), 63)
    report.check("  of these, within 1 Hz of another peak", near, 55)
    missed = sum(r["e_peak_rowline"] > 3 for r in steady)
    report.check("row lines: errors above 3 Hz", missed, 7)


def check_steady_criteria(report, flights):
    """Primary criterion for steady flight and the stricter tracking criterion."""
    report.section("Steady flight, median error by flight")
    rows = [o for o in flights if o["n_steady"] >= 5]
    ratio = np.array([o["med_line_RSTach_A"] / o["med_line_constant"] for o in rows])
    own = np.array([o["med_line_RSTach_A"] / o["med_line_own_mean"] for o in rows])
    report.check("RSTach / constant guess, median over flights", np.median(ratio), 0.17, 2)
    report.check("flights in which RSTach is better", (ratio < 1).sum(), 5)
    report.check("flights in which both are equal", (ratio == 1).sum(), 1)
    report.check("RSTach / constant at the flight's mean, median", np.median(own), 0.55, 2)
    report.check("flights in which RSTach is better", (own < 1).sum(), 3)
    correlation = np.median([o["r_RSTach_A"] for o in rows])
    report.check("within-flight correlation, median", correlation, 0.45, 2)


def check_moving(report, moving, half_second, flights, development):
    """Table 2, right part, and the text on moving flight."""
    report.section("Moving flight, windows of 0.5 s, mean over flights, %")
    names = sorted({r["flight"] for r in moving})
    report.check("flights", len(names), 24)
    table = moving_table(by_flight(moving, names), names, np.random.default_rng(1))
    for key, name in (METHODS | {"chance": "chance"}).items():
        mean, lower, upper, wins = PAPER_MOVING[key]
        for label, value, paper in zip(
            ("within 5 Hz", "  lower limit", "  upper limit"), table[key], (mean, lower, upper)
        ):
            report.check(f"{name}: {label}", 100 * value, paper, 1)
        if wins:
            other = "chance5" if key == "chance" else "mov5_" + key
            higher = sum(o["mov5_RSTach_A"] > o[other] for o in flights)
            report.check("  flights in which RSTach is higher", higher, wins)
    wins = sum(o["mov5_RSTach_A"] > o["mov5_constant"] for o in flights)
    p = sign_test(wins, len(flights))
    report.check("sign test against the constant guess, p", p, 0.011, 3)
    alone = 100 * np.mean([o["mov5_RSTach_A_window"] for o in flights])
    report.check("RSTach without the speed track: within 5 Hz", alone, 33.6, 1)
    report.check("windows called", 100 * table["called"][0], 40)
    report.check("called windows within 5 Hz", 100 * table["called_within5"][0], 52)
    report.check("called windows within 10 Hz", 100 * table["called_within10"][0], 67)
    wins = sum(o["mov5_RSTach_A"] > o["mov5_constant"] for o in development)
    report.check("development flights above the constant guess", wins, 7)

    # The paper gives no limit for "motors off". Below 10 Hz the commanded speed is zero apart from
    # the lag of the command model, and the next windows are at 30 Hz, while the motors spin up.
    off = [r for r in half_second if not r["air"] and r["cmd_mean"] < 10]
    most = max(sum(r["flight"] == f for r in off) for f in {r["flight"] for r in off})
    report.check("windows with the motors off", len(off), 31)
    report.check("  of these, called", sum(r["called"] for r in off), 0)
    report.check("  of these, from one flight", most, 23)


def check_conditions(report, moving, half_second, flights):
    """Dependence on image speed, exposure and commanded speed, and errors of the reference."""

    def percent(rows, method="RSTach_A"):
        return 100 * share(r["err_" + method] < 5 for r in rows)

    report.section("Moving flight by condition, within 5 Hz, %")
    slow = [r for r in moving if r["speed_px_s"] < 100]
    fast = [r for r in moving if r["speed_px_s"] >= 1000]
    report.check("image speed below 100 px/s", percent(slow), 54)
    report.check("image speed above 1000 px/s", percent(fast), 11)
    fixed = [o["mov5_RSTach_A"] for o in flights if fixed_exposure(o["flight"])]
    automatic = [o for o in flights if not fixed_exposure(o["flight"])]
    auto_share = np.mean([o["mov5_RSTach_A"] for o in automatic])
    auto_constant = np.mean([o["mov5_constant"] for o in automatic])
    report.check("fixed exposure, 12 flights (post hoc)", 100 * np.mean(fixed), 41)
    report.check("automatic exposure, 12 flights (post hoc)", 100 * auto_share, 24)
    report.check("  constant guess on the same flights", 100 * auto_constant, 24)
    quick = [r for r in moving if r["cmd_mean"] >= 300]
    report.check("commanded speed of 300 Hz and above", percent(quick), 10)

    report.section("Steady 0.5 s windows of the six autonomous flights (post hoc)")
    steady = [r for r in half_second if r["air"] and r["steady"] and r["flight"][9] == "a"]
    far = [r for r in steady if r["err_RSTach_A"] > 5]
    near = share(r["errtruth_RSTach_A"] < 1 for r in far)
    report.check("windows", len(steady), 573)
    report.check("guided tracks more than 5 Hz from the video", len(far), 126)
    report.check("  of these, a peak within 1 Hz of the video, %", 100 * near, 85)


def check_own_readout(report, steady, flights):
    """Repeat of the twelve race-track flights with the readout time from their own video."""
    report.section("Readout time from each flight's own video, 12 race-track flights")
    track = [o for o in flights if o["flight"].endswith("trackRATM")]
    for key, label, paper in (("B", "own", 18.7), ("A", "fixed", 19.5)):
        value = 100 * np.mean([o["mov5_RSTach_" + key] for o in track])
        report.check(f"{label} readout time: moving windows within 5 Hz, %", value, paper, 1)
    error = [r["e_peak_RSTach_B"] for r in steady]
    report.check("own readout time: steady windows within 3 Hz", (np.array(error) < 3).sum(), 131)
    stored = json.loads((PUBLISHED / "posthoc_tables.json").read_text())
    times = np.array([v for k, v in stored.items() if k.startswith("Tr ")])
    report.check("stored readout times: smallest magnitude, ms", times[:, 0].max(), -6.6, 1)
    report.check("stored readout times: largest magnitude, ms", times[:, 0].min(), -8.5, 1)
    largest = 100 * np.abs(times[:, 0] / -7.25 - 1).max()
    report.check("largest difference from the fixed value, %", largest, 17)
    report.check("widest 95 % interval, ms", (times[:, 2] - times[:, 1]).max(), 4.6, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--strict", action="store_true", help="fail if a number differs")
    args = parser.parse_args()
    half_second = read_table("heldout_windows05")
    flights, development = read_table("heldout_flights"), read_table("dev_flights")
    moving, steady = moving_windows(), steady_windows()
    report = Report()
    check_steady(report, steady)
    check_steady_criteria(report, flights)
    check_moving(report, moving, half_second, flights, development)
    check_conditions(report, moving, half_second, flights)
    check_own_readout(report, steady, flights)
    print("\nQuoted in the paper but not recomputed from the published files:")
    for text in NOT_RECOMPUTED:
        print(f"- {text}")
    print(f"\n{report.checked} values checked, {report.different} different from the paper")
    if args.strict and report.different:
        sys.exit(1)


if __name__ == "__main__":
    main()
