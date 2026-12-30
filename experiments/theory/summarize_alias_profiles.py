"""Summarize the recorded alias profiles (sections "Alias Selection" and "Ablation Study").

    python summarize_alias_profiles.py [--out DIR]

Reads the records of ``alias_profiles.py`` and writes ``alias_summary.json``:

Tr_implied_ms
    |S| / f over 30 windows (ms): median, then the 2.5, 25, 75, and 97.5 percentiles.
limits
    Limits on the assumed readout from Eq. (14) (ms): median lower, median upper, range of the
    lower, range of the upper limit over windows.
readout_table
    Columns: assumed readout (ms), windows in which the search selected the true speed, the same
    count from the nearest slope, share of windows in which the nearest slope names the selected
    alias.
collapse_max_rel_dev
    Deviation of the alias profiles from one common curve of slope, over the peak: median and
    maximum.
masks
    For each part of the image: windows, windows in which the true speed beat its aliases,
    expected number for white noise, the same with the noise variance multiplied by 5, 20, and
    50, medians of Lambda, number of displacements, noise (px), overlap with the worst alias, and
    energy lost at the worst alias, and |S| / f of every window (ms).
S_med, S_sd, Lambda_med
    Median and standard deviation of the slope, and median energy.
"""

import numpy as np
from alias_profiles import MASKS, READOUT_GRID, SLOPE_GRID
from core import readout_tolerance
from numerics import parse_results_dir, save_json
from predict_alias_selection import TOLERANCE, load_records
from scipy.stats import norm


def selection_table(records):
    """Selected alias against the alias of nearest slope for every assumed readout."""
    table = []
    for readout in records[0]["pick"]:
        T = float(readout)
        nearest = [
            min((abs(f * T * 1e-3 * sign - r["S"]), f) for f, sign in r["al"])[1] for r in records
        ]
        selected = [r["pick"][readout][0] for r in records]
        line = [r["f"] for r in records]
        table.append(
            [
                readout,
                sum(abs(s - f) < TOLERANCE for s, f in zip(selected, line)),
                sum(abs(a - f) < TOLERANCE for a, f in zip(nearest, line)),
                float(np.mean([abs(a - s) < TOLERANCE for a, s in zip(nearest, selected)])),
            ]
        )
    return table


def collapse_deviation(records):
    """Largest deviation of each alias profile from the energy curve of the line over slope."""
    deviations = []
    for r in records:
        curve = np.array(r["Sprof"])
        for f, sign in r["al"]:
            profile = np.array(r["prof"]["%.2f" % f])
            S = sign * f * READOUT_GRID
            inside = abs(S) <= 3
            difference = np.interp(S[inside], SLOPE_GRID, curve) - profile[inside]
            deviations.append(np.abs(difference).max() / curve.max())
    return [float(np.median(deviations)), float(max(deviations))]


def mask_summary(records):
    """Counts and white-noise expectations for one part of the image."""
    selected = [abs(r["pick"]["-7.5"][0] - r["f"]) < TOLERANCE for r in records]
    lost = []
    overlap = []
    for r in records:
        shares = [v / r["Lambda"] for a, v in r["keep"].items() if abs(float(a) - r["f"]) > 3]
        lost.append(r["Lambda"] * (1 - max(shares)))
        overlap.append(max(shares))
    lost = np.array(lost)
    expected = [float(norm.cdf(0.5 * np.sqrt(lost / x)).sum()) for x in (1, 5, 20, 50)]
    medians = [float(np.median([r[key] for r in records])) for key in ("Lambda", "n", "sig")]
    return [
        len(records),
        sum(selected),
        *expected,
        *medians,
        float(np.median(overlap)),
        float(np.median(lost)),
        [float(-r["S"] / r["f"] * 1e3) for r in records],
    ]


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    records = load_records()
    full = [r for r in records if r["mask"] == "all"]
    S, f, F, Lambda = (np.array([r[key] for r in full]) for key in ("S", "f", "F", "Lambda"))
    result = {}

    readout = -S / f * 1e3
    result["Tr_implied_ms"] = [
        float(np.median(-S / f) * 1e3),
        *np.percentile(readout, [2.5, 25, 75, 97.5]).tolist(),
    ]
    low, high = (-S / f * ratio * 1e3 for ratio in readout_tolerance(f, F))
    result["limits"] = [
        float(x)
        for x in (np.median(low), np.median(high), low.min(), low.max(), high.min(), high.max())
    ]
    result["readout_table"] = selection_table(full)
    result["collapse_max_rel_dev"] = collapse_deviation(full)
    result["masks"] = {
        name: mask_summary([r for r in records if r["mask"] == name]) for name in MASKS
    }
    result["S_med"] = float(np.median(-S))
    result["S_sd"] = float(S.std())
    result["Lambda_med"] = float(np.median(Lambda))

    print("windows:", len(full))
    print("|S| / f (ms), median and percentiles:", np.round(result["Tr_implied_ms"], 2))
    print("limits of Eq. (14) (ms):", np.round(result["limits"], 2))
    print("assumed readout (ms) | search | nearest slope | agreement of the alias")
    agreed = 0
    for row in result["readout_table"]:
        agreed += round(row[3] * len(full))
        print(*row[:3], "%.2f" % row[3])
    print(
        "alias of nearest slope selected:", agreed, "of", len(full) * len(result["readout_table"])
    )
    print("deviation from a common curve, median and maximum:", result["collapse_max_rel_dev"])
    print("mask | windows, true speed, expected for white noise")
    for name, row in result["masks"].items():
        print(name, *row[:2], "%.1f" % row[2])
    save_json(out_dir / "alias_summary.json", result)


if __name__ == "__main__":
    main()
