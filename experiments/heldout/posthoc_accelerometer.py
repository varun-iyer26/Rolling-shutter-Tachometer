"""Post hoc: is there accelerometer power where the video reports a tone?

    python posthoc_accelerometer.py

This was chosen after the held-out result was known. For every called moving window it finds the
percentile of the accelerometer power at the video's frequency and rate of change, among all
frequencies from 62 to 468 Hz. Windows counted as right (within 5 Hz of a guided track) and as wrong
are kept apart, and the answer of a random other window gives the null value. It needs the sensor
files and the tracks. The output is results/posthoc_acc.json in the data folder.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from rstach_frozen.paths import RESULTS, track_file
from rstach_frozen.reference import Reference
from window_tables import moving_windows

FREQUENCIES = np.arange(62, 469, 2.0)  # Hz


def chirp_spectrum(reference, t, rate, length=0.5):
    """Accelerometer power at every trial frequency for a tone that changes at `rate` (Hz/s).

    The window is centered at t (s) and has a Hann taper. A cubic is removed from each axis first.
    """
    g = (reference.t >= t - length / 2) & (reference.t < t + length / 2)
    s, x = reference.t[g] - t, reference.acc[g]
    x = x - np.stack([np.polyval(np.polyfit(s, x[:, j], 3), s) for j in range(3)], 1)
    taper = np.hanning(g.sum())[:, None]
    phase = np.outer(FREQUENCIES, s) + 0.5 * rate * s * s
    return (np.abs(np.exp(-2j * np.pi * phase) @ (x * taper)) ** 2).sum(1)


def percentiles():
    """Percentile (0 to 1) of the power at the reported frequency, for each class of window."""
    called = [r for r in moving_windows() if r["called"]]
    rng = np.random.default_rng(0)
    out = {"right": [], "wrong": [], "right_null": [], "wrong_null": []}
    references = {}
    for row in called:
        flight = row["flight"]
        if flight not in references:
            references[flight] = Reference(flight, np.load(track_file(flight))["ts"][0])
        power = chirp_spectrum(references[flight], row["t"], row["chirp"])

        def percentile(f):
            return float((power < np.interp(f, FREQUENCIES, power)).mean())

        name = "right" if row["err_RSTach_A"] < 5 else "wrong"
        out[name].append(percentile(row["RSTach_A"]))
        out[name + "_null"].append(percentile(called[rng.integers(len(called))]["RSTach_A"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=RESULTS, help="output folder")
    args = parser.parse_args()
    out = {
        name: dict(
            n=len(v),
            median_percentile=float(np.median(v)),
            share_above_90th=float(np.mean(np.array(v) > 0.9)),
        )
        for name, v in percentiles().items()
    }
    print("Post hoc: computed after the held-out result was known.")
    print("Accelerometer power at the reported frequency, called moving windows")
    for name, r in out.items():
        print(
            f"{name:11s} {r['n']:5d} windows, median percentile {100 * r['median_percentile']:.0f}"
            f", above the 90th in {100 * r['share_above_90th']:.0f} %"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "posthoc_acc.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"Written to {path}")


if __name__ == "__main__":
    main()
