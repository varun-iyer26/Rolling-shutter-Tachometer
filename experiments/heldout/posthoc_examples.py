"""Post hoc: spectra and speed tracks of four example windows, used in the paper's figures.

    python posthoc_examples.py

The four classes were defined after the held-out result was known. In each class the window of
median evidence is taken, so the choice within a class is not free. It needs the sensor files,
the tracks and the estimates. The output goes to results/examples in the data folder: for each
window the spectra (*_spectrum.csv), the speed track within 5 s of it (*_track.csv), and the rules
and values in examples.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from rstach_frozen.baselines import Baselines, spectrum
from rstach_frozen.core import Flight
from rstach_frozen.paths import RESULTS, SETTINGS, estimate_file, track_file
from rstach_frozen.reference import Reference
from rstach_frozen.track_freq import FREQUENCIES
from window_tables import guided, read_table

LENGTH = 0.5  # window length, s


def _good_steady(r):
    return r["steady"] and r["called"] and r["errtruth_RSTach_A"] < 1


def _good_moving(r):
    return (
        not r["steady"]
        and r["called"]
        and r["err_RSTach_A"] < 3
        and r["speed_px_s"] > 300
        and r["err_constant"] > 20
        and abs(r["chirp"]) > 60
    )


def _borderline(r):
    return not r["steady"] and 15 < r["evidence"] < 18 and 4 < r["err_RSTach_A"] < 10


def _failed(r):
    return not r["steady"] and r["called"] and r["err_RSTach_A"] > 30 and r["cmd_mean"] > 300


CLASSES = {
    "good_steady": (_good_steady, "steady, called, error < 1 Hz: median evidence"),
    "good_moving": (
        _good_moving,
        "moving > 300 px/s, called, error < 3 Hz, > 20 Hz from the constant guess, "
        "chirp > 60 Hz/s: median evidence",
    ),
    "borderline": (
        _borderline,
        "moving, evidence just above the call threshold, error 4-10 Hz: median evidence",
    ),
    "failed": (
        _failed,
        "moving, called, error > 30 Hz, commanded speed > 300 Hz: median evidence",
    ),
}
TRACK_COLUMNS = {
    "t": "t_s",
    "RSTach_A": "video_track_hz",
    "RSTach_A_window": "video_window_hz",
    "chirp": "chirp_hz_s",
    "evidence": "evidence",
    "called": "called",
    "rowline": "rowline_hz",
    "speed_px_s": "speed_px_s",
    **{f"guided{j}": f"guided{j}_hz" for j in range(4)},
    **{f"cmd{j}": f"command{j}_hz" for j in range(4)},
}


def write_spectra(row, settings, path):
    """Evidence, row-line spectrum and accelerometer spectrum of one window."""
    flight, t = row["flight"], row["t"]
    start, stop = t - LENGTH / 2, t + LENGTH / 2
    estimates = np.load(estimate_file("A", flight))
    i = int(np.abs(estimates["t"] - t).argmin())
    F = Flight(track_file(flight), flight, readout=settings["Tr_ms"] * 1e-3)
    rowline = Baselines(F, settings["constant_hz"]).series["rowline"]
    lines = spectrum(*rowline, start, stop, FREQUENCIES)
    power = accelerometer_power(flight, t)
    with open(path, "w") as f:
        f.write(
            "f_hz,rstach_log_evidence_best_chirp,rowline_power_norm,"
            "accelerometer_power_norm_folds_at_250\n"
        )
        for values in zip(
            FREQUENCIES, estimates["Emax_f"][i], lines / lines.max(), power / power.max()
        ):
            f.write("{:.0f},{:.3f},{:.4f},{:.4f}\n".format(*values))


def accelerometer_power(flight, t):
    """Accelerometer power in the window centered at t (s) at the trial frequencies."""
    reference = Reference(flight, np.load(track_file(flight))["ts"][0])
    g = (reference.t >= t - LENGTH / 2) & (reference.t < t + LENGTH / 2)
    x = reference.acc[g] - reference.acc[g].mean(0)
    taper = np.hanning(g.sum())[:, None]
    phase = np.outer(FREQUENCIES, reference.t[g] - t)
    return (np.abs(np.exp(-2j * np.pi * phase) @ (x * taper)) ** 2).sum(1)


def write_track(rows, path):
    """Estimates and references of consecutive windows."""
    with open(path, "w") as f:
        f.write(",".join(TRACK_COLUMNS.values()) + "\n")
        for r in rows:
            cells = [f"{r[k]:.3f}" if k == "t" else f"{r[k]:.4g}" for k in TRACK_COLUMNS]
            f.write(",".join(cells) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=RESULTS / "examples", help="output folder")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    settings = json.loads(SETTINGS.read_text())
    windows = [r for r in read_table("heldout_windows05") if r["air"]]
    chosen = {}
    for name, (belongs, rule) in CLASSES.items():
        candidates = sorted(filter(belongs, windows), key=lambda r: r["evidence"])
        row = candidates[len(candidates) // 2]
        near = [r for r in windows if r["flight"] == row["flight"] and abs(r["t"] - row["t"]) < 5]
        write_spectra(row, settings, args.output / f"{name}_spectrum.csv")
        write_track(near, args.output / f"{name}_track.csv")
        chosen[name] = dict(
            rule=rule,
            candidates=len(candidates),
            flight=row["flight"],
            t=row["t"],
            video_hz=row["RSTach_A"],
            error_hz=row["err_RSTach_A"],
            evidence=row["evidence"],
            speed_px_s=row["speed_px_s"],
            cmd_mean_hz=row["cmd_mean"],
            guided=guided(row).tolist(),
        )
        print(
            f"{name}: {row['flight']} at {row['t']:.2f} s, video {row['RSTach_A']:.1f} Hz, "
            f"error {row['err_RSTach_A']:.1f} Hz (one of {len(candidates)} windows)"
        )
    (args.output / "examples.json").write_text(json.dumps(chosen, indent=1))
    print(f"Written to {args.output}")


if __name__ == "__main__":
    main()
