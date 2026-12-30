"""Compute the two input files of make_figures.py that come from the dataset.

    python make_inputs.py [--output FOLDER]

The files are published beside this script, so this is needed only to check them. It reads the
feature tracks of flights 16a and 02a and the sensor files of flight 16a from the data folder (see
experiments/heldout/README.md).

accspec.npz
    F : [131] frequencies, Hz. T : [96] window centers, s after the first video frame.
    S : [131, 96] accelerometer power, summed over three axes (arbitrary unit).
band_measured.txt
    Frequency (Hz) and the information about the tone amplitudes that is left after camera rotation
    and track drift are eliminated, relative to 200 Hz.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "heldout"))
from rstach_frozen.core import Flight, fit_ego, make_window, tone_equations  # noqa: E402
from rstach_frozen.paths import track_file  # noqa: E402
from rstach_frozen.reference import Reference  # noqa: E402

SPECTROGRAM_FLIGHT = "flight-16a-trackRATM"
BAND_FLIGHT = "flight-02a-ellipse"
READOUT = -7.25e-3  # s
BAND_FREQUENCIES = np.array(
    [180, 200, 210, 220, 225, 230, 235, 238, 240, 242, 245, 250, 255, 260, 280, 300, 320, 340]
    + [350, 360],
    float,
)  # Hz


def accelerometer_spectrogram():
    """Spectra of 1 s Hann windows every 0.1 s around the steady example window."""
    stamps = np.load(track_file(SPECTROGRAM_FLIGHT))["ts"]
    reference = Reference(SPECTROGRAM_FLIGHT, stamps[0])
    frequencies, centers = np.arange(160, 225.1, 0.5), np.arange(11.5, 21.01, 0.1)
    spectra = []
    for t in centers:
        g = (reference.t >= t - 0.5) & (reference.t < t + 0.5)
        x = reference.acc[g] - reference.acc[g].mean(0)
        phase = -2j * np.pi * np.outer(frequencies, reference.t[g] - t)
        transform = np.exp(phase) @ (x * np.hanning(g.sum())[:, None])
        spectra.append((np.abs(transform) ** 2).sum(1))
    return dict(F=frequencies, T=centers, S=np.array(spectra).T)


def measured_band(pairs=10, max_speed=100):
    """Trace of the reduced tone matrix on recorded tracks, relative to 200 Hz.

    About 24 blocks of `pairs` frame pairs are spread over the flight. The result is the median over
    the blocks with an image speed below `max_speed` (px/s). Returns it with the number of blocks.
    """
    F = Flight(track_file(BAND_FLIGHT), BAND_FLIGHT, readout=READOUT)
    n_blocks = len(F.frame_time) // pairs
    traces = []
    for b in range(10, n_blocks - 2, max(1, n_blocks // 24)):
        start, stop = F.frame_time[b * pairs], F.frame_time[b * pairs + pairs]
        w = make_window(F, start - 1e-4, stop + F.period / 2, segment=1.0, max_points=250)
        if w is None or w.speed >= max_speed:
            continue
        fit_ego(w, 1 / 240 if w.speed > 200 else 1 / 120, q=2)
        w.tm = (start + stop) / 2
        A, _ = tone_equations(w, BAND_FREQUENCIES)
        traces.append(np.trace(A, axis1=1, axis2=2))
    traces = np.array(traces)
    at_200 = traces[:, BAND_FREQUENCIES == 200]
    return np.median(traces / at_200, 0), len(traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=HERE / "output", help="output folder")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / "accspec.npz", **accelerometer_spectrogram())
    band, count = measured_band()
    np.savetxt(
        args.output / "band_measured.txt",
        np.c_[BAND_FREQUENCIES, band],
        fmt=("%.0f", "%.2f"),
        header=f"flight 02a, {count} blocks below 100 px/s, trace of reduced tone matrix relative "
        "to 200 Hz",
    )
    print(f"accspec.npz and band_measured.txt written to {args.output}")


if __name__ == "__main__":
    main()
