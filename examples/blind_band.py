"""How much information the default estimator keeps at each rotor speed. SIMULATED tracks.

The estimator sees little near multiples of the frame rate. This script prints the trace of its
reduced 6x6 tone matrix, summed over blocks, relative to the largest value in 180-480 Hz. Beside it
stands the prediction of the paper (D(f) in "Blind Bands and Speed Error"):

    sin^2(pi f / F) chi_1((f - k F) T_b)

with frame rate F, block length T_b and kF the nearest multiple of F.

Usage, with the package installed: python examples/blind_band.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
import helpers  # noqa: E402
from synth import Flight  # noqa: E402

from rstach import path, pathcore  # noqa: E402
from rstach.numerics import distance_to_multiple  # noqa: E402

FREQUENCIES = np.arange(180.0, 481.0, 1.0)


def information_share(fps, readout, seed=5, blocks=24):
    """Information kept at each of FREQUENCIES, relative to the best.

    Parameters
    ----------
    fps : float
        Frame rate, Hz.
    readout : float
        Readout time, s.
    seed : int
    blocks : int
        Number of blocks to add up.

    Returns
    -------
    (frame pairs per block, measured share, predicted share)
    """
    flight = Flight(seed, duration=4.0, jitter=4.5)
    video = helpers.tracks(flight, n=250, fps=fps, readout=readout, vibration=False, seed=seed)
    length = path.block_length(video.fps)
    total = np.zeros(len(FREQUENCIES))
    for b in range(min(blocks, (video.n_frames - 1) // length)):
        block = path.fit_block(video, b * length, b * length + length)
        total += np.trace(pathcore.normal(block, FREQUENCIES)[0], axis1=1, axis2=2)
    return length, total / total.max(), _predicted_share(fps, length)


def _predicted_share(fps, length):
    x = np.pi * distance_to_multiple(FREQUENCIES, fps) * length / fps
    x = np.maximum(x, 1e-3)
    chi_1 = 1 - (np.sin(x) / x) ** 2 - 3 * ((np.sin(x) - x * np.cos(x)) / x**2) ** 2
    share = np.sin(np.pi * FREQUENCIES / fps) ** 2 * chi_1
    return share / share.max()


def ranges_above(share, level):
    """The frequency ranges, as text, in which `share` is at least `level`."""
    edges = np.flatnonzero(np.diff(np.r_[0, (share >= level).astype(int), 0]))
    pairs = zip(edges[::2], edges[1::2])
    return ", ".join(f"{FREQUENCIES[a]:.0f}-{FREQUENCIES[b - 1]:.0f}" for a, b in pairs)


def report(fps, readout):
    length, share, predicted = information_share(fps, readout)
    difference = np.abs(share - predicted).max()
    print(
        f"{fps:.2f} fps, blocks of {length} pairs; "
        f"largest difference from the formula {difference:.2f}"
    )
    multiple = round(300 / fps) * fps if fps < 110 else 3 * fps
    kept = [
        f"{d}: {np.interp(multiple - d, FREQUENCIES, share):.2f}"
        f"/{np.interp(multiple + d, FREQUENCIES, share):.2f}"
        for d in (4, 8, 11, 15, 20, 25, 30)
    ]
    print(f"   Hz below/above {multiple:.0f}: " + "  ".join(kept))
    for level in (0.05, 0.13, 0.5):
        print(f"   at least {100 * level:.0f}% kept: {ranges_above(share, level)} Hz")
    guard = fps / 8
    edge = np.abs(distance_to_multiple(FREQUENCIES, fps) - guard) < 0.6
    clear = [
        f"{k * fps + guard:.0f}-{(k + 1) * fps - guard:.0f}"
        for k in range(1, 8)
        if (k + 1) * fps - guard < 480
    ]
    print(
        f"   guard F/8 = {guard:.1f} Hz: share kept at its edge {share[edge].min():.2f}; "
        f"clear {', '.join(clear)} Hz"
    )


if __name__ == "__main__":
    report(120000 / 1001, 7.5e-3)
    report(100.0, 8e-3)
    report(60000 / 1001, 8e-3)
