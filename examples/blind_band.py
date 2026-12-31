"""How much information the default estimator keeps at each rotor speed. SIMULATED tracks.

The estimator sees little near multiples of the frame rate. This script measures the information
it keeps as the trace of its reduced 6x6 tone matrix, summed over blocks, relative to the largest
value in 180-480 Hz. It compares the result with two predictions:

formula
    D(f) of the paper ("Blind Bands and Speed Error"),

        sin^2(pi f / F) chi_1((f - k F) T_b)

    with frame rate F, block length T_b and kF the nearest multiple of F. It covers the difference
    of two frames and the line removed from every track. It leaves out the spline that the
    estimator fits to the camera rotation.
with spline
    The same two steps and the spline, by least squares on ideal tracks.

The spline has 120 knots/s, or 240 in fast motion, and takes up part of the vibration. The formula
is therefore too high at the lower speeds, most of all at low frame rates.

Usage, with the package installed: python examples/blind_band.py
"""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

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
    length : int
        Frame pairs per block.
    measured, formula, with_spline : arrays
        Share kept by the estimator, and the two predictions described at the top of this file.
    """
    flight = Flight(seed, duration=4.0, jitter=4.5)
    video = helpers.tracks(flight, n=250, fps=fps, readout=readout, vibration=False, seed=seed)
    length = path.block_length(video.fps)
    measured, with_spline = np.zeros((2, len(FREQUENCIES)))
    by_knot_spacing = {}
    for b in range(min(blocks, (video.n_frames - 1) // length)):
        block = path.fit_block(video, b * length, b * length + length)
        measured += np.trace(pathcore.normal(block, FREQUENCIES)[0], axis1=1, axis2=2)
        if block.dk not in by_knot_spacing:
            by_knot_spacing[block.dk] = _energy_after_spline(fps, readout, length, block.dk)
        with_spline += by_knot_spacing[block.dk]
    formula = _formula(fps, length)
    return length, *(x / x.max() for x in (measured, formula, with_spline))


def _formula(fps, length):
    x = np.pi * distance_to_multiple(FREQUENCIES, fps) * length / fps
    x = np.maximum(x, 1e-3)
    chi_1 = 1 - (np.sin(x) / x) ** 2 - 3 * ((np.sin(x) - x * np.cos(x)) / x**2) ** 2
    return np.sin(np.pi * FREQUENCIES / fps) ** 2 * chi_1


def _energy_after_spline(fps, readout, length, knot_spacing, rows=60):
    """Energy of a unit tone left in one block after the line per track and the rotation spline.

    Ideal tracks: one axis, every row followed through the whole block, equal weights.
    """
    pair = np.arange(length)
    t0 = (pair[:, None] / fps + (np.arange(rows) + 0.5) / rows * readout).ravel()
    t1 = t0 + 1 / fps
    n_knots = int(np.ceil(t1.max() / knot_spacing)) + 8
    knots = knot_spacing * (np.arange(n_knots) - 3)
    line = np.linalg.qr(np.stack([np.ones(length), pair - pair.mean()], 1))[0]

    def without_line(x):
        x = x.reshape(length, rows, -1)
        fitted = np.einsum("ia,ja,jrk->irk", line, line, x)
        return (x - fitted).reshape(length * rows, -1)

    def spline(t):
        return BSpline.design_matrix(t, knots, 3).toarray()

    def tone(t):
        return np.exp(2j * np.pi * np.outer(t, FREQUENCIES))

    U, s, _ = np.linalg.svd(without_line(spline(t1) - spline(t0)), full_matrices=False)
    U = U[:, s > 1e-3 * s[0]]  # leave out what the lines already remove
    left = without_line(tone(t1) - tone(t0))
    return (np.abs(left) ** 2).sum(0) - (np.abs(U.T @ left) ** 2).sum(0)


def ranges_above(share, level):
    """The frequency ranges, as text, in which `share` is at least `level`."""
    edges = np.flatnonzero(np.diff(np.r_[0, (share >= level).astype(int), 0]))
    pairs = zip(edges[::2], edges[1::2])
    return ", ".join(f"{FREQUENCIES[a]:.0f}-{FREQUENCIES[b - 1]:.0f}" for a, b in pairs)


def report(fps, readout):
    length, share, *predictions = information_share(fps, readout)
    print(f"{fps:.2f} fps, blocks of {length} pairs")
    for name, predicted in zip(("formula", "with spline"), predictions):
        difference = np.abs(share - predicted)
        worst = difference.argmax()
        print(
            f"   {name:<11}  largest difference {difference[worst]:.2f}, at "
            f"{FREQUENCIES[worst]:.0f} Hz "
            f"({share[worst]:.2f} kept, {predicted[worst]:.2f} predicted)"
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
