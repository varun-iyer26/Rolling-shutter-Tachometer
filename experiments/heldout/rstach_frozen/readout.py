"""Signed readout time of the rolling shutter from the video alone.

Camera rotation is continuous from the last row of one frame to the first row of the next. The
smooth rotation spline therefore fits the tracks best when every row has its true capture time. The
search uses no gyroscope, no tone and no assumed rotor speed.
"""

import numpy as np

from .core import fit_ego, make_window


def _cost(F, readout, windows, dk, max_points):
    """Robust spline residual of every window for one assumed readout time (arbitrary unit)."""
    F.readout = readout
    cost = np.full(len(windows), np.nan)
    for i, (start, stop) in enumerate(windows):
        w = make_window(F, start, stop, segment=0.125, max_points=max_points)
        if w is None or w.points < 40:
            continue
        try:
            fit_ego(w, dk, q=2, iterations=2)
        except np.linalg.LinAlgError:
            continue
        # Log of a Student-t likelihood with 3 degrees of freedom and a scale of 0.05 px.
        cost[i] = np.log1p((w.residual**2).sum(1) / 3 / 0.05**2).mean() * 1000
    return cost


def estimate_readout(
    F,
    n_windows=24,
    length=0.25,
    dk=1 / 120,
    max_points=120,
    coarse=np.arange(-10, 10.1, 2.5) * 1e-3,
    step=1e-3,
    n_bootstrap=200,
    start=0.5,
    seed=0,
):
    """Readout time of one flight.

    The cost is computed on a coarse grid, then within 3 ms of the best value in steps of 1 ms, and
    a parabola gives the minimum.

    Parameters
    ----------
    F : core.Flight
    n_windows : int
        Number of windows, spread evenly over the flight.
    length : float
        Window length, s.
    dk : float
        Knot spacing of the rotation spline, s.
    max_points : int
        Thin the tracks to about this many per frame.
    coarse : array
        First grid of readout times, s.
    step : float
        Step of the second grid, s.
    n_bootstrap : int
        Resamplings of the windows for the interval.
    start : float
        Start of the first window, s.
    seed : int

    Returns
    -------
    readout : float
        Readout time from the top to the bottom row, s. Negative if the bottom row is read first.
    interval : [2]
        95 % bootstrap interval over windows, s.
    profile : tuple
        Coarse grid (s), cost above its minimum, number of windows used.
    """
    original = F.readout
    end = F.frame_time[-1] - 1.0
    windows = [(a, a + length) for a in np.linspace(start, end - length, n_windows)]
    cost = np.array([_cost(F, x, windows, dk, max_points) for x in coarse])
    ok = np.isfinite(cost).all(0)
    windows = [w for w, good in zip(windows, ok) if good]
    total = cost[:, ok].sum(1)
    fine = coarse[total.argmin()] + step * np.arange(-3, 4)
    cost = np.array([_cost(F, x, windows, dk, max_points) for x in fine])
    F.readout = original

    def minimum(y):
        i = int(np.clip(y.argmin(), 1, len(fine) - 2))
        a, b, c = y[i - 1 : i + 2]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c > 0 else 0.0
        return fine[i] + step * np.clip(shift, -1, 1)

    rng = np.random.default_rng(seed)
    n = cost.shape[1]
    resampled = [minimum(cost[:, rng.integers(0, n, n)].sum(1)) for _ in range(n_bootstrap)]
    profile = coarse, total - total.min(), len(windows)
    return minimum(cost.sum(1)), np.percentile(resampled, [2.5, 97.5]), profile
