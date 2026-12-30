"""Simpler estimators that use the same tracks and windows.

rowband
    Camera rotation from the features in each of 6 bands of rows, then a spectrum of that rotation,
    as in video stabilization (Baker et al. 2010, Gyroflow).
rowline
    Mean displacement of each of 24 groups of rows, then a spectrum, in the style of Zhou (2016).
frame
    One rotation per frame, as for a global shutter. The spectrum ends at half the frame rate, so
    the answer is reported as it is and moved to the alias nearest to a prior frequency.
constant
    Always the mean line of the development flights.
"""

import numpy as np
from numba import njit

from .camera import HEIGHT, jacobian


@njit(cache=True)
def _bands(fr, d, J, band, n, nb, good):
    """Sums of J'J, J'd, one and d over the displacements of every frame pair and row band."""
    A = np.zeros((n, nb, 3, 3))
    g = np.zeros((n, nb, 3))
    c = np.zeros((n, nb))
    m = np.zeros((n, nb, 2))
    for i in range(len(fr)):
        if not good[i]:
            continue
        f, b = fr[i], band[i]
        c[f, b] += 1
        m[f, b] += d[i]
        for k in range(2):
            for a in range(3):
                g[f, b, a] += J[i, k, a] * d[i, k]
                for l in range(3):
                    A[f, b, a, l] += J[i, k, a] * J[i, k, l]
    return A, g, c, m


def band_series(F, n_bands, kind, min_points=4):
    """One sample of the image motion for every frame pair and row band.

    Parameters
    ----------
    F : core.Flight
    n_bands : int
    kind : {"rotation", "displacement"}
    min_points : int
        Features needed for a rotation. A mean displacement needs half as many.

    Returns
    -------
    t : [pairs, n_bands]
        Capture time at the middle of the band, s.
    y : [pairs, n_bands, 3] or [pairs, n_bands, 2]
        Rotation increments (rad) or mean displacements (px).
    ok : [pairs, n_bands]
        Samples with enough features and no dropped frame.
    """
    n = len(F.frame_time) - 1
    d = np.stack([F.x1 - F.x0, F.y1 - F.y0], 1)
    row = (F.y0 + F.y1) / 2
    J = jacobian(F.name, (F.x0 + F.x1) / 2, row)
    good = _inliers(F, d, J, row, n)
    band = np.clip((row / HEIGHT * n_bands).astype(int), 0, n_bands - 1)
    A, g, count, total = _bands(F.frame, d, J, band, n, n_bands, good)
    middle = (np.arange(n_bands) + 0.5) / n_bands - 0.5
    t = (F.frame_time[:-1] + F.frame_time[1:])[:, None] / 2 + middle * F.readout
    if kind == "rotation":
        y = np.linalg.solve(A + 1e-2 * np.eye(3), g[..., None])[..., 0]
        ok = (count >= min_points) & (np.linalg.cond(A + 1e-6 * np.eye(3)) < 1e5)
    else:
        y = total / np.maximum(count, 1)[..., None]
        ok = count >= max(min_points // 2, 1)
    ok &= (np.diff(F.frame_index) == 1)[:, None]
    return t, y, ok


def _inliers(F, d, J, row, n):
    """Displacements close to one rotation per quarter of a frame, tested against the median."""
    quarter = np.clip((row / HEIGHT * 4).astype(int), 0, 3)
    by_frame = np.argsort(F.frame, kind="stable")
    first = np.searchsorted(F.frame[by_frame], np.arange(n + 1))
    good = np.ones(len(d), bool)
    for _ in range(2):
        A, g, _, _ = _bands(F.frame, d, J, quarter, n, 4, good)
        w = np.linalg.solve(A + 1e-3 * np.eye(3), g[..., None])[..., 0]
        e = np.abs(d - np.einsum("ika,ia->ik", J, w[F.frame, quarter])).max(1)
        typical = np.full(n, 1.0)
        for i in range(n):
            if first[i + 1] > first[i]:
                typical[i] = np.median(e[by_frame[first[i] : first[i + 1]]])
        good = e < 4 * typical[F.frame] + 1e-6
    return good


def highpass(y, ok, half=4):
    """Remove the running mean over 2 * half + 1 frames within each band."""

    def cumulative(a):
        return np.cumsum(np.concatenate([np.zeros((1,) + a.shape[1:]), a]), 0)

    i = np.arange(len(y))
    a, b = np.maximum(0, i - half), np.minimum(len(y), i + half + 1)
    total = cumulative(np.where(ok[..., None], y, 0))
    count = cumulative(ok[..., None].astype(float))
    mean = (total[b] - total[a]) / np.maximum(count[b] - count[a], 1)
    return np.where(ok[..., None], y - mean, 0)


def spectrum(t, y, ok, start, stop, frequencies):
    """Hann-weighted spectrum of irregular samples, normalized and summed over the axes of y.

    Parameters
    ----------
    t, y, ok
        Result of `band_series`.
    start, stop : float
        Window, s.
    frequencies : [n]
        Hz.

    Returns
    -------
    [n]
        Zero everywhere with fewer than 30 samples.
    """
    used = ok & (t >= start) & (t < stop)
    if used.sum() < 30:
        return np.zeros(len(frequencies))
    x, v = t[used], y[used]
    e = np.abs(v - np.median(v, 0))
    v = v * (e < 6 * 1.48 * np.median(e, 0) + 1e-12)
    w = np.sin(np.pi * (x - start) / (stop - start)) ** 2
    v = v - (w[:, None] * v).sum(0) / w.sum()
    transform = np.exp(-2j * np.pi * np.outer(frequencies, x - start)) @ (v * w[:, None])
    power = np.abs(transform) ** 2
    return (power / np.maximum(1e-30, (w**2).sum()) / np.maximum(v.var(0), 1e-30)).sum(1)


def nearest_alias(f, prior, frame_rate, lowest=60, highest=470):
    """Alias of f within the search range that lies nearest to a prior frequency, all in Hz."""
    k = np.arange(0, 6)
    aliases = np.r_[f + k * frame_rate, k * frame_rate - f]
    aliases = aliases[(aliases >= lowest) & (aliases <= highest)]
    return aliases[np.abs(aliases - prior).argmin()]


class Baselines:
    """All baselines for one flight.

    Parameters
    ----------
    F : core.Flight
    prior : float
        The constant guess, Hz.
    """

    def __init__(self, F, prior, n_bands=6, n_lines=24):
        self.frame_rate, self.prior = 1 / F.period, prior
        self.series = {}
        for name, n, kind in (
            ("rowband", n_bands, "rotation"),
            ("rowline", n_lines, "displacement"),
            ("frame", 1, "rotation"),
        ):
            t, y, ok = band_series(F, n, kind)
            self.series[name] = (t, highpass(y, ok), ok)

    def estimate(self, start, stop):
        """Frequency (Hz) from every baseline for the window [start, stop) in s, as a dict."""
        out = dict(constant=self.prior)
        f = np.arange(60, 470, 0.5)
        for name in ("rowband", "rowline"):
            out[name] = f[spectrum(*self.series[name], start, stop, f).argmax()]
        f = np.arange(20, self.frame_rate / 2, 0.25)
        out["frame_raw"] = f[spectrum(*self.series["frame"], start, stop, f).argmax()]
        out["frame_unfolded"] = nearest_alias(out["frame_raw"], self.prior, self.frame_rate)
        return out
