"""Slow camera rotation of each frame pair, used to match a video to a log and to time its rows."""

import numpy as np

MIN_POINTS = 20  # fewer tracked points than this give no rate for a frame pair


def rates(V):
    """Camera rotation rate of every frame pair.

    Each pair is fitted by J (w + s b) dt, where s = (image row / height) - 1/2. With a rolling
    shutter the rows see the rotation at different times, so b = readout * d(rate)/dt, which is what
    `readout.shake` uses.

    Parameters
    ----------
    V : VideoData

    Returns
    -------
    t : [n]
        Middle of each frame pair, s.
    w : [n, 3]
        Rotation rate about the camera axes, rad/s.
    b : [n, 3]
        Change of the rate from the top to the bottom row, rad/s.
    """
    T, n = V.T, V.n_frames - 1
    rot = np.full((n, 3), np.nan)
    slope = np.full((n, 3), np.nan)
    row = (T[:, 2] + T[:, 4]) / 2 / V.h - 0.5
    d = T[:, 3:5] - T[:, 1:3]
    for i in range(n):
        a, b = V.ptr[i], V.ptr[i + 1]
        if b - a < MIN_POINTS:
            continue
        J, y = V.J[a:b], d[a:b].reshape(-1)
        A = np.concatenate([J, J * row[a:b, None, None]], 2).reshape(-1, 6)
        coef = _huber_fit(A, y)
        rot[i], slope[i] = coef[:3], coef[3:]
    dt = np.diff(V.t[: V.n_frames])
    t = (V.t[:n] + V.t[1 : n + 1]) / 2
    ok = np.isfinite(rot[:, 0])
    if ok.sum() > 10:
        for k in range(3):
            rot[~ok, k] = np.interp(t[~ok], t[ok], rot[ok, k])
            slope[~ok, k] = np.interp(t[~ok], t[ok], slope[ok, k])
    return t, rot / dt[:n, None], slope / dt[:n, None]


def _huber_fit(A, y):
    """Least squares with Huber weights: five rounds, scale from the median residual."""
    sw = np.ones(len(y))
    for _ in range(5):
        coef = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        e = np.abs(y - A @ coef)
        k = 1.5 * 1.48 * np.median(e) + 1e-3
        sw = np.sqrt(np.minimum(1, k / np.maximum(e, 1e-9)))
    return coef
