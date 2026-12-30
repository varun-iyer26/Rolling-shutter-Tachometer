"""Recorded feature tracks of the TII racing dataset and the constant-tone fit used on them.

This is the earlier estimator of the section "Tests of the Analysis": one constant tone per 2 s
window and a free polynomial in the image coordinates in every frame pair, which matches the
assumptions of Proposition 1.

Files under ``RSTACH_DATA`` (default ``<repository>/data``):

``tii/csv/imu_<flight>.csv``
    Inertial data of the public dataset. Columns: time (us), three accelerometer axes, three
    gyroscope axes.
``tracks/frame_pairs/<flight>.npz``
    Corners followed between consecutive frames, written by ``track_frame_pairs.py``. ``T`` has
    one row per feature and frame pair: pair index, column and row in the first frame (px),
    column and row in the second frame (px), forward-backward error (px). ``ts`` holds the frame
    times (us).
"""

import os
from pathlib import Path

import numpy as np
from numba import njit

DATA = Path(
    os.environ.get("RSTACH_DATA", Path(__file__).resolve().parents[2] / "data")
).expanduser()
FLIGHTS = {
    "02a": "flight-02a-ellipse",
    "04a": "flight-04a-ellipse",
    "08a": "flight-08a-lemniscate",
    "10a": "flight-10a-lemniscate",
}

WIDTH, HEIGHT = 640, 480  # px
FX, FY, CX, CY = 287.0, 382.0, 320.0, 240.0  # equidistant fisheye calibration, px
IMU_DELAY = 0.0108  # s, added to the IMU time stamps to match the camera clock


def fit_camera_clock(stamps):
    """Frame times from noisy arrival times.

    Persistent jumps of the arrival times are first explained by whole missing frames. A line is
    then fitted robustly to 480 frames around every block of 60 frames.

    Parameters
    ----------
    stamps : ndarray, shape (n_frames,)
        Arrival times, s.

    Returns
    -------
    times : ndarray, shape (n_frames,)
        Smoothed frame times, s.
    period : float
        Median frame interval, s.
    """
    n = len(stamps)
    index = np.arange(n, dtype=float)
    lag = 240
    period = np.median((stamps[lag:] - stamps[:-lag]) / lag)
    residual = stamps - index * period
    half = 25
    i = half
    while i < n - half:
        step = np.median(residual[i : i + half]) - np.median(residual[i - half : i])
        if abs(step) > 0.6 * period:
            j = i - half + np.argmax(np.diff(stamps[i - half : i + half])) + 1
            index[j:] += int(round(step / period))
            residual = stamps - index * period
            i = j + half
        else:
            i += 1
    times = np.empty(n)
    for start in range(0, n, 60):
        low = max(0, start - 210)
        high = min(n, start + 270)
        x = index[low:high]
        y = stamps[low:high]
        good = np.ones(len(x), bool)
        for _ in range(4):
            line = np.polyfit(x[good] - x[0], y[good], 1)
            e = y - np.polyval(line, x - x[0])
            good = abs(e) < 3 * 1.4826 * np.median(abs(e - np.median(e))) + 1e-5
        stop = min(n, start + 60)
        times[start:stop] = np.polyval(line, index[start:stop] - x[0])
    return times, period


def load_flight(label):
    """Load tracks and accelerometer data of one flight.

    Parameters
    ----------
    label : str
        Key of FLIGHTS, for example ``"02a"``.

    Returns
    -------
    dict
        ``tracks`` (see the module docstring), ``frame_times`` (s), ``period`` (s),
        ``imu_times`` (s), and ``acc`` (three axes). Times are measured from the first frame.
    """
    name = FLIGHTS[label]
    track_file = DATA / "tracks" / "frame_pairs" / f"{name}.npz"
    imu_file = DATA / "tii" / "csv" / f"imu_{name}.csv"
    for path in (track_file, imu_file):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Set RSTACH_DATA to the data directory; see README.md."
            )
    archive = np.load(track_file)
    stamps = archive["ts"] / 1e6
    start = stamps[0]
    frame_times, period = fit_camera_clock(stamps - start)
    imu = np.loadtxt(imu_file, delimiter=",", skiprows=1)
    imu_stamps = imu[:, 0] / 1e6 - start
    samples = np.arange(len(imu_stamps))
    return dict(
        tracks=archive["T"].astype(float),
        frame_times=frame_times,
        period=period,
        imu_times=np.polyval(np.polyfit(samples, imu_stamps, 1), samples),
        acc=imu[:, 1:4],
    )


def fisheye_jacobian(x, y):
    """Image motion per unit camera rotation for the equidistant fisheye lens.

    Parameters
    ----------
    x, y : ndarray, shape (n,)
        Pixel coordinates.

    Returns
    -------
    ndarray, shape (n, 3, 2)
        Motion in px/rad for rotation about the camera axes (right, down, forward), along the
        two image axes. It takes the place of Eq. (2) for this lens.
    """
    a = (x - CX) / FX
    b = (y - CY) / FY
    r = np.hypot(a, b) + 1e-9
    sin_r = np.sin(r)
    ray = np.stack([sin_r * a / r, sin_r * b / r, np.cos(r)], 1)
    out = np.empty((len(x), 3, 2))
    rho2 = ray[:, 0] ** 2 + ray[:, 1] ** 2 + 1e-18
    rho = np.sqrt(rho2)
    for k in range(3):
        axis = np.zeros(3)
        axis[k] = 1
        d_ray = -np.cross(axis, ray)
        d_rho = (ray[:, 0] * d_ray[:, 0] + ray[:, 1] * d_ray[:, 1]) / rho
        d_theta = ray[:, 2] * d_rho - rho * d_ray[:, 2]
        for c, focal in ((0, FX), (1, FY)):
            out[:, k, c] = focal * (
                d_theta * ray[:, c] / rho + r * (d_ray[:, c] / rho - ray[:, c] * d_rho / rho2)
            )
    return out


def motion_polynomial(x, y):
    """Nine image polynomials that stand for the slow motion within one frame pair."""
    a = (x - CX) / 320
    b = (y - CY) / 240
    return np.stack(
        [a * 0 + 1, a, b, a * a, a * b, b * b, a**3, a * a * b, a * b * b],
        1,
    )


def select_window(flight, start, T_r, duration=2.0, mask=None):
    """Collect the displacements of one window and remove the slow motion of every frame pair.

    Parameters
    ----------
    flight : dict
        Output of `load_flight`.
    start : float
        Start of the window, s.
    T_r : float
        Assumed readout time, s; negative if the bottom row is read first.
    duration : float, optional
        Length of the window, s.
    mask : callable, optional
        Takes rows of the track array and returns a Boolean selection.

    Returns
    -------
    dict or None
        ``t1`` and ``t2`` (s, from the window start), displacements ``r`` (px) with the
        polynomial removed, Jacobians ``J`` (px/rad), orthonormal polynomials ``Q``, pair
        offsets ``off``, and noise variance ``s2`` (px^2). None if fewer than 20 pairs qualify.
    """
    times = flight["frame_times"]
    tracks = flight["tracks"]
    n_pairs = len(times) - 1
    pairs = np.where(
        (times[:-1] >= start)
        & (times[1:] < start + duration)
        & (np.diff(times) < 1.5 * flight["period"])
    )[0]
    first = np.searchsorted(tracks[:, 0].astype(int), np.arange(n_pairs + 1))
    parts = []
    offsets = [0]
    for i in pairs:
        P = tracks[first[i] : first[i + 1]]
        good = (
            (P[:, 5] < 0.3) & (P[:, 3] > 0) & (P[:, 3] < WIDTH) & (P[:, 4] > 0) & (P[:, 4] < HEIGHT)
        )
        if mask is not None:
            good &= mask(P)
        P = P[good]
        if len(P) < 25:
            continue
        t1 = times[i] + T_r * P[:, 2] / HEIGHT
        t2 = times[i + 1] + T_r * P[:, 4] / HEIGHT
        J = fisheye_jacobian(P[:, 1], P[:, 2])
        moved = P[:, 3:5] - P[:, 1:3]
        B = motion_polynomial(P[:, 1], P[:, 2])
        good = np.ones(len(P), bool)
        for _ in range(3):
            c = np.linalg.lstsq(B[good], moved[good], rcond=None)[0]
            e = moved - B @ c
            size = np.hypot(e[:, 0], e[:, 1])
            good = size < 3.5 * np.median(size[good]) + 1e-6
        Q = np.linalg.qr(B[good])[0]
        r = moved[good] - Q @ (Q.T @ moved[good])
        parts.append((t1[good] - start, t2[good] - start, r, J[good], Q))
        offsets.append(offsets[-1] + good.sum())
    if len(parts) < 20:
        return None
    window = {
        key: np.concatenate([part[i] for part in parts])
        for i, key in enumerate(("t1", "t2", "r", "J", "Q"))
    }
    window["off"] = np.array(offsets)
    n_free = 2 * (len(window["r"]) - (len(offsets) - 1) * window["Q"].shape[1])
    window["s2"] = (window["r"] ** 2).sum() / n_free
    return window


@njit(fastmath=True, cache=False)
def _normal_equations(t1, t2, r, J, Q, off, f0, df, nf):
    """Normal equations of a constant three-axis tone at frequencies f0 + q df.

    t1, t2: capture times (s); r: displacements (px); J: Jacobians (px/rad); Q: orthonormal
    polynomials of every pair; off: first row of every pair. Returns the lower triangle of the
    6 x 6 matrices and the right-hand sides, ordered cosine, sine for each axis.
    """
    n = len(t1)
    p = Q.shape[1]
    c1 = np.cos(2 * np.pi * f0 * t1)
    s1 = np.sin(2 * np.pi * f0 * t1)
    c2 = np.cos(2 * np.pi * f0 * t2)
    s2 = np.sin(2 * np.pi * f0 * t2)
    d1c = np.cos(2 * np.pi * df * t1)
    d1s = np.sin(2 * np.pi * df * t1)
    d2c = np.cos(2 * np.pi * df * t2)
    d2s = np.sin(2 * np.pi * df * t2)
    G = np.zeros((nf, 6, 6))
    b = np.zeros((nf, 6))
    A = np.zeros((2, p, 6))
    for q in range(nf):
        for w in range(len(off) - 1):
            A[:] = 0
            for i in range(off[w], off[w + 1]):
                C = c2[i] - c1[i]
                S = s2[i] - s1[i]
                CC = C * C
                SS = S * S
                CS = C * S
                for c in range(2):
                    ri = r[i, c]
                    for k in range(3):
                        jk = J[i, k, c]
                        b[q, 2 * k] += jk * C * ri
                        b[q, 2 * k + 1] += jk * S * ri
                        for l in range(k + 1):
                            z = jk * J[i, l, c]
                            G[q, 2 * k, 2 * l] += z * CC
                            G[q, 2 * k + 1, 2 * l + 1] += z * SS
                            G[q, 2 * k + 1, 2 * l] += z * CS
                            if l < k:
                                G[q, 2 * k, 2 * l + 1] += z * CS
                        for m in range(p):
                            z = Q[i, m] * jk
                            A[c, m, 2 * k] += z * C
                            A[c, m, 2 * k + 1] += z * S
            for c in range(2):
                for m in range(p):
                    for a in range(6):
                        for e in range(a + 1):
                            G[q, a, e] -= A[c, m, a] * A[c, m, e]
        # Rotate the phasors to the next frequency instead of evaluating sine and cosine again.
        for i in range(n):
            x = c1[i]
            c1[i] = x * d1c[i] - s1[i] * d1s[i]
            s1[i] = s1[i] * d1c[i] + x * d1s[i]
            x = c2[i]
            c2[i] = x * d2c[i] - s2[i] * d2s[i]
            s2[i] = s2[i] * d2c[i] + x * d2s[i]
    return G, b


def normal_equations(window, t1, t2, f0, df, nf):
    """Normal equations of a window for given capture times, with full symmetric matrices.

    Parameters
    ----------
    window : dict
        Output of `select_window`.
    t1, t2 : ndarray
        Capture times in the first and second frame, s.
    f0, df : float
        First frequency and spacing, Hz.
    nf : int
        Number of frequencies.

    Returns
    -------
    G : ndarray, shape (nf, 6, 6)
    b : ndarray, shape (nf, 6)
    """
    G, b = _normal_equations(
        t1, t2, window["r"], window["J"], window["Q"], window["off"], f0, df, nf
    )
    return G + np.transpose(np.tril(G, -1), (0, 2, 1)), b


def tone_energy(window, t1, t2, f0, df, nf):
    """Energy explained by a constant tone over the noise variance; parameters as above."""
    G, b = normal_equations(window, t1, t2, f0, df, nf)
    ridge = 1e-9 * np.eye(6) * np.trace(G, axis1=1, axis2=2)[:, None, None]
    amplitudes = np.linalg.solve(G + ridge, b[:, :, None])[:, :, 0]
    return (amplitudes * b).sum(1) / window["s2"]


def accelerometer_line(flight, start, duration=2.0, low=150.0, high=249.0):
    """Frequency of the strongest accelerometer line in a window.

    Parameters
    ----------
    flight : dict
        Output of `load_flight`.
    start, duration : float
        Window on the camera clock, s.
    low, high : float
        Search range, Hz.

    Returns
    -------
    float
        Frequency, Hz; NaN if more than 20% of the samples are missing.
    """
    t = flight["imu_times"] + IMU_DELAY
    inside = (t >= start) & (t < start + duration)
    if inside.sum() < 0.8 * duration * 500:
        return np.nan
    x = flight["acc"][inside] - flight["acc"][inside].mean(0)
    frequencies = np.arange(low, high, 0.05)
    E = np.exp(-2j * np.pi * np.outer(frequencies, t[inside] - start))
    power = (abs(E @ (x * np.hanning(inside.sum())[:, None])) ** 2).sum(1)
    return frequencies[np.argmax(power)]
