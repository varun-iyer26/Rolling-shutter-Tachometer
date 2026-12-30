"""Least squares over smooth camera rotation, track drift and one vibration tone.

The data are pixel displacements d of tracked features between consecutive frames. Row y of frame n
is captured at t = T_n + (y / H - 1/2) Tr, with Tr the readout time. The model of a displacement is

    d = [J1 theta(t1) - J0 theta(t0)] + p(t) + noise,
    theta(t) = B(t) c + Re{a exp(i phi(t))},    phi' = 2 pi (f + r (t - tm)).

J is the image motion per radian of camera rotation. B is a cubic B-spline basis for the slow
rotation about three axes. p is a polynomial in time for each track segment and image axis, which
takes up parallax and slow image motion. The polynomials are eliminated segment by segment and c by
a Cholesky factorization. What is left for each trial frequency f and rate of change r is a system
in the six real amplitudes in a.

Array shapes are given in brackets. The compiled functions use short names from these equations.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import solve_triangular

from .camera import HEIGHT, WIDTH, frame_clock, jacobian


class Flight:
    """Feature tracks of one flight, stored as displacements between consecutive frames.

    Parameters
    ----------
    path : str or Path
        File written by run_tracks.py.
    name : str
        Name of the flight, which selects the lens calibration.
    readout : float
        Readout time from the top to the bottom row, s. Negative if the bottom row is read first.

    Attributes
    ----------
    frame_time : [n_frames]
        Capture time of the middle row, s after the first arrival time.
    frame_index : [n_frames]
        Frame number, counting dropped frames.
    period : float
        Frame period, s.
    track, frame, x0, y0, x1, y1 : [n]
        Track number, first frame, and position (px) in that frame and the next.
    """

    def __init__(self, path, name, readout=-7.5e-3):
        data = np.load(path)
        self.name, self.readout = name, readout
        self.frame_time, self.frame_index, self.period = frame_clock(data["ts"])
        by_track = np.lexsort((data["fr"], data["id"]))
        track, frame, x, y = (data[key][by_track] for key in ("id", "fr", "x", "y"))
        a = np.flatnonzero((track[1:] == track[:-1]) & (frame[1:] == frame[:-1] + 1))
        a = a[self.frame_index[frame[a + 1]] - self.frame_index[frame[a]] == 1]
        self.track, self.frame = track[a], frame[a]
        self.x0, self.y0 = x[a].astype(float), y[a].astype(float)
        self.x1, self.y1 = x[a + 1].astype(float), y[a + 1].astype(float)
        self.by_frame = np.argsort(self.frame, kind="stable")
        self.sorted_frame = self.frame[self.by_frame]

    def times(self, frame, y):
        """Capture times (s) of image row y (px) in the given frames."""
        return self.frame_time[frame] + (y / HEIGHT - 0.5) * self.readout


@dataclass
class Window:
    """Displacements in one stretch of video and, after `fit_ego`, the fit without a tone.

    Attributes
    ----------
    ptr : [s + 1]
        Rows ptr[i] to ptr[i + 1] - 1 belong to track segment i.
    d : [n, 2]
        Displacements, px.
    J0, J1 : [n, 2, 3]
        Image motion per radian at the start and the end of each displacement.
    t0, t1 : [n]
        Capture times of the start and the end, s.
    xy : [n, 2]
        Image position scaled to -1..1.
    n_frames : int
    speed : float
        Median image speed, px/s.
    points : float
        Displacements per frame pair.
    by_pair : bool
        Rows are grouped by frame pair instead of by track.
    w : [n]
        Weights from the robust fit.
    tm : float
        Time at which the phase of a trial tone is zero, s.
    P : [n, q]
        Orthonormal basis of the eliminated polynomials.
    L, b : [3K, 3K], [3K]
        Cholesky factor and right side of the spline equations.
    residual : [n, 2]
        Residuals, px.
    scale, variance : float
        Robust scale (px) of the residuals, and their weighted variance (px^2).
    rss, dof : float
        Weighted residual sum of squares (px^2) and its degrees of freedom.
    """

    ptr: np.ndarray
    d: np.ndarray
    J0: np.ndarray
    J1: np.ndarray
    t0: np.ndarray
    t1: np.ndarray
    xy: np.ndarray
    n_frames: int
    speed: float
    points: float
    by_pair: bool
    w: np.ndarray
    dk: float = np.nan
    ts0: float = np.nan
    K: int = 0
    tm: float = np.nan
    P: np.ndarray | None = None
    L: np.ndarray | None = None
    b: np.ndarray | None = None
    residual: np.ndarray | None = None
    scale: float = np.nan
    variance: float = np.nan
    rss: float = np.nan
    dof: float = 0


def make_window(F, start, stop, segment, min_length=4, by_pair=False, max_points=None):
    """Collect the displacements in a stretch of video and split them into track segments.

    Parameters
    ----------
    F : Flight
    start, stop : float
        Frames with capture times in [start, stop) are used, s.
    segment : float
        Longest track segment, s. A new polynomial starts with every segment.
    min_length : int
        Shortest segment, in displacements.
    by_pair : bool
        Group the displacements by frame pair and not by track. Every pair then gets its own cubic
        polynomial in the image. This variant was used only in the ablation on development flights.
    max_points : int, optional
        Thin the tracks to about this many per frame.

    Returns
    -------
    Window, or None with fewer than 200 displacements.
    """
    n0, n1 = np.searchsorted(F.frame_time, [start, stop])
    a, b = np.searchsorted(F.sorted_frame, [n0, n1 - 1])
    rows = np.sort(F.by_frame[a:b])
    if max_points:
        n = np.bincount(F.frame[rows] - n0)
        # The multiplier scatters the track numbers, so whole tracks are kept or dropped at random.
        scattered = F.track[rows].astype(np.int64) * 7919 % 1000
        rows = rows[scattered < 1000 * max_points / max(np.median(n), 1)]
    if len(rows) < 200:
        return None
    if by_pair:
        rows = rows[np.argsort(F.frame[rows], kind="stable")]
        min_length = 30
    length = max(min_length, int(round(segment / F.period)))

    def group(rows):
        if by_pair:
            return F.frame[rows]
        return F.track[rows].astype(np.int64) * 10000 + (F.frame[rows] - n0) // length

    _, inverse, count = np.unique(group(rows), return_inverse=True, return_counts=True)
    rows = rows[count[inverse] >= min_length]
    if len(rows) < 200:
        return None
    cuts = np.flatnonzero(np.diff(group(rows))) + 1
    x0, y0, x1, y1 = F.x0[rows], F.y0[rows], F.x1[rows], F.y1[rows]
    d = np.stack([x1 - x0, y1 - y0], 1)
    return Window(
        ptr=np.r_[0, cuts, len(rows)],
        d=d,
        J0=jacobian(F.name, x0, y0),
        J1=jacobian(F.name, x1, y1),
        t0=F.times(F.frame[rows], y0),
        t1=F.times(F.frame[rows] + 1, y1),
        xy=np.stack([(x0 + x1) / WIDTH - 1, (y0 + y1) / HEIGHT - 1], 1),
        n_frames=n1 - n0,
        speed=float(np.median(np.hypot(*d.T))) / F.period,
        points=len(rows) / max(n1 - n0 - 1, 1),
        by_pair=by_pair,
        w=np.ones(len(rows)),
    )


@njit(cache=True, fastmath=True)
def _bs(t, t0, dk):
    """Index of the first of the four cubic B-splines that are nonzero at t, and their values."""
    u = (t - t0) / dk
    i = int(np.floor(u))
    u -= i
    return i, (
        (1 - u) ** 3 / 6,
        (3 * u**3 - 6 * u * u + 4) / 6,
        (-3 * u**3 + 3 * u * u + 3 * u + 1) / 6,
        u**3 / 6,
    )


@njit(cache=True, fastmath=True)
def _polybasis(ptr, tm, w, q):
    """Orthonormal polynomials in time, degree 0 to q - 1, for every track segment.

    Each row is multiplied by the square root of its weight. The Gram-Schmidt step runs twice
    because one pass loses orthogonality when the weights are very uneven.
    """
    P = np.zeros((len(tm), q))
    for s in range(len(ptr) - 1):
        a, b = ptr[s], ptr[s + 1]
        m = 0.0
        sc = 1e-9
        for i in range(a, b):
            m += tm[i]
        m /= b - a
        for i in range(a, b):
            sc = max(sc, abs(tm[i] - m))
        for j in range(q):
            for i in range(a, b):
                P[i, j] = np.sqrt(w[i]) * ((tm[i] - m) / sc) ** j
            for _ in range(2):
                for l in range(j):
                    z = 0.0
                    for i in range(a, b):
                        z += P[i, j] * P[i, l]
                    for i in range(a, b):
                        P[i, j] -= z * P[i, l]
            z = 0.0
            for i in range(a, b):
                z += P[i, j] ** 2
            z = 1 / np.sqrt(z) if z > 1e-9 else 0.0
            for i in range(a, b):
                P[i, j] *= z
    return P


def _pair_basis(w):
    """Orthonormal cubic image polynomials for every frame pair, rows multiplied by sqrt(weight)."""
    x, y = w.xy.T
    B = (
        np.stack([x * 0 + 1, x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y], 1)
        * np.sqrt(w.w)[:, None]
    )
    for a, b in zip(w.ptr[:-1], w.ptr[1:]):
        B[a:b] = np.linalg.qr(B[a:b])[0]
    return B


@njit(cache=True, fastmath=True)
def _spline_normal(ptr, d, w, J0, J1, t0, t1, P, ts, dk, K):
    """Normal equations of the camera-rotation spline.

    Returns G = S'PS, b = S'Pd and d'Pd, where S is the spline design, d the displacements and P the
    projection that removes the polynomials of every track segment.
    """
    n3 = 3 * K
    G = np.zeros((n3, n3))
    b = np.zeros(n3)
    q = P.shape[1]
    C = np.zeros((2, q, n3))
    dd = np.zeros((2, q))
    idx = np.zeros(24, np.int64)
    val = np.zeros((2, 24))
    touched = np.zeros(n3, np.bool_)
    rss = 0.0
    for s in range(len(ptr) - 1):
        C[:] = 0
        dd[:] = 0
        touched[:] = False
        for i in range(ptr[s], ptr[s + 1]):
            sw = np.sqrt(w[i])
            i0, b0 = _bs(t0[i], ts, dk)
            i1, b1 = _bs(t1[i], ts, dk)
            m = 0
            for a in range(3):
                for h in range(4):
                    idx[m] = 3 * (i1 + h) + a
                    val[0, m] = sw * J1[i, 0, a] * b1[h]
                    val[1, m] = sw * J1[i, 1, a] * b1[h]
                    m += 1
                    idx[m] = 3 * (i0 + h) + a
                    val[0, m] = -sw * J0[i, 0, a] * b0[h]
                    val[1, m] = -sw * J0[i, 1, a] * b0[h]
                    m += 1
            for c in range(2):
                y = sw * d[i, c]
                rss += y * y
                for u in range(24):
                    vu = val[c, u]
                    b[idx[u]] += vu * y
                    for v in range(24):
                        G[idx[u], idx[v]] += vu * val[c, v]
                    for j in range(q):
                        C[c, j, idx[u]] += vu * P[i, j]
                for j in range(q):
                    dd[c, j] += y * P[i, j]
            for u in range(24):
                touched[idx[u]] = True
        T = np.flatnonzero(touched)
        for c in range(2):
            for j in range(q):
                rss -= dd[c, j] ** 2
                for u in T:
                    b[u] -= C[c, j, u] * dd[c, j]
                    z = C[c, j, u]
                    for v in T:
                        G[u, v] -= z * C[c, j, v]
    return G, b, rss


@njit(cache=True, fastmath=True, error_model="numpy")
def _tone_normal(ptr, d, w, J0, J1, t0, t1, P, ts, dk, K, fs, rs, tm):
    """Normal equations of every trial tone (frequency fs[e], rate of change rs[e]).

    Returns A = X'PX (lower triangle, [6, 6, n]), g = X'Pd ([6, n]) and M = S'PX ([3K, 6, n]). The
    tone design X holds the change of J cos(phi) and -J sin(phi) between the two capture times, with
    J the mean of J0 and J1. The tone index is the innermost loop so that the compiler vectorizes.
    """
    n = len(fs)
    q = P.shape[1]
    n3 = 3 * K
    A = np.zeros((6, 6, n))
    g = np.zeros((6, n))
    M = np.zeros((n3, 6, n))
    tp = 2 * np.pi
    CX = np.zeros((2, q, 6, n))
    CS = np.zeros((2, q, n3))
    touched = np.zeros(n3, np.bool_)
    dd = np.zeros((2, q))
    idx = np.zeros(24, np.int64)
    val = np.zeros((2, 24))
    D = np.zeros((2, n))
    Jm = np.zeros((2, 3))
    ct = np.zeros((3, n))
    for s in range(len(ptr) - 1):
        CS[:] = 0
        dd[:] = 0
        touched[:] = False
        CX[:] = 0
        for i in range(ptr[s], ptr[s + 1]):
            sw = np.sqrt(w[i])
            i0, b0 = _bs(t0[i], ts, dk)
            i1, b1 = _bs(t1[i], ts, dk)
            m = 0
            for a in range(3):
                for c in range(2):
                    Jm[c, a] = 0.5 * sw * (J0[i, c, a] + J1[i, c, a])
                for h in range(4):
                    idx[m] = 3 * (i1 + h) + a
                    val[0, m] = sw * J1[i, 0, a] * b1[h]
                    val[1, m] = sw * J1[i, 1, a] * b1[h]
                    m += 1
                    idx[m] = 3 * (i0 + h) + a
                    val[0, m] = -sw * J0[i, 0, a] * b0[h]
                    val[1, m] = -sw * J0[i, 1, a] * b0[h]
                    m += 1
            for c in range(2):
                for j in range(q):
                    dd[c, j] += sw * d[i, c] * P[i, j]
                    for u in range(24):
                        CS[c, j, idx[u]] += val[c, u] * P[i, j]
            for u in range(24):
                touched[idx[u]] = True
            x0 = t0[i] - tm
            x1 = t1[i] - tm
            for e in range(n):
                p0 = tp * x0 * (fs[e] + 0.5 * rs[e] * x0)
                p1 = tp * x1 * (fs[e] + 0.5 * rs[e] * x1)
                D[0, e] = np.cos(p1) - np.cos(p0)
                D[1, e] = np.sin(p0) - np.sin(p1)
            for e in range(n):
                ct[0, e] = D[0, e] * D[0, e]
                ct[1, e] = D[0, e] * D[1, e]
                ct[2, e] = D[1, e] * D[1, e]
            for a in range(3):
                z = Jm[0, a] * sw * d[i, 0] + Jm[1, a] * sw * d[i, 1]
                for k in range(2):
                    for e in range(n):
                        g[a + 3 * k, e] += z * D[k, e]
                    for c in range(2):
                        for j in range(q):
                            y = Jm[c, a] * P[i, j]
                            for e in range(n):
                                CX[c, j, a + 3 * k, e] += y * D[k, e]
                for l in range(3):
                    z = Jm[0, a] * Jm[0, l] + Jm[1, a] * Jm[1, l]
                    for e in range(n):
                        A[a, l, e] += z * ct[0, e]
                    for e in range(n):
                        A[a + 3, l, e] += z * ct[1, e]
                    for e in range(n):
                        A[a + 3, l + 3, e] += z * ct[2, e]
                for u in range(24):
                    z = val[0, u] * Jm[0, a] + val[1, u] * Jm[1, a]
                    k = idx[u]
                    for e in range(n):
                        M[k, a, e] += z * D[0, e]
                    for e in range(n):
                        M[k, a + 3, e] += z * D[1, e]
        T = np.flatnonzero(touched)
        for c in range(2):
            for j in range(q):
                for a in range(6):
                    z = dd[c, j]
                    for e in range(n):
                        g[a, e] -= z * CX[c, j, a, e]
                    for l in range(a + 1):
                        for e in range(n):
                            A[a, l, e] -= CX[c, j, a, e] * CX[c, j, l, e]
                for k in T:
                    z = CS[c, j, k]
                    for a in range(6):
                        for e in range(n):
                            M[k, a, e] -= z * CX[c, j, a, e]
    return A, g, M


@njit(cache=True, fastmath=True)
def _apply_spline(c, d, J0, J1, t0, t1, ts, dk):
    """Displacements d minus the image motion of the camera-rotation spline with coefficients c."""
    r = d.copy()
    for i in range(len(d)):
        i0, b0 = _bs(t0[i], ts, dk)
        i1, b1 = _bs(t1[i], ts, dk)
        for a in range(3):
            v0 = 0.0
            v1 = 0.0
            for h in range(4):
                v0 += b0[h] * c[3 * (i0 + h) + a]
                v1 += b1[h] * c[3 * (i1 + h) + a]
            for k in range(2):
                r[i, k] -= J1[i, k, a] * v1 - J0[i, k, a] * v0
    return r


def _remove_polynomials(w, r):
    """Weighted residuals after the best polynomial of every track segment is removed from r."""
    y = r * np.sqrt(w.w)[:, None]
    for c in range(2):
        z = np.add.reduceat(w.P * y[:, c : c + 1], w.ptr[:-1], 0)
        y[:, c] -= (w.P * np.repeat(z, np.diff(w.ptr), 0)).sum(1)
    return y


def fit_ego(w, dk, q, iterations=3, ridge=1e-6, nu=3.0):
    """Fit camera rotation and track polynomials without a tone, and store the result in `w`.

    The fit is repeated with Student-t weights. Residuals beyond six times the robust scale get a
    weight of nearly zero.

    Parameters
    ----------
    w : Window
    dk : float
        Knot spacing of the rotation spline, s.
    q : int
        Number of polynomial terms for each track segment and image axis (2: constant and linear).
    iterations : int
    ridge : float
        Regularization of the spline, relative to the mean diagonal of its normal matrix.
    nu : float
        Degrees of freedom of the Student-t weights.
    """
    if w.by_pair:  # the image polynomials take up the rotation too, so the spline is held at zero
        dk, q, ridge = 10.0, 9, 1e9
    w.dk = dk
    lo, hi = min(w.t0.min(), w.t1.min()), max(w.t0.max(), w.t1.max())
    w.ts0 = lo - dk * 3 - 1e-9
    w.K = int(np.ceil((hi - w.ts0) / dk)) + 4
    w.tm = (lo + hi) / 2
    tm = (w.t0 + w.t1) / 2 - w.tm
    w.w[:] = 1.0
    for iteration in range(iterations):
        w.P = _pair_basis(w) if w.by_pair else _polybasis(w.ptr, tm, w.w, q)
        G, b, rss = _spline_normal(w.ptr, w.d, w.w, w.J0, w.J1, w.t0, w.t1, w.P, w.ts0, dk, w.K)
        G[np.diag_indices(len(G))] += ridge * np.trace(G) / len(G)
        w.L, w.b = np.linalg.cholesky(G), b
        c = np.linalg.solve(w.L.T, np.linalg.solve(w.L, b))
        w.rss = rss - b @ c
        moved = _apply_spline(c, w.d, w.J0, w.J1, w.t0, w.t1, w.ts0, dk)
        e = _remove_polynomials(w, moved) / np.sqrt(w.w)[:, None]
        w.scale = 1.48 * np.median(np.abs(e))
        w.residual = e
        if iteration < iterations - 1:
            w.w = (nu + 2) / (nu + (e**2).sum(1) / w.scale**2)
            w.w[np.abs(e).max(1) > 6 * w.scale] = 1e-6
    used = 2 * (w.w > 1e-3).sum()
    w.dof = used - 2 * q * (len(w.ptr) - 1) - (0 if w.by_pair else 3 * w.K)
    w.variance = w.rss / max(w.dof, 50)


def tone_equations(w, frequencies, chunk=128):
    """Equations of the six tone amplitudes after camera rotation and track drift are eliminated.

    Call `fit_ego` first. The phase of each tone is zero at the time w.tm.

    Parameters
    ----------
    w : Window
    frequencies : [n]
        Trial frequencies, Hz.
    chunk : int
        Frequencies handled at once. It affects only speed and memory.

    Returns
    -------
    A : [n, 6, 6]
        Reduced normal matrix, px^2/rad^2.
    g : [n, 6]
        Reduced right side, px^2/rad.
    """
    fs = np.asarray(frequencies, float)
    rs = np.zeros(len(fs))
    A_all, g_all = np.zeros((len(fs), 6, 6)), np.zeros((len(fs), 6))
    z = solve_triangular(w.L, w.b, lower=True)
    for start in range(0, len(fs), chunk):
        s = slice(start, start + chunk)
        A, g, M = _tone_normal(
            w.ptr, w.d, w.w, w.J0, w.J1, w.t0, w.t1, w.P, w.ts0, w.dk, w.K, fs[s], rs[s], w.tm
        )
        A = A.transpose(2, 0, 1)
        A = np.tril(A) + np.tril(A, -1).transpose(0, 2, 1)
        Y = solve_triangular(w.L, M.reshape(len(w.b), -1), lower=True, check_finite=False)
        Y = Y.reshape(len(w.b), 6, len(A))
        A_all[s] = A - np.einsum("kae,kbe->eab", Y, Y)
        g_all[s] = g.T - np.einsum("kae,k->ea", Y, z)
    return A_all, g_all
