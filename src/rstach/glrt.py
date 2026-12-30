"""Baseline estimator: blind search for one constant tone per window, from video only.

For a trial frequency f the camera is assumed to rotate by Re{a exp(j 2 pi f t)}, with a free
complex 3-vector a. A feature seen at row time t0 in frame i and t1 in frame i+1 then moves by
J [theta(t1) - theta(t0)]. Slow motion is removed first in every frame pair by projecting out
rotation times {1, row, row^2} and a quadratic image polynomial. The statistic is the usual F ratio
(explained over residual power, 6 degrees of freedom).

White-noise thresholds do not hold for real tracks, whose errors are correlated. The threshold
therefore comes from the same window with its frame pairs put in random order. This keeps the
tracks, scene and clutter inside every pair and destroys only a tone that is coherent from pair to
pair. It does not cover clutter that is coherent in time, such as flicker or motion near a multiple
of the frame rate; those bands are excluded. Nor does it cover compression, whose frame types repeat
every few frames; `VideoData.frame_pattern` handles that.
"""

import numpy as np
from numba import njit, prange

from .data import Window
from .numerics import distance_to_multiple

N_SLOW = 21  # columns of the slow-motion basis: 3 axes x 3 row terms + 2 directions x 6 terms


def _slow_basis(J, x, y, row):
    """Orthonormal basis [2n, N_SLOW] of the slow image motion within one frame pair.

    x, y and 2 * row are image coordinates scaled to -1..1. Columns without content are zero.
    """
    n = len(row)
    B = np.zeros((n, 2, N_SLOW))
    for axis in range(3):
        for power in range(3):
            B[:, :, 3 * axis + power] = J[:, :, axis] * (2 * row[:, None]) ** power
    for k, term in enumerate((np.ones(n), x, y, x * x, x * y, y * y)):
        B[:, 0, 9 + 2 * k] = term
        B[:, 1, 10 + 2 * k] = term
    B = B.reshape(2 * n, N_SLOW)
    B = B / np.maximum(np.linalg.norm(B, axis=0), 1e-12)
    values, vectors = np.linalg.eigh(B.T @ B)  # much faster than an SVD of B
    k = values > 1e-9 * values[-1]
    U = np.zeros((2 * n, N_SLOW))
    U[:, k] = B @ (vectors[:, k] / np.sqrt(values[k]))
    return U


def _remove_slow_motion(V, rows, min_points):
    """Residual displacements of one frame pair, after dropping outliers.

    Returns (rows kept, basis [2n, N_SLOW], residuals [n, 2] in px).
    """
    for attempt in range(4):
        T = V.T[rows]
        row = (T[:, 2] + T[:, 4]) / 2 / V.h - 0.5
        U = _slow_basis(V.J[rows], (T[:, 1] + T[:, 3]) / V.w - 1, 2 * row, row)
        d = (T[:, 3:5] - T[:, 1:3]).reshape(-1)
        r = (d - U @ (U.T @ d)).reshape(-1, 2)
        ok = np.abs(r).max(1) < 4 * 1.48 * np.median(np.abs(r)) + 1e-6
        if ok.all() or attempt == 3 or ok.sum() < min_points:
            break
        rows = rows[ok]
    return rows, U, r


def compress(V, start, end, cells=32, min_points=40):
    """Reduce the displacements of a window to sums over row cells.

    Every regressor of the tone fit depends on a feature only through its row. Summing over cells of
    rows therefore loses only the spread of row times inside a cell: 1/32 of the readout, or under
    1% of the tone at 340 Hz for a readout of 8 ms.

    Parameters
    ----------
    V : VideoData
    start, end : float
        Window, s.
    cells : int
        Row cells per frame.
    min_points : int
        Frame pairs with fewer features are skipped.

    Returns
    -------
    dict or None
        For P frame pairs and C cells:

        tp : [P] time of the first frame, s
        t0, t1 : [P, C] mean row times after tp, s
        M : [P, C, 3, 3] sum of J'J
        G : [P, C, 3, N_SLOW] sum of J' times the slow-motion basis
        b : [P, C, 3] sum of J' times the residual
        rss, dof, sig : residual sum of squares, degrees of freedom, and noise in px
        npt : features used

        None if fewer than 30 frame pairs are usable.
    """
    t0_all, t1_all = V.row_times()
    names = ("t0", "t1", "M", "G", "b", "tp")
    out = {name: [] for name in names}
    rss = dof = n_points = 0
    regular = np.diff(V.t) < 1.5 / V.fps  # no dropped frame between the two
    for i in np.flatnonzero((V.t[:-1] >= start) & (V.t[1:] < end) & regular):
        rows = np.arange(V.ptr[i], V.ptr[i + 1])
        if len(rows) < min_points:
            continue
        rows, U, r = _remove_slow_motion(V, rows, min_points)
        rank = int((np.abs(U).sum(0) > 0).sum())
        cell = np.clip((V.T[rows, 2] / V.h * cells).astype(int), 0, cells - 1)
        count = np.bincount(cell, minlength=cells)
        J = V.J[rows]
        M, G = np.zeros((cells, 3, 3)), np.zeros((cells, 3, N_SLOW))
        b = np.zeros((cells, 3))
        np.add.at(M, cell, np.einsum("nka,nkb->nab", J, J))
        np.add.at(G, cell, np.einsum("nkq,nka->naq", U.reshape(-1, 2, N_SLOW), J))
        np.add.at(b, cell, np.einsum("nka,nk->na", J, r))
        t0 = np.bincount(cell, t0_all[rows], cells) / np.maximum(count, 1)
        t1 = np.bincount(cell, t1_all[rows], cells) / np.maximum(count, 1)
        t0[count == 0], t1[count == 0] = V.t[i], V.t[i + 1]
        for name, value in zip(names, (t0 - V.t[i], t1 - V.t[i], M, G, b, V.t[i])):
            out[name].append(value)
        rss += (r**2).sum()
        dof += 2 * len(rows) - rank
        n_points += len(rows)
    if len(out["tp"]) < 30:
        return None
    sums = {name: np.array(values) for name, values in out.items()}
    sums.update(rss=rss, dof=dof - 6, sig=(rss / dof) ** 0.5, npt=n_points)
    return sums


@njit(parallel=True, fastmath=True, cache=True)
def _scan(tp, t0, t1, M, G, b, f, chirp, tc):
    """Normal equations A [len(f), 6, 6], g [len(f), 6] of the tone at each frequency f, Hz.

    The other arrays are those of `compress`; `chirp` is in Hz/s and the phase is counted from `tc`.
    H collects the products of the tone with the slow-motion basis of one frame pair. The six
    amplitudes are three axes times (cos, -sin). The order of the operations fixes the last digits
    of the results, so keep it when editing.
    """
    nf, P, C, Q = len(f), t0.shape[0], t0.shape[1], G.shape[3]
    A = np.zeros((nf, 6, 6))
    g = np.zeros((nf, 6))
    for q in prange(nf):
        w = 2 * np.pi * f[q]
        k = np.pi * chirp
        H = np.zeros((6, Q))
        for p in range(P):
            H[:] = 0
            for c in range(C):
                x, y = tp[p] + t0[p, c] - tc, tp[p] + t1[p, c] - tc
                a0, a1 = w * x + k * x * x, w * y + k * y * y
                re, im = np.cos(a1) - np.cos(a0), np.sin(a0) - np.sin(a1)
                rr, ii, ri = re * re, im * im, re * im
                for i in range(3):
                    g[q, i] += re * b[p, c, i]
                    g[q, i + 3] += im * b[p, c, i]
                    for j in range(3):
                        m = M[p, c, i, j]
                        A[q, i, j] += rr * m
                        A[q, i + 3, j + 3] += ii * m
                        A[q, i, j + 3] += ri * m
                        A[q, i + 3, j] += ri * m
                    v, h0, h1 = G[p, c, i], H[i], H[i + 3]
                    for l in range(Q):
                        h0[l] += re * v[l]
                    for l in range(Q):
                        h1[l] += im * v[l]
            for i in range(6):
                for j in range(i + 1):
                    z = 0.0
                    for l in range(Q):
                        z += H[i, l] * H[j, l]
                    A[q, i, j] -= z
                    if j < i:
                        A[q, j, i] -= z
    return A, g


def scan(sums, f, chirp=0.0, tp=None):
    """Test one window for a tone at each trial frequency.

    Parameters
    ----------
    sums : dict
        From `compress`.
    f : array
        Trial frequencies, Hz.
    chirp : float
        Rate of change of the frequency, Hz/s.
    tp : array, optional
        Frame pair times to use instead of the true ones, for scrambled copies.

    Returns
    -------
    F : [len(f)]
        F statistic.
    a : [len(f), 3]
        Complex rotation amplitude about the camera axes, rad.
    """
    tp = sums["tp"] if tp is None else tp
    A, g = _scan(
        tp,
        sums["t0"],
        sums["t1"],
        sums["M"],
        sums["G"],
        sums["b"],
        np.asarray(f, float),
        chirp,
        (sums["tp"][0] + sums["tp"][-1]) / 2,
    )
    A = A + 1e-9 * np.trace(A, axis1=1, axis2=2)[:, None, None] * np.eye(6)
    z = np.linalg.solve(A, g[..., None])[..., 0]
    explained = np.clip((g * z).sum(1), 0, 0.999 * sums["rss"])
    F = explained / 6 / ((sums["rss"] - explained) / sums["dof"])
    return F, z[:, :3] + 1j * z[:, 3:]


def frequencies(cfg, fps, step):
    """Search grid, Hz, without the blind bands at multiples of the frame rate."""
    f = np.arange(cfg["fmin"], cfg["fmax"] + step / 2, step)
    return f[distance_to_multiple(f, fps) > cfg["exclude_hz"]]


class BlindGLRT:
    """Estimator for `method.load`; see the description at the top of this file."""

    name, version = "blind constant-tone GLRT", "1.0"

    def estimate(self, V, cfg, log=print):
        """One `Window` per `cfg["window_s"]` seconds of the `VideoData` V."""
        rng = np.random.default_rng(cfg["seed"])
        L = cfg["window_s"]
        step = cfg["grid"] / L
        grid = frequencies(cfg, V.fps, step)
        windows, null_peaks, spectra = [], [], []
        edges = np.arange(V.t[0], V.t[-1] - L + 1e-6, L)
        for a in edges:
            window = Window(float(a), float(a + L))
            windows.append(window)
            sums = compress(V, a, a + L)
            if sums is None:
                window.why = "too few tracked points"
                spectra.append(np.full(len(grid), np.nan))
                null_peaks.append(np.nan)
                continue
            spectra.append(_best_tone(window, sums, grid, step, cfg["chirps"]))
            scrambled = [
                max(
                    scan(sums, grid, chirp, rng.permutation(sums["tp"]))[0].max()
                    for chirp in cfg["chirps"]
                )
                for _ in range(cfg["n_null"])
            ]
            window.extra["null_max"] = [float(x) for x in scrambled]
            null_peaks.append(float(np.mean(scrambled)) if scrambled else np.nan)
            log(
                f"    {a - V.t[0]:6.1f} s  {window.f:7.2f} Hz  F {window.stat:7.1f}  "
                f"scrambled {null_peaks[-1]:6.1f}"
            )
        ratio = _threshold_ratio(windows, null_peaks, cfg)
        for window, null_peak in zip(windows, null_peaks):
            if np.isfinite(null_peak):
                window.threshold = float(ratio * null_peak)
                _decide(window, V, cfg)
        self.spectra = dict(f=grid, t=edges + L / 2, F=np.array(spectra))
        self.info = dict(
            threshold_ratio=float(ratio),
            grid_hz=float(step),
            excluded_half_width_hz=cfg["exclude_hz"],
        )
        return windows


def _best_tone(window, sums, grid, step, chirps):
    """Store the strongest tone and the runner-up in `window`; returns F on the grid."""
    best = None
    for trial in chirps:
        F, _ = scan(sums, grid, trial)
        if best is None or F.max() > best[0].max():
            best = F, trial
    F, chirp = best
    i = int(F.argmax())
    far = np.abs(grid - grid[i]) > 3
    fine = grid[i] + np.arange(-step, step * 1.01, step / 20)
    F_fine, amplitude = scan(sums, fine, chirp)
    j = int(F_fine.argmax())
    window.f, window.stat = float(fine[j]), float(max(F_fine[j], F[i]))
    window.amp_urad = float(1e6 * np.sqrt((np.abs(amplitude[j]) ** 2).sum()))
    window.f2, window.stat2 = float(grid[far][F[far].argmax()]), float(F[far].max())
    window.noise_px = float(sums["sig"])
    window.n_pairs, window.n_points = len(sums["tp"]), sums["npt"]
    window.extra["chirp"] = float(chirp)
    return F


def _threshold_ratio(windows, null_peaks, cfg):
    """Threshold divided by the mean peak of a window's own scrambled copies.

    It allows for the scatter of the scrambled peaks about their mean, pooled over the video. The
    peaks are taken to follow a Gumbel distribution, and `cfg["false_alarm"]` sets its upper tail.
    """
    relative = [
        np.array(window.extra["null_max"]) / peak
        for window, peak in zip(windows, null_peaks)
        if np.isfinite(peak)
    ]
    relative = np.concatenate(relative or [np.ones(2)])
    k = max(cfg["n_null"], 2)
    # Spread of a new draw about the mean of k draws, from their spread about their own mean.
    sd = relative.std() * np.sqrt(k / (k - 1) * (k + 1) / k)
    beta = sd * np.sqrt(6) / np.pi
    gumbel = 1 - 0.5772 * beta - beta * np.log(-np.log(1 - cfg["false_alarm"]))
    return max(cfg["min_ratio"], gumbel)


def _decide(window, V, cfg):
    """Set `called` and `why` once the threshold is known."""
    window.called = bool(window.stat > window.threshold)
    if not window.called:
        window.why = "no line above the threshold"
        return
    line = V.fps / V.frame_pattern
    if (
        V.frame_pattern > 1
        and distance_to_multiple(window.f, line) < cfg["pattern_hz"] / cfg["window_s"]
    ):
        window.called = False
        window.why = f"at a multiple of {line:.2f} Hz, where compression makes false lines"
    elif window.stat < cfg["min_lead"] * window.stat2:
        window.called = False
        window.why = f"two candidates of similar strength ({window.f:.1f} and {window.f2:.1f} Hz)"
