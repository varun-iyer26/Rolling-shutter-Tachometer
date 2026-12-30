"""Numerics of the default estimator (path.py): block fits, tone evidence and the search for a path.

The model of one block, about ten frame pairs, is the one in Sec. II of the paper:

    d = N beta + B(f, r) alpha + e

`d` holds the feature displacements. The nuisance matrix N holds a cubic spline for the slow camera
rotation and, for each track, polynomials in time. B holds the vibration at trial frequency f and
rate of change r. Eliminating N leaves a 6x6 matrix and a 6-vector per frequency and block, which
can be added over blocks after a phase rotation.

The numerics are those of the estimator in experiments/heldout with three changes: the frame size
and lens come from the video, one Jacobian per displacement (at its midpoint) serves both of its
ends, and the compiled functions release the GIL so that blocks run in parallel threads.

Notation and array shapes in the block fit
------------------------------------------
n         displacements in the block, sorted by track and then by time
ptr       [tracks + 1]  rows of track s are ptr[s]:ptr[s+1]
d         [n, 2]        displacement between two frames, px
J0, J1    [n, 2, 3]     px per rad of camera rotation at the first and second position
t0, t1    [n]           capture times of the two positions, s
w         [n]           weights; every row is multiplied by sqrt(w)
P         [n, q]        orthonormal polynomials in time of each track, times sqrt(w)
ts, dk, K               start, knot spacing (s) and number of coefficients per axis of the spline
S         [2n, 3K]      spline part of N (never stored): S times the spline coefficients is
                        J1 theta(t1) - J0 theta(t0), with theta the slow camera rotation
X         [2n, 6]       tone matrix B at one trial tone (never stored)
P'        projection that removes the polynomials of every track
G = S'P'S  [3K, 3K],  b = S'P'd  [3K]
A = X'P'X  [6, 6],    g = X'P'd  [6],    M = S'P'X  [3K, 6]

Notation in the tone search
---------------------------
fs, rs    trial frequencies, Hz, and rates of change, Hz/s
A         [blocks, NF, 21]  upper triangle of the reduced 6x6 matrix on the stored frequency grid
g         [blocks, NF, 6]   reduced right-hand side on the same grid
wt        [blocks]          weight 1/s_b^2 of each block
tb, tc    middle of each block, and of the window whose phase is the reference, s
tau       prior standard deviation of the six tone amplitudes, rad
E         [windows, len(rs), len(fs)]  log evidence for a tone over no tone

The six amplitudes are three axes times (cos, -sin). Loops over frequency are innermost in
`_tone_normal` so that they vectorize. The order of the operations in the compiled functions fixes
the last digits of the results, so keep it when editing.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.linalg import solve_triangular

# ---- fit of one block


@dataclass
class Block:
    """Displacements of one block (notation above) and, after `fit_ego`, its slow-motion fit."""

    ptr: np.ndarray
    d: np.ndarray
    J0: np.ndarray
    J1: np.ndarray
    t0: np.ndarray
    t1: np.ndarray
    w: np.ndarray
    speed: float  # median image speed, px/s
    npt: float  # displacements per frame pair

    # set by fit_ego
    P: np.ndarray | None = None
    L: np.ndarray | None = None  # Cholesky factor of the regularized G
    b: np.ndarray | None = None
    ts0: float = 0.0  # start and knot spacing of the spline, s
    dk: float = 0.0
    K: int = 0
    tm: float = 0.0  # time at which the tone has phase zero, s
    scale: float = float("nan")  # robust noise per axis, px
    dof: int = 0
    s2: float = float("nan")  # residual variance, px^2


@njit(nogil=True, cache=True, fastmath=True)
def _bspline(t, t0, dk):
    """Index of the first of the four cubic B-splines that are non-zero at t, and their values."""
    u = (t - t0) / dk
    i = int(np.floor(u))
    u -= i
    return i, (
        (1 - u) ** 3 / 6,
        (3 * u**3 - 6 * u * u + 4) / 6,
        (-3 * u**3 + 3 * u * u + 3 * u + 1) / 6,
        u**3 / 6,
    )


@njit(nogil=True, cache=True, fastmath=True)
def _polybasis(ptr, tm, w, q):
    """Weighted orthonormal polynomials (degree 0..q-1) in time for each track.

    `tm` is the mid time of each displacement. Gram-Schmidt runs twice for accuracy. The rows
    already carry sqrt(w).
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


@njit(nogil=True, cache=True, fastmath=True)
def _spline_normal(ptr, d, w, J0, J1, t0, t1, P, ts, dk, K):
    """G = S'P'S, b = S'P'd and the residual sum of squares of d after removing the polynomials.

    C and dd collect the products of P with S and d for one track. A row of S has 24 non-zero
    entries, held in idx and val.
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
            i0, b0 = _bspline(t0[i], ts, dk)
            i1, b1 = _bspline(t1[i], ts, dk)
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


@njit(nogil=True, cache=True, fastmath=True, error_model="numpy")
def _tone_normal(ptr, d, w, J0, J1, t0, t1, P, ts, dk, K, fs, rs, tm):
    """A [6, 6, tones], g [6, tones] and M [3K, 6, tones] for the tones (fs, rs).

    A row of X is J (cos p1 - cos p0), -J (sin p1 - sin p0), with J the mean of J0 and J1 and p0, p1
    the phases at t0 and t1, counted from time `tm`. Only the lower triangle of A is complete.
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
            i0, b0 = _bspline(t0[i], ts, dk)
            i1, b1 = _bspline(t1[i], ts, dk)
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


@njit(nogil=True, cache=True, fastmath=True)
def _subtract_spline(c, d, J0, J1, t0, t1, ts, dk):
    """Displacements minus the motion given by the spline coefficients c [3K]."""
    r = d.copy()
    for i in range(len(d)):
        i0, b0 = _bspline(t0[i], ts, dk)
        i1, b1 = _bspline(t1[i], ts, dk)
        for a in range(3):
            v0 = 0.0
            v1 = 0.0
            for h in range(4):
                v0 += b0[h] * c[3 * (i0 + h) + a]
                v1 += b1[h] * c[3 * (i1 + h) + a]
            for k in range(2):
                r[i, k] -= J1[i, k, a] * v1 - J0[i, k, a] * v0
    return r


def _residual_without_polynomials(block, r):
    """Residuals `r` [n, 2] times sqrt(w), with the polynomials of every track projected out."""
    y = r * np.sqrt(block.w)[:, None]
    for c in range(2):
        z = np.add.reduceat(block.P * y[:, c : c + 1], block.ptr[:-1], 0)
        y[:, c] -= (block.P * np.repeat(z, np.diff(block.ptr), 0)).sum(1)
    return y


def fit_ego(block, dk=1 / 240, q=3, iters=3, ridge=1e-6, nu=3.0):
    """Fit the slow motion of a block without a tone, by reweighted least squares.

    Parameters
    ----------
    block : Block
        Its weights and the fields "set by fit_ego" are overwritten.
    dk : float
        Knot spacing of the rotation spline, s.
    q : int
        Polynomial terms per track and image axis (2: a straight line in time).
    iters : int
        Number of fits. All but the last are followed by new Student-t weights with `nu` degrees of
        freedom.
    ridge : float
        Regularization of the spline, relative to the mean diagonal of G.
    """
    lo = min(block.t0.min(), block.t1.min())
    hi = max(block.t0.max(), block.t1.max())
    block.dk = dk
    block.ts0 = lo - dk * 3 - 1e-9
    block.K = int(np.ceil((hi - block.ts0) / dk)) + 4
    block.tm = (lo + hi) / 2
    tm = (block.t0 + block.t1) / 2 - block.tm
    block.w[:] = 1.0
    motion = (block.J0, block.J1, block.t0, block.t1)
    for it in range(iters):
        block.P = _polybasis(block.ptr, tm, block.w, q)
        G, b, rss = _spline_normal(
            block.ptr, block.d, block.w, *motion, block.P, block.ts0, dk, block.K
        )
        reg = ridge * np.trace(G) / len(G)
        G[np.diag_indices(len(G))] += reg
        block.L = np.linalg.cholesky(G)
        block.b = b
        c = np.linalg.solve(block.L.T, np.linalg.solve(block.L, b))
        rss = rss - b @ c
        r = _subtract_spline(c, block.d, *motion, block.ts0, dk)
        e = _residual_without_polynomials(block, r) / np.sqrt(block.w)[:, None]
        block.scale = 1.48 * np.median(np.abs(e))
        if it < iters - 1:
            block.w = (nu + 2) / (nu + (e**2).sum(1) / block.scale**2)
            block.w[np.abs(e).max(1) > 6 * block.scale] = 1e-6
    good = block.w > 1e-3
    block.dof = 2 * good.sum() - 2 * q * (len(block.ptr) - 1) - 3 * block.K
    block.s2 = rss / max(block.dof, 50)


def normal(block, fs, chunk=128):
    """Reduced normal equations of each trial tone, after removing all slow motion.

    Parameters
    ----------
    block : Block
        After `fit_ego`.
    fs : array
        Trial frequencies, Hz; constant within the block.
    chunk : int
        Frequencies handled at a time, to bound the memory.

    Returns
    -------
    A : [len(fs), 6, 6]
    g : [len(fs), 6]
        The first three amplitudes are the cosine part of the rotation about each axis, the last
        three the negative sine part. Not yet divided by the noise variance.
    """
    fs = np.asarray(fs, float)
    rs = np.zeros(len(fs))
    A_all, g_all = np.zeros((len(fs), 6, 6)), np.zeros((len(fs), 6))
    z = solve_triangular(block.L, block.b, lower=True)
    n3 = len(block.b)
    for a in range(0, len(fs), chunk):
        s = slice(a, a + chunk)
        A, g, M = _tone_normal(
            block.ptr,
            block.d,
            block.w,
            block.J0,
            block.J1,
            block.t0,
            block.t1,
            block.P,
            block.ts0,
            block.dk,
            block.K,
            fs[s],
            rs[s],
            block.tm,
        )
        A = A.transpose(2, 0, 1)
        A = np.tril(A) + np.tril(A, -1).transpose(0, 2, 1)
        n = len(A)
        Y = solve_triangular(block.L, M.reshape(n3, -1), lower=True, check_finite=False)
        Y = Y.reshape(n3, 6, n)
        A_all[s] = A - np.einsum("kae,kbe->eab", Y, Y)
        g_all[s] = g.T - np.einsum("kae,k->ea", Y, z)
    return A_all, g_all


# ---- blocks added coherently

# Frequency grid on which A and g of each block are stored; values between are interpolated.
F0, DF, NF = 60.0, 2.0, 211
STORED_FREQUENCIES = F0 + DF * np.arange(NF)

# Trial states of the path search.
FS = np.arange(62.0, 470.0, 2.0)
RS = np.arange(-240.0, 241.0, 40.0)

# A symmetric 6x6 matrix is stored as its upper triangle: A6[UPPER] is the vector v[21], and
# v[LUT] is the full matrix again.
UPPER = np.triu_indices(6)
LUT = np.zeros((6, 6), np.int64)
LUT[UPPER] = np.arange(21)
LUT = np.maximum(LUT, LUT.T)


def block_weights(A, g, s2):
    """Weight 1/s_b^2 of each block, reduced where the block responds to every trial tone.

    Noise that is correlated between features inflates the energy of all tones. The variance is
    therefore multiplied by max(1, kappa), where kappa is the median over frequencies of the tone
    energy per degree of freedom.

    Parameters
    ----------
    A : [blocks, NF, 21]
    g : [blocks, NF, 6]
    s2 : [blocks]
        Residual variance, px^2; infinite for blocks that could not be fitted.

    Returns
    -------
    weights, kappa : [blocks]
    """
    usable = np.isfinite(s2) & (s2 > 0)
    weights = np.where(usable, 1 / np.where(s2 > 0, s2, 1), 0.0)
    kappa = np.ones(len(s2))
    for b in np.flatnonzero(weights > 0):
        M = A[b][:, LUT].astype(float)
        M = M + 1e-7 * np.trace(M, axis1=1, axis2=2)[:, None, None] * np.eye(6)
        h = g[b].astype(float)
        energy = (h * np.linalg.solve(M, h[..., None])[..., 0]).sum(1)
        kappa[b] = np.median(energy) / 6 * weights[b]
    return weights / np.maximum(1.0, kappa), kappa


@njit(nogil=True, cache=True)
def _solve6(A, g):
    """Solution x of A x = g for a symmetric positive definite 6x6 matrix, by Cholesky."""
    L = np.zeros((6, 6))
    y = np.zeros(6)
    x = np.zeros(6)
    for i in range(6):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                L[i, i] = np.sqrt(max(s, 1e-30))
            else:
                L[i, j] = s / L[j, j]
    for i in range(6):
        s = g[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    for i in range(5, -1, -1):
        s = y[i]
        for k in range(i + 1, 6):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    return x


@njit(nogil=True, cache=True)
def _logdet6(A):
    """Log determinant of a symmetric positive definite 6x6 matrix."""
    L = np.zeros((6, 6))
    d = 0.0
    for i in range(6):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                L[i, i] = np.sqrt(max(s, 1e-30))
                d += 2 * np.log(L[i, i])
            else:
                L[i, j] = s / L[j, j]
    return d


@njit(nogil=True, cache=True)
def _add_block(A, g, wt, f, phi, AA, gg, LUT):
    """Add one block (A [NF, 21], g [NF, 6]) at frequency f, turned by the phase phi, to AA and gg.

    A and g are interpolated linearly on the stored grid. Frequencies outside it add nothing.
    """
    u = (f - F0) / DF
    i = int(np.floor(u))
    if i < 0 or i >= NF - 1 or wt <= 0:
        return
    u -= i
    c, s = np.cos(phi), np.sin(phi)
    B = np.zeros((6, 6))
    h = np.zeros(6)
    for a in range(6):
        h[a] = wt * ((1 - u) * g[i, a] + u * g[i + 1, a])
        for b in range(6):
            B[a, b] = wt * ((1 - u) * A[i, LUT[a, b]] + u * A[i + 1, LUT[a, b]])
    for a in range(3):
        gg[a] += c * h[a] + s * h[a + 3]
        gg[a + 3] += -s * h[a] + c * h[a + 3]
        for b in range(3):
            p, q, r, t = B[a, b], B[a, b + 3], B[a + 3, b], B[a + 3, b + 3]
            AA[a, b] += c * c * p + c * s * (q + r) + s * s * t
            AA[a, b + 3] += -c * s * p + c * c * q - s * s * r + c * s * t
            AA[a + 3, b] += -c * s * p - s * s * q + c * c * r + c * s * t
            AA[a + 3, b + 3] += s * s * p - c * s * (q + r) + c * c * t


@njit(nogil=True, cache=True)
def _log_evidence(AA, gg, tau):
    """Log Bayes factor of a tone with independent N(0, tau^2) amplitudes against no tone.

    This is E(f, r) in Sec. II of the paper: g'(A + I/tau^2)^-1 g / 2 - log det(I + tau^2 A) / 2,
    for the summed AA and gg. AA is changed.
    """
    for a in range(6):
        AA[a, a] += 1 / tau**2
    z = _solve6(AA, gg)
    return 0.5 * (z * gg).sum() - 0.5 * (_logdet6(AA) + 12 * np.log(tau))


@njit(nogil=True, cache=True)
def evidence(A, g, wt, tb, b0, b1, tc, fs, rs, tau, LUT):
    """Evidence [len(rs), len(fs)] of every trial state in the window of blocks b0..b1-1."""
    E = np.zeros((len(rs), len(fs)))
    for ir in range(len(rs)):
        for k in range(len(fs)):
            AA = np.zeros((6, 6))
            gg = np.zeros(6)
            for b in range(b0, b1):
                x = tb[b] - tc
                f = fs[k] + rs[ir] * x
                phase = 2 * np.pi * (fs[k] * x + 0.5 * rs[ir] * x * x)
                _add_block(A[b], g[b], wt[b], f, phase, AA, gg, LUT)
            E[ir, k] = _log_evidence(AA, gg, tau)
    return E


@njit(nogil=True, cache=True)
def track_evidence(A, g, wt, b0, b1, f, phase, tau, LUT):
    """Evidence of a tone with a given frequency and phase in each of the blocks b0..b1-1."""
    AA, gg = np.zeros((6, 6)), np.zeros(6)
    for b in range(b0, b1):
        _add_block(A[b], g[b], wt[b], f[b - b0], phase[b - b0], AA, gg, LUT)
    return _log_evidence(AA, gg, tau)


# ---- path through the windows


@njit(nogil=True, cache=True)
def _viterbi(E, h, fs, rs, sf, sr, reach):
    """Indices (rate, frequency) of the best path, [windows, 2]; see `viterbi` for the arguments."""
    n, R, K = E.shape
    C = E[0].copy()  # best total up to the present window, for each state
    P = np.zeros((n, R, K, 2), np.int16)  # the state it came from
    df = fs[1] - fs[0]
    for t in range(1, n):
        N = np.full((R, K), -1e18)
        for r in range(R):
            for q in range(R):
                pr = -0.5 * ((rs[r] - rs[q]) / sr) ** 2
                if pr < -8:
                    continue
                sh = 0.5 * (rs[r] + rs[q]) * h
                for k in range(K):
                    x = (fs[k] - sh - fs[0]) / df  # where the rates predict the last frequency
                    j0 = int(np.round(x))
                    for j in range(max(0, j0 - reach), min(K, j0 + reach + 1)):
                        v = C[q, j] + pr - 0.5 * ((j - x) * df / sf) ** 2
                        if v > N[r, k]:
                            N[r, k] = v
                            P[t, r, k, 0] = q
                            P[t, r, k, 1] = j
        C = N + E[t]
    path = np.zeros((n, 2), np.int64)
    i = int(np.argmax(C))
    r, k = i // K, i % K
    for t in range(n - 1, -1, -1):
        path[t, 0] = r
        path[t, 1] = k
        if t:
            r, k = P[t, r, k, 0], P[t, r, k, 1]
    return path


def viterbi(E, h, fs, rs=RS, sf=4.0, sr=80.0, reach=5, scale=0.5):
    """Most probable smooth path through the windows.

    Parameters
    ----------
    E : [windows, len(rs), len(fs)]
        Evidence; values below -20 count as -20.
    h : float
        Time between windows, s.
    fs, rs : array
        Trial frequencies, Hz (evenly spaced), and rates of change, Hz/s.
    sf, sr : float
        Standard deviations of a step in frequency (after the change given by the rates), Hz, and in
        rate, Hz/s.
    reach : int
        Largest step in frequency, in grid points.
    scale : float
        Factor on the evidence; below 1 because neighboring windows share blocks.

    Returns
    -------
    f, r, e : [windows]
        Frequency, rate of change and evidence on the path.
    """
    path = _viterbi(np.maximum(E, -20.0) * scale, h, fs, rs, sf, sr, reach)
    return fs[path[:, 1]], rs[path[:, 0]], E[np.arange(len(E)), path[:, 0], path[:, 1]]


def refine(A, g, wt, tb, b0, b1, tc, f, r, tau, span=3.0, rspan=30.0):
    """Frequency, Hz, of the largest evidence within `span` Hz and `rspan` Hz/s of the state (f, r).

    The grid is 0.25 Hz by 10 Hz/s, followed by 0.05 Hz steps at the best rate.
    """
    fs = np.arange(max(62.0, f - span), min(468.0, f + span) + 0.01, 0.25)
    rs = np.arange(r - rspan, r + rspan + 1, 10.0)
    E = evidence(A, g, wt, tb, b0, b1, tc, fs, rs, tau, LUT)
    i, k = np.unravel_index(E.argmax(), E.shape)
    fine = np.arange(fs[k] - 0.25, fs[k] + 0.26, 0.05)
    E = evidence(A, g, wt, tb, b0, b1, tc, fine, rs[i : i + 1], tau, LUT)
    return fine[E[0].argmax()]
