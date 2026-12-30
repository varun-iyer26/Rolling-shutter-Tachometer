"""Evidence for a tone in a window, and the most probable speed track over a flight."""

import numpy as np
from numba import njit

from .blocks import DF, F0, NF

# Position of element (i, j) of a symmetric 6 x 6 matrix among its 21 stored elements.
LUT = np.zeros((6, 6), np.int64)
LUT[np.triu_indices(6)] = np.arange(21)
LUT = np.maximum(LUT, LUT.T)

# Trial states of the 0.5 s windows.
FREQUENCIES = np.arange(62.0, 470.0, 2.0)  # Hz
RATES = np.arange(-240.0, 241.0, 40.0)  # rate of change of the frequency, Hz/s


@njit(cache=True)
def _solve6(A, g):
    """Solution of a symmetric positive definite 6 x 6 system, by Cholesky factorization."""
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


@njit(cache=True)
def _acc(A, g, wt, f, phi, AA, gg, LUT):
    """Add one block to the sums AA and gg.

    The block equations are interpolated linearly to frequency f, weighted by wt, and rotated by the
    phase phi (rad) that the tone has at the middle of the block.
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


@njit(cache=True)
def _logdet6(A):
    """Log determinant of a symmetric positive definite 6 x 6 matrix."""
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


@njit(cache=True)
def evidence(A, g, wt, tb, b0, b1, tc, fs, rs, tau, LUT):
    """Log Bayes factor of a tone against no tone, for every trial frequency and rate of change.

    With the six amplitudes independent, zero-mean and normal with standard deviation tau,

        E = g'(A + I / tau^2)^-1 g / 2 - log det(I + tau^2 A) / 2,

    where A and g are the weighted sums of the block equations, rotated to a common phase.

    Parameters
    ----------
    A, g : [blocks, NF, 21], [blocks, NF, 6]
        Block equations from `blocks.compute_blocks`.
    wt : [blocks]
        Block weights, 1/px^2.
    tb : [blocks]
        Block times, s.
    b0, b1 : int
        Blocks b0 to b1 - 1 are used.
    tc : float
        Time at which the tone has the trial frequency, s.
    fs, rs : [k], [m]
        Trial frequencies (Hz) and rates of change (Hz/s).
    tau : float
        Prior standard deviation of the amplitudes, rad.
    LUT : [6, 6]
        Position of each matrix element among the 21 stored ones.

    Returns
    -------
    [m, k]
    """
    E = np.zeros((len(rs), len(fs)))
    c0 = 12 * np.log(tau)
    for ir in range(len(rs)):
        for k in range(len(fs)):
            AA = np.zeros((6, 6))
            gg = np.zeros(6)
            for b in range(b0, b1):
                x = tb[b] - tc
                _acc(
                    A[b],
                    g[b],
                    wt[b],
                    fs[k] + rs[ir] * x,
                    2 * np.pi * (fs[k] * x + 0.5 * rs[ir] * x * x),
                    AA,
                    gg,
                    LUT,
                )
            for a in range(6):
                AA[a, a] += 1 / tau**2
            z = _solve6(AA, gg)
            fit = 0.5 * (z * gg).sum()
            E[ir, k] = fit - 0.5 * (_logdet6(AA) + c0)
    return E


def block_weights(blocks):
    """Weight of every block, 1/px^2.

    The inverse residual variance is reduced by the median F statistic of the block over all trial
    frequencies, if that is above 1. Noise that is correlated between features raises the statistic
    at every frequency, whereas a real tone raises it at a few.

    Returns
    -------
    weights : [blocks]
        Zero for blocks without an estimate.
    overdispersion : [blocks]
        The median F statistic.
    """
    variance = blocks["s2"]
    usable = np.isfinite(variance) & (variance > 0)
    weights = np.where(usable, 1 / np.where(variance > 0, variance, 1), 0.0)
    overdispersion = np.ones(len(variance))
    for b in np.flatnonzero(weights > 0):
        A = blocks["A"][b][:, LUT].astype(float)
        A = A + 1e-7 * np.trace(A, axis1=1, axis2=2)[:, None, None] * np.eye(6)
        g = blocks["g"][b].astype(float)
        explained = (g * np.linalg.solve(A, g[..., None])[..., 0]).sum(1)
        overdispersion[b] = np.median(explained) / 6 * weights[b]
    return weights / np.maximum(1.0, overdispersion), overdispersion


def window_evidence(blocks, weights, length, hop, tau):
    """Evidence of every state (rate, frequency) in overlapping windows.

    Parameters
    ----------
    blocks : dict
        Result of `blocks.compute_blocks`.
    weights : [blocks]
    length, hop : int
        Window length and spacing, in blocks.
    tau : float
        Prior standard deviation of the amplitudes, rad.

    Returns
    -------
    times : [n]
        Window centers, s.
    first : [n]
        First block of each window.
    E : [n, rates, frequencies]
    """
    t = blocks["t"]
    first = np.arange(0, len(t) - length + 1, hop)
    times = np.array([(t[i] + t[i + length - 1]) / 2 for i in first])
    E = [
        evidence(
            blocks["A"], blocks["g"], weights, t, i, i + length, tc, FREQUENCIES, RATES, tau, LUT
        )
        for i, tc in zip(first, times)
    ]
    return times, first, np.stack(E)


@njit(cache=True)
def _viterbi(E, h, fs, rs, sf, sr, reach):
    """Indices (rate, frequency) of the best path; see `viterbi`."""
    n, R, K = E.shape
    C = E[0].copy()
    P = np.zeros((n, R, K, 2), np.int16)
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
                    x = (fs[k] - sh - fs[0]) / df
                    j0 = int(np.round(x))
                    for j in range(max(0, j0 - reach), min(K, j0 + reach + 1)):
                        v = C[q, j] + pr - 0.5 * ((j - x) * df / sf) ** 2
                        if v > N[r, k]:
                            N[r, k] = v
                            P[t, r, k, 0] = q
                            P[t, r, k, 1] = j
        C = N + E[t]
    o = np.zeros((n, 2), np.int64)
    i = int(np.argmax(C))
    r, k = i // K, i % K
    for t in range(n - 1, -1, -1):
        o[t, 0] = r
        o[t, 1] = k
        if t:
            r, k = P[t, r, k, 0], P[t, r, k, 1]
    return o


def viterbi(E, hop, sf=4.0, sr=80.0, reach=5, scale=0.5):
    """Most probable smooth speed track.

    Parameters
    ----------
    E : [n, rates, frequencies]
        Evidence of every state, limited below at -20.
    hop : float
        Time between windows, s.
    sf : float
        Standard deviation of a step in frequency from the value predicted by the rate, Hz.
    sr : float
        Standard deviation of a step in the rate of change, Hz/s.
    reach : int
        Largest step in frequency from the prediction, in grid steps of 2 Hz.
    scale : float
        Factor on the evidence. One half allows for windows that overlap by half.

    Returns
    -------
    frequency, rate, evidence : [n]
        Hz, Hz/s, and the evidence on the track.
    """
    path = _viterbi(np.maximum(E, -20.0) * scale, hop, FREQUENCIES, RATES, sf, sr, reach)
    r, k = path.T
    return FREQUENCIES[k], RATES[r], E[np.arange(len(E)), r, k]


def refine(blocks, weights, b0, b1, tc, f, r, tau, span=3.0, rate_span=30.0):
    """Largest evidence near a state.

    The first grid has steps of 0.25 Hz and 10 Hz/s; the second has steps of 0.05 Hz and keeps the
    rate of change.

    Parameters
    ----------
    blocks, weights, b0, b1, tc, tau
        As for `evidence`.
    f, r : float
        State to start from, Hz and Hz/s.
    span, rate_span : float
        Half width of the first grid, Hz and Hz/s.

    Returns
    -------
    frequency, rate, evidence : float
    """
    data = blocks["A"], blocks["g"], weights, blocks["t"], b0, b1, tc
    fs = np.arange(max(62.0, f - span), min(468.0, f + span) + 0.01, 0.25)
    rs = np.arange(r - rate_span, r + rate_span + 1, 10.0)
    E = evidence(*data, fs, rs, tau, LUT)
    i, k = np.unravel_index(E.argmax(), E.shape)
    fine = np.arange(fs[k] - 0.25, fs[k] + 0.26, 0.05)
    E = evidence(*data, fine, rs[i : i + 1], tau, LUT)[0]
    j = E.argmax()
    return fine[j], rs[i], E[j]
