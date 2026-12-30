"""Estimators for simulated clips: constant tone, chirp, frequency path, and log-guided.

All of them fit a three-axis tone to the displacements of consecutive frame pairs after ego-motion
is removed from each pair. They differ in the phase history of the tone:

tone, chirp
    Constant frequency, or a linear change of frequency, over the whole window.
path
    Blocks of 0.25 s with half overlap, a linear change within each block, and a Viterbi search
    over frequency and rate of change. This follows Eq. (7) of the paper with the energy of the
    tone in place of the evidence of Eq. (6).
guided
    Phase from the motor log, with scale and clock error searched. It shows whether the vibration
    is present and is not a video-only estimate.

The sums over features are stored per frame pair on a 2 Hz frequency grid, separately for the ten
channels of the simulator, so that a change of amplitude, mount, exposure, or noise needs no new
sums.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from aircraft import MOUNT_DAMPING, exposure_gain, mount_response
from numba import njit
from simulator import N_CHANNELS, Clip, flow_jacobian

FREQUENCY_STEP = 2.0  # Hz, spacing of the stored sums
FREQUENCY_GRID = np.arange(200.0, 520.1, FREQUENCY_STEP)  # Hz
SEARCH_LOW, SEARCH_HIGH = 204, 516  # Hz
PATH_FREQUENCIES = np.arange(204.0, 516.1, 1.0)  # Hz
PATH_RATES = np.arange(-150, 151, 15.0)  # Hz/s
GUARD = 8.0  # Hz, excluded on both sides of every multiple of the frame rate


@dataclass
class PairStatistics:
    """Sufficient statistics of a clip for every frame pair p and grid frequency q.

    Attributes
    ----------
    clip : Clip
    M, N : ndarray, shape (P, Q, 3, 3), complex
        Sums over features of J^T J times |E|^2 and E^2, where E is the change of
        exp(2j pi f t) between the two frames, after ego-motion is removed.
    b : ndarray, shape (P, Q, 3, 10), complex
        Sums of J^T d E for the displacements d of each channel.
    gram : ndarray, shape (P, 10, 10)
        Inner products of the channels, px^2.
    dof : ndarray, shape (P,)
        Residual degrees of freedom.
    """

    clip: Clip
    M: np.ndarray
    N: np.ndarray
    b: np.ndarray
    gram: np.ndarray
    dof: np.ndarray
    _cache: dict = field(default_factory=dict, repr=False)

    def cached(self, key, compute: Callable):
        """Whitened responses do not depend on the channel weights, so they are kept."""
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]


@dataclass
class Condition:
    """Channel weights for one physical condition over a range of pairs.

    Attributes
    ----------
    weights : ndarray, shape (10,)
    residual : float
        Sum of squares of the weighted displacements after ego-motion removal, px^2.
    dof : float
        Residual degrees of freedom.
    amplitude : ndarray, shape (4,)
        Norm of the camera rotation amplitude of each rotor, rad.
    """

    weights: np.ndarray
    residual: float
    dof: float
    amplitude: np.ndarray


def _ego_motion_basis(J, x, y, s):
    """Orthonormal basis of the slow motion in one frame pair.

    It holds a camera rotation that varies as a quadratic in the row s, and a quadratic image
    polynomial for parallax.

    Parameters
    ----------
    J : ndarray, shape (n, 2, 3)
        Jacobians, px/rad.
    x, y : ndarray, shape (n,)
        Normalized image coordinates.
    s : ndarray, shape (n,)
        Row coordinate in [-1, 1].

    Returns
    -------
    ndarray, shape (2 n, rank)
    """
    N = len(x)
    one = np.ones(N)
    zero = np.zeros(N)
    u = x / 1.2
    w = y / 0.75
    B = []
    for e in range(3):
        B += [J[:, :, e], J[:, :, e] * s[:, None], J[:, :, e] * (s**2)[:, None]]
    for q in (one, u, w, u * u, u * w, w * w):
        B += [np.stack([q, zero], 1), np.stack([zero, q], 1)]
    B = np.stack(B, 2).reshape(2 * N, -1)
    B /= np.linalg.norm(B, axis=0)
    U, S, _ = np.linalg.svd(B, full_matrices=False)
    return U[:, S > 1e-6 * S[0]]


def _subtract_track_means(clip, half_width):
    """Subtract from each displacement the mean over the same track in nearby pairs.

    Returns the corrected channels and a flag for features with fewer than half_width + 1 pairs.
    """
    channels, born = clip.channels, clip.born
    P, n_features = channels.shape[:2]
    total = np.zeros_like(channels)
    count = np.zeros((P, n_features, 1, 1), np.float32)
    for o in range(-half_width, half_width + 1):
        i = np.arange(max(0, -o), min(P, P - o))
        same = (born[i] == born[i + o]).astype(np.float32)[:, :, None, None]
        total[i] += channels[i + o] * same
        count[i] += same
    return channels - total / count, count[:, :, 0, 0] < half_width + 1


def pair_statistics(clip, half_width=3):
    """Remove ego-motion from every frame pair and sum over the features.

    Parameters
    ----------
    clip : Clip
    half_width : int, optional
        The mean displacement of each track over this many pairs on both sides is subtracted,
        which removes parallax; 0 turns this off.

    Returns
    -------
    PairStatistics
    """
    channels = clip.channels
    P, n_features = channels.shape[:2]
    n_grid = len(FREQUENCY_GRID)
    focal = clip.camera.focal
    corrected = channels
    if half_width:
        corrected, short = _subtract_track_means(clip, half_width)
    M = np.empty((P, n_grid, 3, 3), np.complex128)
    N = np.empty_like(M)
    b = np.empty((P, n_grid, 3, N_CHANNELS), np.complex64)
    gram = np.empty((P, N_CHANNELS, N_CHANNELS))
    dof = np.empty(P)
    for i in range(P):
        _, Y, Xm, Ym = clip.positions[i]
        J = flow_jacobian(Xm, Ym, focal)
        pair = corrected[i]
        row = (Y + Ym) / 2 / (clip.camera.height / 2 / focal)
        keep = np.ones(n_features, bool) if not half_width else ~short[i]
        # Outliers are found with the ego-motion and the noise only, before vibration is added,
        # so that the selection is the same for all conditions.
        observed = pair[:, :, 0] + pair[:, :, 1]
        for _ in range(4):
            U = _ego_motion_basis(J[keep], Xm[keep], Ym[keep], row[keep])
            r = observed[keep].ravel()
            r = (r - U @ (U.T @ r)).reshape(-1, 2)
            size = abs(r).max(1)
            good = size < 4 * 1.48 * np.median(abs(r))
            if good.all():
                break
            kept = np.flatnonzero(keep)
            keep[kept[~good]] = False
        n = keep.sum()
        Jk = J[keep]
        U = _ego_motion_basis(Jk, Xm[keep], Ym[keep], row[keep])
        R = pair[keep].reshape(-1, N_CHANNELS).astype(float)
        R = R - U @ (U.T @ R)
        t0 = clip.capture_times[i][0][keep] - clip.pair_times[i]
        t1 = clip.capture_times[i][1][keep] - clip.pair_times[i]
        E = np.exp(2j * np.pi * FREQUENCY_GRID[:, None] * t1) - np.exp(
            2j * np.pi * FREQUENCY_GRID[:, None] * t0
        )
        JJ = np.einsum("nak,nal->nkl", Jk, Jk).reshape(n, 9)
        UJ = np.einsum("nar,nak->nrk", U.reshape(n, 2, -1), Jk)
        rank = UJ.shape[1]
        UE = (E @ UJ.reshape(n, -1)).reshape(n_grid, rank, 3)
        M[i] = ((E.real**2 + E.imag**2) @ JJ).reshape(n_grid, 3, 3) - (
            UE.conj().transpose(0, 2, 1) @ UE
        )
        N[i] = ((E * E) @ JJ).reshape(n_grid, 3, 3) - UE.transpose(0, 2, 1) @ UE
        JR = np.einsum("nak,nac->nkc", Jk, R.reshape(n, 2, N_CHANNELS))
        b[i] = (E @ JR.reshape(n, 3 * N_CHANNELS)).reshape(n_grid, 3, N_CHANNELS)
        gram[i] = R.T @ R
        dof[i] = 2 * n - rank
    return PairStatistics(clip, M, N, b, gram, dof)


def make_condition(
    stats,
    start,
    stop,
    scale=1.0,
    mount_hz=None,
    exposure=5e-4,
    noise_scale=1.0,
    vibration=True,
):
    """Channel weights for a physical condition over the pairs start to stop - 1.

    Parameters
    ----------
    stats : PairStatistics
    start, stop : int
        Range of frame pairs.
    scale : float, optional
        Factor on the vibration amplitude.
    mount_hz : float or None, optional
        Natural frequency of the camera mount, Hz; None for a rigid mount.
    exposure : float, optional
        Exposure time, s.
    noise_scale : float, optional
        Factor on the tracker noise.
    vibration : bool, optional
        False removes the vibration, which gives the null distribution.

    Returns
    -------
    Condition
    """
    clip = stats.clip
    if vibration:
        f = clip.mean_speed
        gain = scale * mount_response(f, mount_hz, MOUNT_DAMPING) * exposure_gain(f, exposure)
    else:
        gain = np.zeros(4, complex)
    weights = np.r_[1.0, noise_scale, np.stack([gain.real, gain.imag], 1).ravel()]
    residual = np.einsum("pab,a,b->", stats.gram[start:stop], weights, weights)
    amplitude = np.linalg.norm(clip.amplitude, axis=1) * abs(gain)
    return Condition(weights, residual, stats.dof[start:stop].sum(), amplitude)


@njit(fastmath=True)
def _viterbi(E, hop, sf, ss, dsl, nw):
    """Forward pass of the Viterbi search over frequency and rate of change.

    E: energy [block, frequency, rate]; hop: block spacing (s); sf: standard deviation of the
    frequency step around the prediction (Hz); ss: standard deviation of the change of rate
    (Hz/s); dsl: spacing of the rates (Hz/s); nw: largest deviation from the prediction (Hz). The
    frequency grid has a spacing of 1 Hz. Returns the final scores and the back pointers.
    """
    K, nF, nS = E.shape
    D_ = E[0].copy()
    B = np.zeros((K, nF, nS), np.int32)
    mid = nS // 2
    for k in range(1, K):
        Dn = np.full((nF, nS), -1e18)
        for s in range(nS):
            for s1 in range(max(0, s - 6), min(nS, s + 7)):
                sh = (s + s1 - 2 * mid) * 0.5 * dsl * hop
                ps = ((s - s1) * dsl / ss) ** 2 / 2
                r0 = int(np.rint(sh))
                for w in range(-nw, nw + 1):
                    c = ps + ((r0 + w - sh) / sf) ** 2 / 2
                    off = r0 + w
                    for f in range(max(0, off), min(nF, nF + off)):
                        v = D_[f - off, s1] - c
                        if v > Dn[f, s]:
                            Dn[f, s] = v
                            B[k, f, s] = (f - off) * nS + s1
        D_ = Dn + E[k]
    return D_, B


@njit(fastmath=True)
def _whiten(M, N, b, ix, ph, G, o):
    """Whitened response of every channel to one tone.

    The tone has phase ph[p] (rad) at pair p and uses the stored sums at grid index ix[p]. With
    the 6 x 6 normal matrix G = L L', the output o[:, c] is L^-1 times the right-hand side of
    channel c. The energy explained in a weighted sum of channels is then a squared norm.
    """
    m = np.zeros((3, 3), np.complex128)
    n = np.zeros((3, 3), np.complex128)
    C = b.shape[3]
    v = np.zeros((3, C), np.complex128)
    for p in range(len(ix)):
        q = ix[p]
        e = np.cos(ph[p]) + 1j * np.sin(ph[p])
        e2 = e * e
        for k in range(3):
            for c in range(C):
                v[k, c] += b[p, q, k, c] * e
            for l in range(k, 3):
                m[k, l] += M[p, q, k, l]
                n[k, l] += N[p, q, k, l] * e2
    for k in range(3):
        for l in range(k):
            m[k, l] = np.conj(m[l, k])
            n[k, l] = n[l, k]
    for k in range(3):
        for l in range(3):
            G[k, l] = 0.5 * (m[k, l].real + n[k, l].real)
            G[k + 3, l + 3] = 0.5 * (m[k, l].real - n[k, l].real)
            G[k, l + 3] = -0.5 * (n[k, l].imag + m[k, l].imag)
            G[l + 3, k] = G[k, l + 3]
    tr = 0.0
    for i in range(6):
        tr += G[i, i]
    for i in range(6):
        G[i, i] += 1e-7 * tr
    for i in range(6):
        for j in range(i + 1):
            s = G[i, j]
            for k in range(j):
                s -= G[i, k] * G[j, k]
            if i == j:
                G[i, i] = np.sqrt(max(s, 1e-30))
            else:
                G[i, j] = s / G[j, j]
    for c in range(C):
        for i in range(6):
            s = v[i, c].real if i < 3 else -v[i - 3, c].imag
            for k in range(i):
                s -= G[i, k] * o[k, c]
            o[i, c] = s / G[i, i]


@njit(fastmath=True)
def _whiten_chirps(M, N, b, tc, f0s, sl, fg0, fgd):
    """`_whiten` for every start frequency f0s (Hz) and rate sl (Hz/s); tc: pair times (s)."""
    P = len(tc)
    W = np.empty((len(f0s), len(sl), 6, b.shape[3]), np.float32)
    ix = np.empty(P, np.int64)
    ph = np.empty(P)
    G = np.zeros((6, 6))
    o = np.zeros((6, b.shape[3]))
    nF = M.shape[1]
    for i in range(len(f0s)):
        for j in range(len(sl)):
            for p in range(P):
                q = int(np.rint((f0s[i] + sl[j] * tc[p] - fg0) / fgd))
                ix[p] = min(max(q, 0), nF - 1)
                ph[p] = 2 * np.pi * (f0s[i] * tc[p] + 0.5 * sl[j] * tc[p] ** 2)
            _whiten(M, N, b, ix, ph, G, o)
            W[i, j] = o
    return W


@njit(fastmath=True)
def _whiten_histories(M, N, b, phs, frs, fg0, fgd):
    """`_whiten` for given phase histories phs (rad) and frequency histories frs (Hz)."""
    K = len(phs)
    P = phs.shape[1]
    W = np.empty((K, 6, b.shape[3]), np.float32)
    ix = np.empty(P, np.int64)
    G = np.zeros((6, 6))
    o = np.zeros((6, b.shape[3]))
    for k in range(K):
        for p in range(P):
            ix[p] = min(max(int(np.rint((frs[k, p] - fg0) / fgd)), 0), M.shape[1] - 1)
        _whiten(M, N, b, ix, phs[k], G, o)
        W[k] = o
    return W


def _energy(whitened, weights):
    """Energy explained by the tone (px^2) for the weighted sum of channels."""
    return ((whitened @ weights.astype(np.float32)) ** 2).sum(-1).astype(float)


def _f_statistic(energy, condition):
    """Explained energy per degree of freedom over residual variance."""
    return energy / 6 / ((condition.residual - energy) / (condition.dof - 6))


def _in_guard_band(f, frame_rate, half_width=GUARD):
    """True where f (Hz) lies within half_width of a multiple of the frame rate."""
    return abs((f + frame_rate / 2) % frame_rate - frame_rate / 2) < half_width


def estimate_tone(stats, start, stop, condition, rates=None):
    """Best constant tone, or best linear chirp if rates are given.

    Parameters
    ----------
    stats : PairStatistics
    start, stop : int
        Range of frame pairs.
    condition : Condition
    rates : ndarray, optional
        Rates of change to search, Hz/s.

    Returns
    -------
    frequency : float
        Frequency at the middle of the window, Hz.
    statistic : float
        F statistic of the tone.
    """
    clip = stats.clip
    t = clip.pair_times[start:stop]
    T = (stop - start) / clip.frame_rate
    f = np.arange(SEARCH_LOW, SEARCH_HIGH, 0.25 / T if rates is None else 0.4 / T)
    rates = np.zeros(1) if rates is None else rates
    whitened = stats.cached(
        ("tone", start, stop, len(rates)),
        lambda: _whiten_chirps(
            stats.M[start:stop],
            stats.N[start:stop],
            stats.b[start:stop],
            t - t.mean(),
            f,
            rates,
            FREQUENCY_GRID[0],
            FREQUENCY_STEP,
        ),
    )
    energy = _energy(whitened, condition.weights)
    energy[_in_guard_band(f, clip.frame_rate)] = 0
    i = np.unravel_index(energy.argmax(), energy.shape)
    return f[i[0]], _f_statistic(energy[i], condition)


def estimate_path(stats, start, stop, condition, block_length=0.25):
    """Frequency path through blocks with half overlap.

    Parameters
    ----------
    stats : PairStatistics
    start, stop : int
        Range of frame pairs.
    condition : Condition
    block_length : float, optional
        Length of a block, s; at least four pairs are used.

    Returns
    -------
    frequencies : ndarray, shape (n_blocks,)
        Frequency at the middle of every block, Hz.
    statistic : float
        Score of the path per block.
    times : ndarray, shape (n_blocks,)
        Middle of every block, s.
    """
    clip = stats.clip
    n_block = max(4, int(round(block_length * clip.frame_rate)))
    hop = n_block // 2
    firsts = start + np.arange(0, stop - start - n_block + 1, hop)
    variance = condition.residual / condition.dof
    gains = []
    for a in firsts:
        pairs = slice(a, a + n_block)
        t = clip.pair_times[pairs]
        whitened = stats.cached(
            ("path", a, n_block),
            lambda: _whiten_chirps(
                stats.M[pairs],
                stats.N[pairs],
                stats.b[pairs],
                t - t.mean(),
                PATH_FREQUENCIES,
                PATH_RATES,
                FREQUENCY_GRID[0],
                FREQUENCY_STEP,
            ),
        )
        gain = _energy(whitened, condition.weights) / variance / 2
        # The median over frequency lowers the weight of a block that responds to every tone.
        gain -= np.median(gain.max(1))
        gain[_in_guard_band(PATH_FREQUENCIES, clip.frame_rate)] = 0
        gains.append(gain)
    scores, back = _viterbi(np.stack(gains), hop / clip.frame_rate, 1.5, 45.0, 15.0, 4)
    state = int(scores.argmax())
    best = scores.ravel()[state]
    states = [state]
    for k in range(len(firsts) - 1, 0, -1):
        states.append(int(back[k].ravel()[states[-1]]))
    frequencies = PATH_FREQUENCIES[np.array(states[::-1]) // len(PATH_RATES)]
    times = np.array([clip.pair_times[a : a + n_block].mean() for a in firsts])
    return frequencies, best / len(firsts), times


def guided_statistics(stats, start, stop, condition, scale=None):
    """F statistic of a tone that follows the logged speed of each rotor.

    Clock errors of -5, 0, and 5 ms are searched, and by default a scale of the logged speed from
    1.0045 to 1.0136.

    Parameters
    ----------
    stats : PairStatistics
    start, stop : int
        Range of frame pairs.
    condition : Condition
    scale : float, optional
        Fixed scale of the logged speed.

    Returns
    -------
    ndarray, shape (4,)
    """
    clip = stats.clip
    t = clip.pair_times[start:stop]
    T = (stop - start) / clip.frame_rate
    if scale is None:
        scales = np.arange(1.0045, 1.0136, min(0.002, 0.2 / T / 330))
    else:
        scales = np.array([scale])
    out = []
    for k in range(4):

        def whitened_histories():
            phases = []
            frequencies = []
            for lag in (-0.005, 0, 0.005):
                phase = np.interp(t - lag, clip.times, clip.logged_phase[k])
                f = np.gradient(phase, t) / 2 / np.pi
                for q in scales:
                    phases.append(phase * q)
                    frequencies.append(f * q)
            return _whiten_histories(
                stats.M[start:stop],
                stats.N[start:stop],
                stats.b[start:stop],
                np.array(phases),
                np.array(frequencies),
                FREQUENCY_GRID[0],
                FREQUENCY_STEP,
            )

        key = ("guided", start, stop, k, scale is not None)
        energy = _energy(stats.cached(key, whitened_histories), condition.weights)
        out.append(_f_statistic(energy.max(), condition))
    return np.array(out)
