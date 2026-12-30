"""Scale of the logged rotor speed, from the log alone.

On the aircraft this was written for, the logged eRPM was 0.4 to 1.2% below the rotor line in the
unfiltered gyro (cause unknown), which is as large as the scoring tolerance. One factor is fitted
per rotor. For a trial factor q, the rotor's phase is q times the integral of its eRPM. The gyro,
cut into 250 ms pieces, is regressed on the cosine and sine of all rotor phases, and the q that
explains the most energy wins. The video plays no part. The same fit decides whether the logged
rotor speed can be trusted as a reference at all.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .numerics import cumulative_integral, interp_columns

BAND = (180.0, 490.0)  # Hz
PIECE = 0.25  # s


def _pieces(motion, t_log, speeds, limit=160):
    """(gyro, rotor phases) of up to `limit` pieces of the log in which all rotors are in BAND."""
    t, rate = motion["t"], motion["rate"]
    n = int(PIECE * rate)
    gyro = sosfiltfilt(butter(4, BAND, "band", fs=rate, output="sos"), motion["gyro"], axis=0)
    phase = interp_columns(t, t_log, cumulative_integral(t_log, speeds)) * 2 * np.pi
    f = interp_columns(t, t_log, speeds)
    starts = [
        i
        for i in range(0, len(gyro) - n, n)
        if (f[i : i + n] > BAND[0]).all()
        and (f[i : i + n] < BAND[1]).all()
        and t[i + n] - t[i] < 1.1 * PIECE  # no gap in the log
    ]
    if starts:
        chosen = np.linspace(0, len(starts) - 1, min(limit, len(starts))).astype(int)
        starts = [starts[i] for i in np.unique(chosen)]
    return [(gyro[i : i + n], phase[i : i + n] - phase[i : i + n].mean(0)) for i in starts]


def _explained(pieces, scale):
    """[pieces, 2] gyro energy explained by the rotor lines, and total gyro energy."""
    out = np.empty((len(pieces), 2))
    for i, (gyro, phase) in enumerate(pieces):
        X = np.concatenate([np.cos(phase * scale), np.sin(phase * scale)], 1)
        A, b = X.T @ X, X.T @ gyro
        z = np.linalg.solve(A + 1e-6 * len(gyro) * np.eye(len(A)), b)
        out[i] = (b * z).sum(), (gyro * gyro).sum()
    return out


def _mean_share(pieces, scale):
    """Mean over pieces of the share of the gyro energy explained by the rotor lines."""
    e = _explained(pieces, scale)
    return (e[:, 0] / e[:, 1]).mean()


def _best_scale(pieces, n_rotors, lo, hi):
    """Factor per rotor: a common grid search, then coordinate search with two finer steps."""
    common = np.arange(lo, hi + 1e-9, 0.002)
    shares = [_mean_share(pieces, np.full(n_rotors, q)) for q in common]
    scale = np.full(n_rotors, common[np.argmax(shares)])
    for step in (0.002, 0.0005):
        for _ in range(2):
            for k in range(n_rotors):
                this_rotor = np.arange(n_rotors) == k
                trials = [np.where(this_rotor, scale[k] + step * j, scale) for j in range(-4, 5)]
                shares = [_mean_share(pieces, trial) for trial in trials]
                scale = trials[int(np.argmax(shares))]
    return scale


def fit(motion, t_log, speeds, lo=0.98, hi=1.03):
    """Fit the factor between logged and true rotor speed for each rotor.

    Parameters
    ----------
    motion : dict
        From `logs.motion`.
    t_log, speeds : [n], [n, rotors]
        Log time, s, and logged rotor speeds, Hz, from `logs.truth`.
    lo, hi : float
        Search range of the factor.

    Returns
    -------
    dict
        ok : whether the factors can be used
        why : the reason if not

        and, if a fit was possible,

        scale : [rotors] factors
        explained, explained_raw : share of the gyro energy in BAND explained with and without them
        spread : largest difference between the fits to two halves of the pieces
        pieces : number of pieces
    """
    if not motion["unfiltered"] or motion["rate"] < 2.2 * BAND[1]:
        return dict(ok=False, why="needs gyroUnfilt logged at 1.1 kHz or faster")
    pieces = _pieces(motion, t_log, speeds)
    if len(pieces) < 12:
        return dict(ok=False, why="too little flight between 180 and 490 Hz")
    n_rotors = speeds.shape[1]
    scale = _best_scale(pieces, n_rotors, lo, hi)
    explained = _mean_share(pieces, scale)
    explained_raw = _mean_share(pieces, np.ones(n_rotors))
    half_a = _best_scale(pieces[::2], n_rotors, lo, hi)
    half_b = _best_scale(pieces[1::2], n_rotors, lo, hi)
    spread = float(np.abs(half_a - half_b).max())
    why = ""
    if explained < 0.1:
        why = f"rotor lines explain only {100 * explained:.0f}% of the gyro's 180-490 Hz energy"
    elif (scale < lo + 0.002).any() or (scale > hi - 0.002).any():
        why = "best factor lies at the edge of the search"
    elif spread > 0.006:
        why = f"two halves of the log disagree by {100 * spread:.1f}%"
    return dict(
        ok=not why,
        why=why,
        scale=scale,
        explained=float(explained),
        explained_raw=float(explained_raw),
        spread=spread,
        pieces=len(pieces),
    )
