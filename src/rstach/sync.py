"""Match a video to a log by slow rotation, with a score, an error estimate and a refusal.

The rotor speeds play no part, and nothing here is adjusted to make a rotor line fit.

For each trial offset, the camera's rotation rates (3 axes) are regressed on the gyro's (3 axes)
with a free 3x3 matrix. The right offset gives a high R2, a clear margin over every other offset,
and a matrix close to a pure rotation (the way the camera is mounted). A wrong log fails these
tests.

Betaflight's gyro axes are x forward, y left, z up. They are right-handed like the camera axes, so
the matrix from gyro to camera is a proper rotation.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .numerics import cumulative_integral, interp_columns

FS = 100.0  # rate at which both signals are compared, Hz
BAND = [0.15, 8.0]  # slow motion used for matching, Hz
MAX_DRIFT = 6e-3  # largest believable relative difference between the two clocks
BLOCK = 200  # samples (2 s) per block of the bootstrap; also the shortest piece fitted


def resample(t, x):
    """Uniform 100 Hz series of the columns of `x`, averaged so that vibration cannot fold in.

    Returns the times of the bin centers and the bin means.
    """
    edges = np.arange(t[0], t[-1], 1 / FS)
    F = interp_columns(np.r_[edges, edges[-1] + 1 / FS], t, cumulative_integral(t, x))
    return edges + 0.5 / FS, np.diff(F, axis=0) * FS


def _band_pass(x):
    return sosfiltfilt(butter(3, BAND, "band", fs=FS, output="sos"), x, axis=0)


def _scan_offsets(gyro, camera, lags, min_len):
    """R2 of the regression of camera[i] on gyro[i + lag] at each integer lag; -1 if too short.

    The cross products come from FFTs and the energies from running sums, so all lags cost little.
    """
    n_gyro, n_camera = len(gyro), len(camera)
    size = int(2 ** np.ceil(np.log2(n_gyro + n_camera)))
    fG, fC = np.fft.rfft(gyro, size, 0), np.fft.rfft(camera, size, 0)
    at = lags % size
    XY = np.stack(
        [[np.fft.irfft(fG[:, a] * np.conj(fC[:, b]), size)[at] for b in range(3)] for a in range(3)]
    )  # [3, 3, lags]
    outer = np.cumsum(gyro[:, :, None] * gyro[:, None, :], 0)
    sum_gyro = np.concatenate([np.zeros((1, 3, 3)), outer])
    sum_camera = np.r_[0, np.cumsum((camera**2).sum(1))]
    a = np.clip(lags, 0, n_gyro)
    b = np.maximum(a, np.clip(lags + n_camera, 0, n_gyro))
    XX = sum_gyro[b] - sum_gyro[a]
    YY = sum_camera[np.clip(b - lags, 0, n_camera)] - sum_camera[np.clip(a - lags, 0, n_camera)]
    r2 = np.full(len(lags), -1.0)
    ok = b - a >= min_len
    if ok.any():
        X = (
            XX[ok]
            + 1e-9 * np.trace(XX[ok], axis1=1, axis2=2)[:, None, None] * np.eye(3)
            + 1e-30 * np.eye(3)
        )
        q = np.moveaxis(XY[:, :, ok], 2, 0)
        r2[ok] = np.einsum("lab,lab->l", q, np.linalg.solve(X, q)) / np.maximum(YY[ok], 1e-30)
    return r2


def _parabola_peak(y):
    """Position of the extremum of the parabola through y at -1, 0, 1."""
    return (y[0] - y[2]) / (2 * (y[0] - 2 * y[1] + y[2]))


def _fit_matrix(gyro, camera):
    """3x3 matrix with camera = matrix @ gyro, by least squares."""
    return np.linalg.lstsq(gyro, camera, rcond=None)[0].T


def _offset_error(gyro, camera, matrix, step=3, draws=200):
    """Block bootstrap standard error of the offset between two aligned signals, s.

    The squared error is computed `step` samples to either side of the offset. The peak of the
    parabola through the three values, for redrawn sets of blocks, scatters like the offset.
    """
    first, last = step, len(gyro) - step
    k = (last - first) // BLOCK
    if k < 4:
        return np.inf
    E = np.empty((k, 3))
    for i in range(k):
        a, b = first + BLOCK * i, first + BLOCK * (i + 1)
        for j, d in enumerate((-step, 0, step)):
            E[i, j] = ((camera[a:b] - gyro[a + d : b + d] @ matrix.T) ** 2).sum()
    e = E[np.random.default_rng(0).integers(0, k, (draws, k))].sum(1)
    curvature = e[:, 0] - 2 * e[:, 1] + e[:, 2]
    x = step * (e[:, 0] - e[:, 2]) / (2 * np.where(curvature > 0, curvature, np.inf))
    return float(x.std() / FS)


def _robust_line(t, y):
    """(slope, intercept) of a straight line, with weights that fall with the residual."""
    w = np.ones(len(t))
    for _ in range(8):
        line = np.polyfit(t, y, 1, w=w)
        r = np.abs(y - np.polyval(line, t))
        w = 1 / np.maximum(r, max(np.median(r), 1e-3)) ** 0.5
    return line


class _Alignment:
    """The two filtered 100 Hz signals, compared over the part of the video that the log covers."""

    def __init__(self, t_camera, camera, t_gyro, gyro, start, end):
        self.t, self.camera = t_camera, camera
        self.t_gyro, self.gyro = t_gyro, gyro
        self.start, self.end = start, end  # samples of the video covered by the log

    def gyro_at(self, offset, drift, i, j):
        """Gyro at the video samples i..j-1, for t_log = t_video (1 + drift) + offset."""
        return interp_columns(self.t[i:j] * (1 + drift) + offset, self.t_gyro, self.gyro)

    def local_offsets(self, matrix, offset, drift, reference, half_width):
        """Best offset of each piece of about 8 s, searched around the present line.

        Returns rows (middle of the piece, s; offset from `reference`, s; R2). The offset is NaN if
        the best value lies at the edge of the search.
        """
        n = max(3, min(12, int((self.end - self.start) / FS / 8)))
        edges = np.linspace(self.start, self.end, n + 1).astype(int)
        trials = np.arange(-half_width, half_width + 0.005, 0.01)
        rows = []
        for i, j in zip(edges[:-1], edges[1:]):
            if j - i < BLOCK:
                continue
            c = self.camera[i:j]
            e = np.array(
                [
                    ((c - self.gyro_at(offset + y, drift, i, j) @ matrix.T) ** 2).sum()
                    for y in trials
                ]
            )
            k = int(np.argmin(e))
            middle = (self.t[i] + self.t[j - 1]) / 2
            if 0 < k < len(e) - 1:
                y = trials[k] + 0.01 * (e[k - 1] - e[k + 1]) / (
                    2 * (e[k - 1] - 2 * e[k] + e[k + 1])
                )
                rows.append(
                    (middle, drift * middle + offset - reference + y, 1 - e[k] / (c**2).sum())
                )
            else:
                rows.append((middle, np.nan, 0.0))
        return rows

    def fit_clock_line(self, matrix, offset):
        """Refine a constant offset to a line in time.

        The two clocks can differ by a few parts per thousand, which adds up to a tenth of a second
        or more over a flight. So the offsets of short pieces are measured, a robust line is put
        through them and the matrix is refitted on that line, three times over.

        Returns (matrix, offset, drift, rows of `local_offsets`, reason for refusal or None).
        """
        drift, line_offset = 0.0, offset
        for iteration in range(3):
            half_width = 0.6 if iteration == 0 else 0.15  # s
            rows = self.local_offsets(matrix, line_offset, drift, offset, half_width)
            good = _good_pieces(np.array(rows).reshape(-1, 3))
            if len(good) < 3 or good[-1, 0] - good[0, 0] < 15:
                return matrix, offset, 0.0, rows, None
            slope, intercept = _robust_line(good[:, 0], good[:, 1])
            if abs(slope) > MAX_DRIFT:
                reason = f"clocks drift {1e6 * slope:.0f} ppm, too much to be real"
                return matrix, offset, 0.0, rows, reason
            drift, line_offset = float(slope), float(offset + intercept)
            aligned = self.gyro_at(line_offset, drift, self.start, self.end)
            matrix = _fit_matrix(aligned, self.camera[self.start : self.end])
        return matrix, line_offset, drift, rows, None


def _good_pieces(rows):
    return rows[np.isfinite(rows[:, 1]) & (rows[:, 2] > 0.4)] if len(rows) else rows


def match(t_video, rate, motion, cfg):
    """Find the clock offset between a video and a log, or refuse.

    Parameters
    ----------
    t_video, rate : [n], [n, 3]
        Times, s, and camera rotation rates, rad/s, from `egomotion.rates`.
    motion : dict
        From `logs.motion`.
    cfg : dict
        Uses the sync_* settings.

    Returns
    -------
    dict
        ok : whether the match can be used
        why : list of reasons if not
        offset, drift : log time = video time * (1 + drift) + offset, in s
        offset_se : standard error of the offset, s
        r2, second, margin : R2 of the match, the best at any other offset, and their difference
        matrix : [3, 3] gyro to camera axes
        sv, det : its singular values and determinant
        overlap : s
        video_span : first and last video time covered by the log, s
        local : rows (time, offset, R2) of the pieces
        motion_rms_dps : size of the slow motion, deg/s
        lags, curve : R2 against trial offset, for plotting

        If the clip or the log is too short, only ok, why, offset, drift, offset_se, r2, second and
        margin are present.
    """
    out = dict(
        ok=False, why=[], r2=0.0, margin=0.0, second=0.0, offset=np.nan, offset_se=np.nan, drift=0.0
    )
    why = out["why"]
    if t_video[-1] - t_video[0] < cfg["sync_min_overlap"]:
        why.append(f"video shorter than {cfg['sync_min_overlap']:.0f} s")
        return out
    t_camera, camera = resample(t_video, rate)
    t_gyro, gyro = resample(motion["t"], np.radians(motion["gyro"]))
    if len(gyro) < 300:
        why.append("log too short")
        return out
    camera, gyro = _band_pass(camera), _band_pass(gyro)

    # Constant offset: the lag with the highest R2, refined with a parabola.
    shorter = min(len(camera), len(gyro))
    min_len = int(FS * max(cfg["sync_min_overlap"], 0.5 * shorter / FS))
    lags = np.arange(-len(camera) + min_len, len(gyro) - min_len + 1)
    if not len(lags):
        why.append("log and video overlap too little")
        return out
    curve = _scan_offsets(gyro, camera, lags, min_len)
    best = int(np.argmax(curve))
    far = np.abs(lags - lags[best]) > 0.75 * FS
    second = float(curve[far].max()) if far.any() else 0.0
    top = curve[max(0, best - 1) : best + 2]
    is_peak = len(top) == 3 and top[0] - 2 * top[1] + top[2] < 0
    lag = int(lags[best])
    start_difference = t_gyro[0] - t_camera[0]
    constant = start_difference + (lag + (_parabola_peak(top) if is_peak else 0.0)) / FS

    # Clock drift, then the final matrix and score on the line.
    a, b = max(0, -lag), min(len(camera), len(gyro) - lag)
    pair = _Alignment(t_camera, camera, t_gyro, gyro, a, b)
    matrix = _fit_matrix(gyro[a + lag : b + lag], camera[a:b])
    matrix, offset, drift, local, reason = pair.fit_clock_line(matrix, constant)
    if reason:
        why.append(reason)
    aligned = pair.gyro_at(offset, drift, a, b)
    r2_line = float(1 - ((camera[a:b] - aligned @ matrix.T) ** 2).sum() / (camera[a:b] ** 2).sum())
    r2 = max(float(curve[best]), r2_line)
    singular = np.linalg.svd(matrix)[1]
    local = np.array(local).reshape(-1, 3)
    slow = (gyro[a + lag : b + lag] ** 2).sum(1).mean()
    out.update(
        offset=float(offset),  # log time = video time * (1 + drift) + offset
        r2=r2,
        second=second,
        margin=r2 - second,
        matrix=matrix,
        sv=singular.tolist(),
        det=float(np.linalg.det(matrix)),
        overlap=float((b - a) / FS),
        video_span=(float(t_camera[a]), float(t_camera[b - 1])),
        local=local.tolist(),
        motion_rms_dps=float(np.degrees(np.sqrt(slow))),
        lags=(start_difference + lags / FS)[::5],
        curve=curve[::5],
        drift=drift,
    )

    # Error of the offset: bootstrap over 2 s blocks, plus the scatter of the pieces about the line.
    good = _good_pieces(local)
    scatter = good[:, 1] - (offset - constant) - drift * good[:, 0] if len(good) else np.zeros(0)
    se = _offset_error(aligned, camera[a:b], matrix)
    if len(scatter) >= 3:
        spread = float(1.4826 * np.median(np.abs(scatter - np.median(scatter))))
        se = np.hypot(se, spread)
    out["offset_se"] = float(se)

    why += _refusals(out, scatter, cfg)
    out["ok"] = not why
    return out


def _refusals(m, scatter, cfg):
    """Reasons not to trust the match `m`; `scatter` is the pieces' distances from the line, s."""
    why = []
    if not m["offset_se"] < cfg["sync_max_se_ms"] * 1e-3:
        why.append(
            f"offset known only to +/-{1e3 * m['offset_se']:.0f} ms "
            f"(limit {cfg['sync_max_se_ms']:g})"
        )
    if m["r2"] < cfg["sync_min_r2"]:
        why.append(f"weak match: R2 {m['r2']:.2f} < {cfg['sync_min_r2']}")
    if m["margin"] < cfg["sync_min_margin"]:
        why.append(f"ambiguous: next-best time has R2 {m['second']:.2f}")
    if m["motion_rms_dps"] < 1:
        why.append("too little slow motion to match; add the start and end wobbles")
    if m["det"] <= 0 or m["sv"][2] < 0.25 or m["sv"][0] > 3:
        why.append("the fitted camera orientation is not a rotation")
    if len(scatter) >= 3 and np.median(np.abs(scatter)) > 0.05:
        why.append("different parts of the video want different offsets")
    return why


def video_to_log(sync, t):
    """Video time(s) to log time, s, for a result of `match`."""
    return np.asarray(t) * (1 + sync["drift"]) + sync["offset"]


def log_to_video(sync, t):
    """Log time(s) to video time, s, for a result of `match`."""
    return (t - sync["offset"]) / (1 + sync["drift"])


def stabilized(t_video, rate, motion, sync):
    """Check a matched video for electronic stabilization.

    The gain of the video's rotation over the gyro's is near 1 at all rates for a free camera.
    Stabilization removes the faster motion.

    Returns
    -------
    (float, float, bool)
        Gain at 0.2-0.8 Hz, gain at 2-8 Hz, and whether they look stabilized.
    """
    start, end = sync["video_span"]
    t_camera, camera = resample(t_video, rate)
    t_gyro, gyro = resample(motion["t"], np.radians(motion["gyro"]))
    gyro = interp_columns(video_to_log(sync, t_camera), t_gyro, gyro)
    U, _, Vt = np.linalg.svd(sync["matrix"])
    turned = gyro @ (U @ Vt).T  # nearest rotation, so the gain stays in the comparison
    used = (t_camera > start + 1) & (t_camera < end - 1)
    gains = []
    for lo, hi in ((0.2, 0.8), (2.0, 8.0)):
        band = butter(3, [lo, hi], "band", fs=FS, output="sos")
        x = sosfiltfilt(band, turned, axis=0)[used]
        y = sosfiltfilt(band, camera, axis=0)[used]
        gains.append(float((x * y).sum() / (x * x).sum()))
    slow, fast = gains
    return slow, fast, bool(fast < 0.6 or fast < 0.6 * slow)
