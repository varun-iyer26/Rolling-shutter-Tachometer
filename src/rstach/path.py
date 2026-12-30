"""Default estimator: a rotor line followed through time, from video only.

1. Blocks of about 83 ms. In each block, smooth camera rotation (cubic splines) and a straight
   line in time for every tracked feature (its parallax) are fitted together with one vibration
   tone at each trial frequency. The straight line removes each feature's own mean motion, which is
   the main nuisance in hover.
2. Blocks are added coherently over 0.5 s for every start frequency and rate of change (up to
   240 Hz/s), which gives the log evidence for a tone.
3. A Viterbi search finds the most probable smooth frequency path over the whole clip.
4. The path is averaged over each output window. A window is called when the mean log evidence along
   the path exceeds `path_min_evidence`. The default of 5 (odds of about 150 to 1) was set on
   simulated clips.

The search covers `fmin` to `fmax`. Below about 100 Hz, slow motion and compression leave strong
false lines. The numerics are in pathcore.py. The held-out test (experiments/heldout) used 0.5 s
windows of another camera and a threshold of 15; `--path-min-evidence 15` applies that threshold
here.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import pathcore as pc
from .data import Window
from .numerics import cumulative_integral, distance_to_multiple

SETTINGS = dict(
    block_s=1 / 12,  # length of a block, s
    max_points=250,  # features used per frame
    min_track=4,  # shortest track used, in displacements
    knot_s=1 / 120,  # knot spacing of the rotation spline, s
    knot_fast_s=1 / 240,  # the same when the image moves fast
    fast_px_s=200.0,  # "fast": median image speed above this, px/s for a picture 640 px wide
    track_terms=2,  # polynomial terms per track (2: a straight line in time)
    window_blocks=6,  # blocks per evidence window (0.5 s)
    hop_blocks=3,  # blocks between evidence windows (0.25 s)
    tau=30e-6,  # prior standard deviation of the tone amplitudes, rad
)


# ---- blocks


def make_block(V, first, last, max_points=SETTINGS["max_points"], min_track=SETTINGS["min_track"]):
    """Displacements of frames `first` to `last` of a `VideoData`, sorted by track.

    Returns a `pathcore.Block`, or None if fewer than 200 displacements are left.
    """
    rows = np.arange(V.ptr[first], V.ptr[last])
    frame = V.T[rows, 0].astype(np.int64) - first
    track = V.T[rows, 6].astype(np.int64)
    if len(rows) < 200:
        return None
    # Thin out whole tracks, the same ones in every block: the id is scrambled by a prime factor.
    share = max_points / max(np.median(np.bincount(frame)), 1)
    keep = (track * 7919 % 1000) < 1000 * share
    rows, frame, track = rows[keep], frame[keep], track[keep]
    _, inverse, count = np.unique(track, return_inverse=True, return_counts=True)
    keep = count[inverse] >= min_track
    rows, frame, track = rows[keep], frame[keep], track[keep]
    if len(rows) < 200:
        return None
    order = np.lexsort((frame, track))
    rows, frame, track = rows[order], frame[order], track[order]
    T, i = V.T[rows], frame + first
    d = np.ascontiguousarray(T[:, 3:5] - T[:, 1:3])
    J = np.ascontiguousarray(V.J[rows])
    return pc.Block(
        ptr=np.r_[0, np.flatnonzero(np.diff(track)) + 1, len(rows)],
        d=d,
        J0=J,
        J1=J,
        t0=V.t[i] + (T[:, 2] / V.h - 0.5) * V.readout,
        t1=V.t[i + 1] + (T[:, 4] / V.h - 0.5) * V.readout,
        w=np.ones(len(rows)),
        speed=float(np.median(np.hypot(*d.T))) * V.fps,
        npt=len(rows) / max(last - first, 1),
    )


def fit_block(V, first, last):
    """Make a block and remove its slow motion.

    Returns None if there are too few points or the fit fails. The tone's phase is counted from the
    middle of the block.
    """
    block = make_block(V, first, last)
    if block is None:
        return None
    fast = block.speed * 640 / V.w > SETTINGS["fast_px_s"]
    knot = SETTINGS["knot_fast_s"] if fast else SETTINGS["knot_s"]
    try:
        pc.fit_ego(block, knot, SETTINGS["track_terms"])
    except np.linalg.LinAlgError:
        return None
    block.tm = (V.t[first] + V.t[last]) / 2
    return block


def block_length(fps):
    """Frame pairs per block."""
    return max(4, int(round(SETTINGS["block_s"] * fps)))


def compute_blocks(V, threads=0):
    """Reduced normal equations of all blocks of a video.

    Returns
    -------
    dict of arrays, one entry per block
        t : middle, s
        A, g : [blocks, NF, 21] and [blocks, NF, 6] on `pathcore.STORED_FREQUENCIES`
        s2 : residual variance, px^2 (infinite for a block that could not be used)
        scale : robust noise, px
        npt : displacements per frame pair
    """
    length = block_length(V.fps)
    n_blocks = (V.n_frames - 1) // length
    n_freq = len(pc.STORED_FREQUENCIES)
    out = dict(
        t=np.zeros(n_blocks),
        A=np.zeros((n_blocks, n_freq, 21), np.float32),
        g=np.zeros((n_blocks, n_freq, 6), np.float32),
        s2=np.full(n_blocks, np.inf),
        scale=np.full(n_blocks, np.nan),
        npt=np.zeros(n_blocks),
    )

    def process(b):
        first, last = b * length, b * length + length
        out["t"][b] = (V.t[first] + V.t[last]) / 2
        block = fit_block(V, first, last)
        if block is None or block.dof < 100:
            return
        A, g = pc.normal(block, pc.STORED_FREQUENCIES)
        out["A"][b], out["g"][b] = A[:, pc.UPPER[0], pc.UPPER[1]], g
        out["s2"][b], out["scale"][b], out["npt"][b] = block.s2, block.scale, block.npt

    with ThreadPoolExecutor(threads or os.cpu_count()) as pool:
        list(pool.map(process, range(n_blocks)))
    return out


# ---- the estimator


class PathTracker:
    """Estimator for `method.load`; see the description at the top of this file."""

    name, version = "chirp blocks with Viterbi path", "1.0"

    def estimate(self, V, cfg, log=print):
        """One `Window` per `cfg["window_s"]` seconds of the `VideoData` V."""
        frequencies = pc.FS[(pc.FS >= cfg["fmin"]) & (pc.FS <= cfg["fmax"])]
        if V.t[-1] - V.t[0] < cfg["window_s"]:
            self.spectra = dict(evidence=True, f=frequencies, t=np.zeros(0), F=np.zeros((0, 0)))
            self.info = dict(threshold=float(cfg["path_min_evidence"]), source="pathcore.py")
            return []
        blocks = self.blocks = compute_blocks(V, cfg["threads"])
        self.weights, inflation = pc.block_weights(blocks["A"], blocks["g"], blocks["s2"])
        block_s = float(np.median(np.diff(blocks["t"])))

        n = SETTINGS["window_blocks"]
        starts = np.arange(0, len(self.weights) - n + 1, SETTINGS["hop_blocks"])
        centers = np.array([(blocks["t"][i] + blocks["t"][i + n - 1]) / 2 for i in starts])
        with ThreadPoolExecutor(cfg["threads"] or os.cpu_count()) as pool:
            E = np.stack(
                list(pool.map(lambda b, c: self._evidence(b, c, frequencies), starts, centers))
            )
            # A path may pass through a masked frequency, but gains nothing there.
            masked = _masked(frequencies, V, cfg)
            E[:, :, masked] = np.minimum(E[:, :, masked], 0.0)
            hop_s = SETTINGS["hop_blocks"] * block_s
            f, r, on_path = pc.viterbi(E, hop_s, frequencies)
            refined = np.array(list(pool.map(self._refine, starts, centers, f, r)))

        L = cfg["window_s"]
        edges = np.arange(V.t[0], V.t[-1] - L + 1e-6, L)
        windows, spectrum = [], []
        for a in edges:
            inside = (centers >= a) & (centers < a + L)
            window = Window(float(a), float(a + L), threshold=float(cfg["path_min_evidence"]))
            if self._fill(window, inside, refined, on_path, V, cfg):
                window.extra["alias_margin"] = _alias_margin(
                    window.stat, E[inside], refined[inside], frequencies, V.fps
                )
                window.extra["path_hz"] = [float(x) for x in refined[inside]]
            windows.append(window)
            spectrum.append(
                E[inside].max(1).mean(0) if inside.any() else np.full(len(frequencies), np.nan)
            )
        self.spectra = dict(evidence=True, f=frequencies, t=edges + L / 2, F=np.array(spectrum))
        self.info = dict(
            block_s=block_s,
            threshold=float(cfg["path_min_evidence"]),
            source="pathcore.py",
            median_noise_inflation=float(np.median(inflation)),
        )
        return windows

    def _evidence(self, start, center, frequencies):
        """Evidence [rates, frequencies] in the window that starts at block `start`."""
        B, n = self.blocks, SETTINGS["window_blocks"]
        return pc.evidence(
            B["A"],
            B["g"],
            self.weights,
            B["t"],
            start,
            start + n,
            center,
            frequencies,
            pc.RS,
            SETTINGS["tau"],
            pc.LUT,
        )

    def _refine(self, start, center, f, r):
        B, n, tau = self.blocks, SETTINGS["window_blocks"], SETTINGS["tau"]
        return pc.refine(B["A"], B["g"], self.weights, B["t"], start, start + n, center, f, r, tau)

    def _fill(self, window, inside, refined, on_path, V, cfg):
        """Average the path over an output window and decide whether to call it.

        Returns False if the window has no usable data.
        """
        blocks = self.blocks
        own = (blocks["t"] >= window.t0) & (blocks["t"] < window.t1)
        if not inside.any() or not (self.weights[own] > 0).any():
            window.why = "too few tracked points"
            return False
        window.f, window.stat = float(refined[inside].mean()), float(on_path[inside].mean())
        blind = distance_to_multiple(window.f, V.fps) <= cfg["exclude_hz"]
        window.called = bool(window.stat > window.threshold and not blind)
        if blind:
            window.why = "in a blind band at a multiple of the frame rate"
        elif not window.called:
            window.why = "too little evidence for a line"
        noise = blocks["scale"][own]
        window.noise_px = float(np.nanmean(noise)) if np.isfinite(noise).any() else np.nan
        window.n_points, window.n_pairs = int(blocks["npt"][own].sum()), int(own.sum())
        return True

    def guided(self, a, b, t, speeds, lags=(-0.01, -0.005, 0.0, 0.005, 0.01)):
        """Evidence for a line that follows the logged speed of the best rotor.

        This reads eRPM. It is called after the estimates are written, as a test for signal in the
        video, and changes no estimate.

        Parameters
        ----------
        a, b : float
            Start and end of the window on the video clock, s.
        t, speeds : [n], [n, rotors]
            Logged speeds, Hz, against time on the video clock, s.
        lags : sequence of float
            Small time shifts to try, s, for the error of the clock offset.
        """
        blocks = self.blocks
        used = np.flatnonzero((blocks["t"] >= a) & (blocks["t"] < b))
        if len(used) < 3:
            return np.nan
        turns = cumulative_integral(t, speeds)
        best = -np.inf
        for lag in lags:
            x = blocks["t"][used] - lag
            for k in range(speeds.shape[1]):
                e = pc.track_evidence(
                    blocks["A"],
                    blocks["g"],
                    self.weights,
                    used[0],
                    used[-1] + 1,
                    np.interp(x, t, speeds[:, k]),
                    2 * np.pi * np.interp(x, t, turns[:, k]),
                    SETTINGS["tau"],
                    pc.LUT,
                )
                best = max(best, e)
        return best


def _masked(frequencies, V, cfg):
    """Frequencies at which a line proves nothing.

    These are the blind bands at multiples of the frame rate and, if the compressed frame types
    repeat, the false lines this leaves at multiples of the frame rate divided by the period.
    """
    masked = distance_to_multiple(frequencies, V.fps) <= cfg["exclude_hz"]
    if V.frame_pattern > 1:
        masked |= distance_to_multiple(frequencies, V.fps / V.frame_pattern) <= 3.0
    return masked


def _alias_margin(stat, E, path, frequencies, fps):
    """Evidence on the path minus that on the better alias, one frame rate away.

    None if neither alias stays inside the search range.
    """
    index = np.arange(len(frequencies))
    aliases = []
    for shift in (-fps, fps):
        k = np.interp(path + shift, frequencies, index, left=np.nan, right=np.nan)
        if np.isfinite(k).all():
            aliases.append(np.mean([e[:, int(round(x))].max() for e, x in zip(E, k)]))
    return float(stat - max(aliases)) if aliases else None
