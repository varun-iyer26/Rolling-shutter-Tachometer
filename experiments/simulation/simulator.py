"""Simulated feature tracks of a hovering quadrotor with a rolling-shutter camera.

The simulator works on feature correspondences; no images are rendered. Rotor speeds and body
rates come from flight segments (``segments.py``). Scene, tracker noise, mount, and camera are
models with the assumptions listed in ``SIMULATION_PLAN.md``.

Every displacement is stored as ten separate channels: ego-motion, tracker noise, and two
quadratures of the vibration of each rotor. Vibration amplitude, mount, exposure, and noise level
enter only as weights on these channels, so one simulated clip serves many conditions.

Axes: camera x to the right, y down, z forward; image coordinates are normalized by the focal
length and measured from the image center.
"""

from dataclasses import dataclass

import numpy as np
from aircraft import (
    CAMERA_4K,
    DEG,
    ERPM_SCALE,
    GYRO_AMPLITUDE,
    Camera,
    body_to_camera,
    gyro_filter_gain,
)
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter
from segments import SAMPLE_INTERVAL

DT = 2.5e-4  # s, time step of the motion histories
N_CHANNELS = 10
ERPM_STEP = 0.2778  # Hz, resolution of the logged rotor speed

# Body-rate noise above the bandwidth of the segments: one-sided spectral density measured on the
# flight logs, (deg/s)^2/Hz, for roll, pitch, and yaw at NOISE_HZ.
NOISE_HZ = [7, 16, 25, 37, 52]
NOISE_PSD = np.array(
    [
        [0.13, 0.07, 0.01, 0.008, 0.005],
        [0.08, 0.04, 0.01, 0.005, 0.003],
        [0.08, 0.04, 0.01, 0.005, 0.003],
    ]
)


@dataclass
class Clip:
    """One simulated clip with P frame pairs and N feature points.

    Attributes
    ----------
    camera : Camera
    frame_rate : float
        Frames/s.
    amplitude : ndarray, shape (4, 3), complex
        Rotation amplitude of the airframe for each rotor about the camera axes, rad.
    mean_speed : ndarray, shape (4,)
        Mean vibration frequency of each rotor, Hz.
    times, speed : ndarray, shapes (K,) and (4, K)
        True rotor frequencies (Hz) at the given times (s).
    logged_phase : ndarray, shape (4, K)
        Rotor phase integrated from the simulated motor log, rad.
    pair_times : ndarray, shape (P,)
        Center of every frame pair, s.
    channels : ndarray, shape (P, N, 2, 10)
        Displacements, px. Channel 0: ego-motion; 1: tracker noise; 2 + 2k and 3 + 2k:
        quadratures of rotor k at unit gain.
    positions : ndarray, shape (P, 4, N)
        Coordinates x, y at the first frame and at the middle of the pair.
    capture_times : ndarray, shape (P, 2, N)
        Capture times in the two frames, s.
    born : ndarray, shape (P, N)
        First pair in which the current occupant of a feature slot was seen.
    """

    camera: Camera
    frame_rate: float
    amplitude: np.ndarray
    mean_speed: np.ndarray
    times: np.ndarray
    speed: np.ndarray
    logged_phase: np.ndarray
    pair_times: np.ndarray
    channels: np.ndarray
    positions: np.ndarray
    capture_times: np.ndarray
    born: np.ndarray

    def mean_true_speed(self, start, stop):
        """Mean frequency of each rotor over the pairs start to stop - 1, Hz."""
        inside = (self.times >= self.pair_times[start]) & (self.times <= self.pair_times[stop - 1])
        return self.speed[:, inside].mean(1)


def flow_jacobian(x, y, focal):
    """Image motion (px) per radian of camera rotation, Eq. (2).

    Parameters
    ----------
    x, y : ndarray, shape (n,)
        Normalized image coordinates.
    focal : float
        Focal length, px.

    Returns
    -------
    ndarray, shape (n, 2, 3)
    """
    J = np.empty((len(x), 2, 3))
    J[:, 0, 0] = x * y
    J[:, 0, 1] = -(1 + x * x)
    J[:, 0, 2] = y
    J[:, 1, 0] = 1 + y * y
    J[:, 1, 1] = -x * y
    J[:, 1, 2] = -x
    return J * focal


def _rate_noise(rng, t, psd):
    """Body-rate noise from 7 to 60 Hz as a sum of tones, rad/s."""
    f = np.arange(7.5, 60, 1.0)
    density = np.interp(f, NOISE_HZ, psd)
    phase = rng.uniform(0, 2 * np.pi, len(f))
    a = np.sqrt(2 * density) * rng.rayleigh(1 / np.sqrt(2), len(f))
    return (a[:, None] * np.cos(2 * np.pi * f[:, None] * t + phase[:, None])).sum(0) * DEG


def _colored_noise(rng, n, time_constant):
    """Stationary first-order process with unit variance, time step DT."""
    a = np.exp(-DT / time_constant)
    white = rng.standard_normal(n)
    start = rng.standard_normal()
    return lfilter([np.sqrt(1 - a * a)], [1, -a], white) + start * a ** np.arange(n)


def _vibration_amplitude(rng, flight, mean_speed):
    """Airframe rotation (rad) per rotor about the camera axes from the gyroscope table.

    The measured rms amplitude is corrected for the assumed gyroscope filter and divided by
    2 pi f. Phases are random, and each rotor has a log-normal factor of 0.35.
    """
    table = np.array(GYRO_AMPLITUDE[flight])
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, (3, 4)))
    factor = np.exp(0.35 * rng.standard_normal(4))
    angle = table * phase * factor * DEG / (2 * np.pi * mean_speed) / gyro_filter_gain(mean_speed)
    return body_to_camera(angle).T


def simulate(
    segment,
    rng,
    frame_rate=60.0,
    readout=10.2e-3,
    n_features=200,
    noise=0.053,
    drift=0.25,
    duration=None,
    start=0.0,
    camera=CAMERA_4K,
):
    """Simulate the feature displacements of one clip.

    Parameters
    ----------
    segment : Segment
        Rotor speeds and body rates.
    rng : numpy.random.Generator
        Source of all random numbers.
    frame_rate : float, optional
        Frames/s.
    readout : float, optional
        Readout time, s.
    n_features : int, optional
        Features per frame pair.
    noise : float, optional
        Standard deviation of the core of the tracker noise, px per axis and pair. In addition,
        2% of the features have Laplace tails and 0.3% gross errors.
    drift : float, optional
        Standard deviation of the velocity along each axis, m/s.
    duration : float, optional
        Length of the clip, s; by default the rest of the segment.
    start : float, optional
        Start within the segment, s.
    camera : Camera, optional

    Returns
    -------
    Clip
    """
    W, H, focal = camera.width, camera.height, camera.focal
    samples = segment.samples
    sample_times = np.arange(samples.shape[1]) * SAMPLE_INTERVAL - start
    length = sample_times[-1] if duration is None else min(duration, sample_times[-1])
    pad = 0.03
    t = np.arange(-pad, length + pad, DT)
    history = CubicSpline(sample_times, samples, axis=1)(
        np.clip(t, sample_times[0], sample_times[-1])
    )

    # Rotor speed, with a jitter of 0.3 Hz that the 16 Hz segments do not carry.
    speed = history[:4]
    for k in range(4):
        speed[k] = speed[k] + 0.3 * _colored_noise(rng, len(t), 0.15)
    phase = 2 * np.pi * np.cumsum(speed, 1) * DT + rng.uniform(0, 2 * np.pi, (4, 1))

    # Camera rotation and position.
    rate = history[4:] * DEG
    rate = rate + np.stack([_rate_noise(rng, t, psd) for psd in NOISE_PSD])
    angle = np.cumsum(body_to_camera(rate), 1) * DT
    velocity = np.stack([_colored_noise(rng, len(t), 1.0) for _ in range(3)]) * drift
    position = np.cumsum(velocity, 1) * DT

    def at(series, times):
        """Interpolate each row of a history at the given times."""
        return np.stack([np.interp(times, t, row) for row in np.atleast_2d(series)])

    # Scene: 6 x 4 patches with their own depth. Points that leave the image are replaced.
    x_max, y_max = 0.9 * W / 2 / focal, 0.9 * H / 2 / focal
    patch_depth = np.exp(rng.uniform(np.log(1.5), np.log(12), (6, 4)))  # m
    X = rng.uniform(-x_max, x_max, n_features)
    Y = rng.uniform(-y_max, y_max, n_features)

    def draw_depth(x, y):
        """Depth (m) of points at image position (x, y), with 10% variation within a patch."""
        column = np.clip(((x / x_max + 1) * 3).astype(int), 0, 5)
        row = np.clip(((y / y_max + 1) * 2).astype(int), 0, 3)
        return patch_depth[column, row] * rng.uniform(0.9, 1.1, len(x))

    Z = draw_depth(X, Y)
    mean_speed = speed.mean(1)
    amplitude = _vibration_amplitude(rng, segment.flight, mean_speed)

    n_pairs = int(np.floor((length - readout) * frame_rate))
    channels = np.empty((n_pairs, n_features, 2, N_CHANNELS), np.float32)
    positions = np.empty((n_pairs, 4, n_features))
    capture_times = np.empty((n_pairs, 2, n_features))
    first_pair = np.zeros(n_features, int)
    born = np.empty((n_pairs, n_features), int)
    for i in range(n_pairs):
        # The row in the second frame, and with it the capture time, depends on the displacement.
        t0 = i / frame_rate + (Y / (2 * H / 2 / focal) + 0.5) * readout
        turn = at(angle, t0 + 1 / frame_rate) - at(angle, t0)
        d = np.einsum("nke,en->nk", flow_jacobian(X, Y, focal), turn)
        t1 = t0 + 1 / frame_rate + d[:, 1] / H * readout
        Xm = X + d[:, 0] / focal / 2
        Ym = Y + d[:, 1] / focal / 2
        J = flow_jacobian(Xm, Ym, focal)
        rotation = np.einsum("nke,en->nk", J, at(angle, t1) - at(angle, t0))
        dp = at(position, t1) - at(position, t0)
        parallax = focal * np.stack([(-dp[0] + Xm * dp[2]) / Z, (-dp[1] + Ym * dp[2]) / Z], 1)
        ego = rotation + parallax
        t1 = t0 + 1 / frame_rate + ego[:, 1] / H * readout

        # Tracker noise; 7% of the variance is common to an 8 x 5 grid of image cells.
        cell = np.clip(((X / x_max + 1) * 4).astype(int), 0, 7) * 5 + np.clip(
            ((Y / y_max + 1) * 2.5).astype(int), 0, 4
        )
        shared = rng.standard_normal((40, 2))[cell]
        e = noise * (np.sqrt(0.93) * rng.standard_normal((n_features, 2)) + np.sqrt(0.07) * shared)
        u = rng.random(n_features)
        tails = u < 0.02
        e[tails] += rng.laplace(0, 0.3, (tails.sum(), 2))
        gross = u > 0.997
        e[gross] += rng.uniform(-4, 4, (gross.sum(), 2))

        pair = channels[i]
        pair[:, :, 0] = ego
        pair[:, :, 1] = e
        phase0 = at(phase, t0)
        phase1 = at(phase, t1)
        for k in range(4):
            change = (np.exp(1j * phase1[k]) - np.exp(1j * phase0[k]))[:, None]
            response = np.einsum("nke,e->nk", J, amplitude[k]) * change
            pair[:, :, 2 + 2 * k] = response.real
            pair[:, :, 3 + 2 * k] = -response.imag
        positions[i] = np.stack([X, Y, Xm, Ym])
        capture_times[i] = np.stack([t0, t1])
        born[i] = first_pair

        X = X + ego[:, 0] / focal
        Y = Y + ego[:, 1] / focal
        outside = (abs(X) > x_max) | (abs(Y) > y_max)
        n_new = outside.sum()
        if n_new:
            X[outside] = rng.uniform(-x_max, x_max, n_new)
            Y[outside] = rng.uniform(-y_max, y_max, n_new)
            Z[outside] = draw_depth(X[outside], Y[outside])
            first_pair[outside] = i + 1

    # Simulated motor log: scale error, clock error of up to 5 ms, and quantization.
    scale = 1 / ERPM_SCALE * (1 + 0.001 * rng.standard_normal((4, 1)))
    lag = rng.uniform(-0.005, 0.005)
    logged = (
        CubicSpline(sample_times, samples[:4], axis=1)(
            np.clip(t + lag, sample_times[0], sample_times[-1])
        )
        * scale
    )
    logged = np.round(logged / ERPM_STEP) * ERPM_STEP
    return Clip(
        camera=camera,
        frame_rate=frame_rate,
        amplitude=amplitude,
        mean_speed=mean_speed,
        times=t[::4],
        speed=speed[:, ::4],
        logged_phase=2 * np.pi * np.cumsum(logged, 1)[:, ::4] * DT,
        pair_times=np.arange(n_pairs) / frame_rate + 0.5 / frame_rate + readout / 2,
        channels=channels,
        positions=positions,
        capture_times=capture_times,
        born=born,
    )
