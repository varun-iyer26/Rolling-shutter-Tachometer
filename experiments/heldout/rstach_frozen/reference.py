"""References from the sensor files. The estimator never sees them.

The dataset has no measured rotor speed. Three substitutes are computed:

1. Accelerometer lines: peaks of the spectrum summed over three axes. The samples come at 500 Hz, so
   a line above 250 Hz appears folded.
2. Commanded speed: the speed of each rotor predicted from the logged thrust command and battery
   voltage. The model has nine parameters, fitted to the accelerometer spectrograms of the
   development flights only (results/command_model.json).
3. Guided tracks: for each rotor, the accelerometer ridge within 20 Hz of the commanded speed, found
   by dynamic programming. The commanded speed decides which side of a fold the line is on.
"""

import json

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import lfilter

from .paths import COMMAND_MODEL, SENSOR_CSV

SAMPLE_RATE = 500.0  # Hz
SAMPLE_PERIOD = 0.002  # s

# Camera stamps lag the inertial stamps by this much (s). Used only to pick matching windows.
CAMERA_DELAY = 0.0108


def fold(f):
    """Frequency at which a line at f appears after sampling at 500 Hz, Hz."""
    f = np.mod(f, SAMPLE_RATE)
    return np.where(f > 250, 500 - f, f)


def _read(sensor, flight):
    path = SENSOR_CSV / f"{sensor}_{flight}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run fetch_data.py {flight}")
    return np.genfromtxt(path, delimiter=",", skip_header=1)


def _steady_clock(t):
    """Replace jittered sample times (s) by a robust straight line through them."""
    k = np.round((t - t[0]) / SAMPLE_PERIOD)
    good = np.ones(len(t), bool)
    for _ in range(4):
        line = np.polyfit(k[good], t[good], 1)
        e = t - np.polyval(line, k)
        deviation = np.abs(e - np.median(e))
        good = deviation < 3 * 1.48 * np.median(deviation) + 1e-5
    return np.polyval(line, k)


class Reference:
    """Sensor references of one flight.

    Parameters
    ----------
    flight : str
    first_stamp_us : int
        Arrival time of the first video frame, us. All times below are seconds after it.

    Attributes
    ----------
    t : [n]
        Inertial sample times, s.
    acc, gyr : [n, 3]
        Specific force (m/s^2) and angular rate (rad/s).
    thrust : [n, 4]
        Thrust command of each motor, 0 to 1.
    command : [n, 4]
        Commanded speed of each rotor, Hz.
    airborne : (float, float)
        First and last time with a mean thrust command above 0.12, s.
    guided_t : [m]
    guided_f : [m, 4]
        Times (s) and frequencies (Hz) of the guided tracks.
    """

    def __init__(self, flight, first_stamp_us):
        def seconds(stamps):
            return (stamps - first_stamp_us) / 1e6 + CAMERA_DELAY

        imu, motors, battery = (_read(s, flight) for s in ("imu", "motors_thrust", "battery"))
        self.t = _steady_clock(seconds(imu[:, 0]))
        self.acc, self.gyr = imu[:, 1:4], imu[:, 4:7]
        t_motor = seconds(motors[:, 0])
        self.thrust = np.stack([np.interp(self.t, t_motor, motors[:, 1 + j]) for j in range(4)], 1)
        voltage = np.interp(self.t, seconds(battery[:, 0]), battery[:, 1])
        self.command = _commanded_speed(self.thrust, voltage)
        flying = np.flatnonzero(self.thrust.mean(1) > 0.12)
        self.airborne = (self.t[flying[0]], self.t[flying[-1]]) if len(flying) else (0, 0)
        self._track_ridges()

    def _track_ridges(self, length=100, hop=10, half=20, jump=2):
        """Find the accelerometer ridge near the commanded speed of every rotor.

        The spectra use Hann windows of 0.2 s every 20 ms. The path maximizes the summed log power,
        divided by the median power of each spectrum. Its offset from the commanded speed may change
        by up to `jump` Hz per step and stays within `half` Hz.
        """
        window = np.hanning(length)
        start = np.arange(0, len(self.t) - length, hop)
        n_fft = 1000
        power = 0
        for axis in range(3):
            a = self.acc[:, axis]
            pieces = np.stack([a[k : k + length] - a[k : k + length].mean() for k in start])
            power = power + np.abs(np.fft.rfft(pieces * window, n_fft, axis=1)) ** 2
        level = np.clip(np.log(power / np.median(power, 1, keepdims=True) + 1e-3), -1, 5)
        self.guided_t = self.t[start + length // 2]
        self.guided_f = np.zeros((len(start), 4))
        offset = np.arange(-half, half + 1.0)
        row = np.repeat(np.arange(len(start))[:, None], len(offset), 1)
        for j in range(4):
            f = np.interp(self.guided_t, self.t, self.command[:, j])
            column = fold(f[:, None] + offset) / 500 * n_fft
            gain = map_coordinates(level, [row, column], order=1) - 0.02 * np.abs(offset)
            self.guided_f[:, j] = f + offset[_best_path(gain, jump)]

    def guided(self, t):
        """Guided speed of the four rotors at time t (s), Hz."""
        return np.array([np.interp(t, self.guided_t, self.guided_f[:, j]) for j in range(4)])

    def command_statistics(self, start, stop):
        """Mean and standard deviation of the four commanded speeds in a window, Hz."""
        g = (self.t >= start) & (self.t < stop)
        return self.command[g].mean(0), self.command[g].std(0)

    def line(self, start, stop, lowest=150.0, highest=249.0, step=0.05, relative=0.1):
        """Accelerometer lines in a window.

        Parameters
        ----------
        start, stop : float
            Window, s.
        lowest, highest, step : float
            Frequencies searched, Hz.
        relative : float
            Smallest power of a peak relative to the strongest (0.1 is 10 dB).

        Returns
        -------
        strongest : float
            Frequency of the strongest line, Hz.
        height : float
            Its power divided by the median power.
        peaks : array
            Frequencies of all peaks above the limit, Hz.

        If more than 20 % of the samples are missing, the result is (nan, nan, no peaks).
        """
        g = (self.t >= start) & (self.t < stop)
        if g.sum() < 0.8 * (stop - start) * 500:
            return np.nan, np.nan, np.zeros(0)
        x = self.acc[g] - self.acc[g].mean(0)
        w = np.hanning(g.sum())
        f = np.arange(lowest, highest, step)
        transform = np.exp(-2j * np.pi * np.outer(f, self.t[g] - start)) @ (x * w[:, None])
        P = (np.abs(transform) ** 2).sum(1)
        i = P.argmax()
        k = np.flatnonzero((P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:])) + 1
        return f[i], P[i] / np.median(P), f[k[P[k] > relative * P[i]]]

    def rotation_rate(self, start, stop):
        """Root-mean-square angular rate in a window, rad/s."""
        g = (self.t >= start) & (self.t < stop)
        return float(np.sqrt((self.gyr[g] ** 2).sum(1).mean()))


def _commanded_speed(thrust, voltage):
    """Rotor speeds from the command model, Hz.

    speed_j = (p0 + p1 sqrt(thrust_j)) (voltage / 24 V)^p2 s_j, followed by a first-order lag with
    time constant p3. s_1 to s_4 are p5 to p8. p4 is stored in the file but not used.
    """
    p = json.loads(COMMAND_MODEL.read_text())
    target = (p[0] + p[1] * np.sqrt(thrust)) * (voltage[:, None] / 24) ** p[2] * np.array(p[5:9])
    gain = 1 - np.exp(-0.002 / p[3])
    lagged = lfilter([gain], [1, -(1 - gain)], target - target[0], axis=0) + target[0]
    return np.maximum(lagged, 0)


def _best_path(gain, jump, cost=0.3):
    """Column index of the best path through the rows of `gain`, with steps of up to `jump`."""
    n, width = gain.shape
    total = gain[0].copy()
    came_from = np.zeros(gain.shape, int)
    columns = np.arange(width)
    for i in range(1, n):
        options = np.stack(
            [
                np.r_[
                    np.full(max(0, s), -1e9),
                    total[max(0, -s) : width - max(0, s)],
                    np.full(max(0, -s), -1e9),
                ]
                - cost * abs(s)
                for s in range(-jump, jump + 1)
            ]
        )
        best = options.argmax(0)
        total = options[best, columns] + gain[i]
        came_from[i] = columns - (best - jump)
    path = np.empty(n, int)
    path[-1] = total.argmax()
    for i in range(n - 1, 0, -1):
        path[i - 1] = came_from[i, path[i]]
    return path
