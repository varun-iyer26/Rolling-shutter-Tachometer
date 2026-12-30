"""Camera of the TII Racing drone: lens calibration, image motion caused by rotation, frame times.

The camera has a Sony IMX219 sensor, read at 640 x 480 px. The intrinsics are the ones published
with the dataset, one set for each of the three environments.
"""

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 480  # px
GRID_STEP = 4.0  # px between the points at which the Jacobian is computed


def _calibration(fx, fy, cx, cy, distortion):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(distortion)


# Camera matrix (px) and OpenCV distortion coefficients (k1, k2, p1, p2, k3).
CALIBRATIONS = {
    "arena": _calibration(
        289.8846763939774,
        387.06227498911073,
        316.58338771731684,
        241.86918974530997,
        [
            -0.28145280823630314,
            0.1091225266070853,
            0.00018240521552769957,
            6.785645205189456e-05,
            -0.023250148744302514,
        ],
    ),
    "piloted track": _calibration(
        286.96242885678896,
        382.54621083475985,
        318.64041082328777,
        223.7222973061012,
        [
            -0.25620317177036167,
            0.0724094638087482,
            -0.00014281107797667946,
            -0.00018817820716845624,
            -0.009308995350937686,
        ],
    ),
    "autonomous track": _calibration(
        286.71469312178044,
        383.2221537522858,
        316.9925488921773,
        206.62347762827878,
        [
            -0.25894229675073394,
            0.07570608009984289,
            7.078987837601236e-05,
            -2.271220076239573e-05,
            -0.010196139812036596,
        ],
    ),
}
_grids = {}


def _jacobian_grid(flight):
    """Jacobian on a regular grid of image points, computed once per calibration."""
    if flight.endswith("a-trackRATM"):
        name = "autonomous track"
    elif flight.endswith("p-trackRATM"):
        name = "piloted track"
    else:
        name = "arena"
    if name not in _grids:
        K, distortion = CALIBRATIONS[name]
        gx, gy = np.meshgrid(
            np.arange(0, WIDTH + 1, GRID_STEP), np.arange(0, HEIGHT + 1, GRID_STEP)
        )
        pixels = np.stack([gx.ravel(), gy.ravel()], 1)
        criteria = (3, 60, 1e-10)
        plane = cv2.undistortPoints(pixels[:, None], K, distortion, None, None, None, criteria)
        rays = np.c_[plane[:, 0], np.ones(len(plane))]

        def project(points):
            return cv2.projectPoints(points[:, None], np.zeros(3), np.zeros(3), K, distortion)[0][
                :, 0
            ]

        columns = []
        for axis in range(3):
            w = np.zeros(3)
            w[axis] = 1e-4
            step = np.cross(rays, w)  # a camera rotation w moves a static ray r by -w x r = r x w
            columns.append((project(rays + step) - project(rays - step)) / 2e-4)
        _grids[name] = np.stack(columns, -1).reshape(gx.shape + (2, 3))
    return _grids[name]


def jacobian(flight, x, y):
    """Image motion per radian of small camera rotation, for a static scene.

    Parameters
    ----------
    flight : str
        Name of the flight, which selects the calibration.
    x, y : [n]
        Image points, px.

    Returns
    -------
    [n, 2, 3]
        Motion in x and y (px/rad) for a rotation about the camera axes x right, y down, z forward.
        Interpolated bilinearly on a 4 px grid.
    """
    G = _jacobian_grid(flight)
    a = np.clip(x / GRID_STEP, 0, G.shape[1] - 1.001)
    b = np.clip(y / GRID_STEP, 0, G.shape[0] - 1.001)
    i, j = b.astype(int), a.astype(int)
    u, v = (a - j)[:, None, None], (b - i)[:, None, None]
    return (G[i, j] * (1 - u) + G[i, j + 1] * u) * (1 - v) + (
        G[i + 1, j] * (1 - u) + G[i + 1, j + 1] * u
    ) * v


def frame_clock(stamps_us, block=240):
    """Capture times of a free-running camera from jittered arrival times.

    First the arrival times are used to number the frames, so that dropped frames leave a gap. Then
    a robust straight line through 2 s to each side (at 120 frames/s) replaces the arrival times.

    Parameters
    ----------
    stamps_us : [n]
        Arrival times, us.
    block : int
        Half length of the straight lines, frames.

    Returns
    -------
    times : [n]
        Capture times in s after the first arrival time.
    index : [n]
        Frame numbers, counting dropped frames.
    period : float
        Frame period, s.
    """
    t = (stamps_us - stamps_us[0]) / 1e6
    n = len(t)
    index = np.arange(n, dtype=float)
    lag = min(240, n // 3)
    period = np.median((t[lag:] - t[:-lag]) / lag)

    # A dropped frame is a lasting step in the delay relative to a steady clock.
    h, i, delay = 25, 25, t - index * period
    while i < n - h:
        if abs(np.median(delay[i : i + h]) - np.median(delay[i - h : i])) > 0.6 * period:
            q = i - h + int(np.argmax(np.diff(t[i - h : i + h]))) + 1
            step = np.median(delay[q : q + h]) - np.median(delay[max(0, q - h) : q])
            missing = round(step / period)
            if missing > 0:
                index[q:] += missing
                delay = t - index * period
            i = max(q, i) + h
        else:
            i += 1

    times = np.empty(n)
    for a in range(0, n, 60):
        lo, hi = max(0, a - block + 30), min(n, a + block + 30)
        x, y = index[lo:hi] - index[lo], t[lo:hi]
        good = np.ones(hi - lo, bool)
        for _ in range(5):
            line = np.polyfit(x[good], y[good], 1)
            e = y - np.polyval(line, x)
            deviation = np.abs(e - np.median(e))
            good = deviation < 3 * 1.48 * np.median(deviation) + 1e-5  # three standard deviations
        b = min(n, a + 60)
        times[a:b] = np.polyval(line, index[a:b] - index[lo])
    return times, index, period
