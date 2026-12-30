"""Synthetic flight: rendered rolling-shutter video and a matching log. SIMULATED.

The scene is a floor and a wall covered in procedural texture. Every image row is drawn with the
camera pose at that row's own capture time, and the video is encoded with a real codec. There is no
lens blur beyond a small filter, no sharpening and no moving object. The exposure enters only as the
attenuation |sinc(f Te)| of the vibration.
"""

import subprocess

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, sosfiltfilt

from rstach.camera import Camera

FPS = 120000 / 1001
SLOW_RATE = 200  # sampling rate of the slow random signals, Hz


def texture(seed=0, n=2048):
    """Random picture [n, n], 8 to 245, with detail at several scales and 900 rectangles."""
    r = np.random.default_rng(seed)
    x = sum(
        gaussian_filter(r.standard_normal((n, n)), scale, mode="wrap") * scale * strength
        for scale, strength in ((1, 0.6), (2.5, 0.8), (7, 1), (25, 1.2))
    )
    yy, xx = np.mgrid[:n, :n]
    for _ in range(900):
        cx, cy = r.uniform(0, n), r.uniform(0, n)
        a, b, turn = r.uniform(6, 50), r.uniform(6, 50), r.uniform(0, 3.2)
        reach = int(1.5 * max(a, b))
        rows = slice(max(0, int(cy) - reach), min(n, int(cy) + reach))
        cols = slice(max(0, int(cx) - reach), min(n, int(cx) + reach))
        u, v = xx[rows, cols] - cx, yy[rows, cols] - cy
        p = u * np.cos(turn) + v * np.sin(turn)
        q = -u * np.sin(turn) + v * np.cos(turn)
        x[rows, cols][(abs(p) < a) & (abs(q) < b)] += r.uniform(-1.2, 1.2)
    x = gaussian_filter(x, 0.7, mode="wrap")
    x = (x - x.mean()) / x.std()
    return np.clip(118 + 48 * x, 8, 245).astype(np.float32)


@njit(parallel=True, fastmath=True, cache=True)
def _render(rays, R, P, tex, out, floor, wall, floor_scale, wall_scale):
    """Draw one frame into `out` [H, W].

    rays [H, W, 3] are the camera's viewing directions, R [H, 3, 3] and P [H, 3] the camera's
    rotation and position (m) at each row. `floor` and `wall` are the distances below and ahead of
    the origin, m, and the scales are in texture pixels per m.
    """
    H, W = out.shape
    n = tex.shape[0]
    for y in prange(H):
        r, p = R[y], P[y]
        for x in range(W):
            a, b, c = rays[y, x, 0], rays[y, x, 1], rays[y, x, 2]
            dx = r[0, 0] * a + r[0, 1] * b + r[0, 2] * c
            dy = r[1, 0] * a + r[1, 1] * b + r[1, 2] * c
            dz = r[2, 0] * a + r[2, 1] * b + r[2, 2] * c
            s1 = (floor - p[1]) / dy if dy > 1e-3 else 1e9
            s2 = (wall - p[2]) / dz if dz > 1e-3 else 1e9
            if s1 < s2:
                u = (p[0] + s1 * dx) * floor_scale
                v = (p[2] + s1 * dz) * floor_scale + 700
            else:
                u = (p[0] + s2 * dx) * wall_scale + 300
                v = (p[1] + s2 * dy) * wall_scale + 100
            u, v = u % n, v % n
            i, j = int(u), int(v)
            fu, fv = u - i, v - j
            i1, j1 = (i + 1) % n, (j + 1) % n
            i, j = i % n, j % n
            out[y, x] = (tex[j, i] * (1 - fu) + tex[j, i1] * fu) * (1 - fv) + (
                tex[j1, i] * (1 - fu) + tex[j1, i1] * fu
            ) * fv


def _rotation_matrices(v):
    """Rotation vectors [..., 3], rad, to matrices [..., 3, 3]."""
    angle = np.linalg.norm(v, axis=-1)[..., None, None] + 1e-15
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    K = K / angle
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def ffmpeg_writer(path, w, h, fps, options):
    """An ffmpeg process that encodes the 8-bit gray frames written to its standard input."""
    command = ["ffmpeg", "-y", "-loglevel", "error"]
    command += ["-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", fps, "-i", "-"]
    command += [*options, "-pix_fmt", "yuv420p", "-video_track_timescale", "120000", path]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def close_writer(process):
    process.stdin.close()
    if process.wait():
        raise RuntimeError("ffmpeg failed")


class Flight:
    """The truth on a 4 kHz clock; t = 0 is the start of the video.

    Parameters
    ----------
    seed : int
    duration : float
        Length of the video, s. The log starts `pre` earlier and ends `post` later.
    amp_urad : float
        Vibration amplitude of the strongest rotor, microradians.
    offset, ppm : float
        The log clock is `offset` s ahead and runs `ppm` parts per million fast.
    wobble : bool
        Add slow deliberate rotations near both ends, for matching video and log.
    uptilt : float
        Camera angle above the body's forward axis, deg.
    wander, jitter : float
        Standard deviation of slow and of fast changes of each rotor speed, Hz.
    shake : bool
        A hand-held calibration with the propellers off instead of a flight.
    hover : float
        Mean rotor speed, Hz.

    Attributes
    ----------
    t : [n] s
    speeds : [n, 4] rotor speeds, Hz
    angle, vibration : [n, 3] slow rotation and vibration about the body axes, rad
    camera_angle : [n, 3] slow rotation about the camera axes, rad
    position : [n, 3] camera position, m
    body_to_camera : [3, 3]
    """

    def __init__(
        self,
        seed=0,
        duration=24.0,
        amp_urad=60.0,
        pre=4.0,
        post=3.0,
        offset=3.7,
        ppm=40.0,
        wobble=True,
        uptilt=20.0,
        wander=1.2,
        shake=False,
        jitter=0.0,
        hover=320.0,
    ):
        # The order of the random draws fixes the flight that belongs to a seed.
        self.rng = np.random.default_rng(seed)
        self.duration, self.offset, self.ppm, self.fs = duration, offset, ppm, 4000.0
        self.t = np.arange(-pre, duration + post, 1 / self.fs)

        self.angle = np.stack([self._slow_signal(1.2, np.radians(1.5)) for _ in range(3)], 1)
        if wobble:
            self._add_wobble()
        if shake:
            self._add_shake()
            amp_urad = 0.0
        self.position = np.stack([self._slow_signal(0.5, a) for a in (0.12, 0.08, 0.12)], 1)

        steps = self._throttle_steps()
        self.speeds = (
            hover
            + np.array([-13.0, 9.0, -4.0, 16.0])
            + steps[:, None]
            + np.stack([self._slow_signal(0.4, wander) for _ in range(4)], 1)
        )
        if jitter:
            self.speeds = self.speeds + np.stack(
                [self._slow_signal(2.0, jitter) for _ in range(4)], 1
            )
        phase = 2 * np.pi * np.cumsum(self.speeds, 0) / self.fs + self.rng.uniform(0, 6.3, 4)
        strength = np.array([0.25, 0.3, 1.0, 0.2])  # the third rotor is the shaky one
        direction = self.rng.standard_normal((4, 3)) + 1j * self.rng.standard_normal((4, 3))
        direction = direction / np.linalg.norm(direction, axis=1)[:, None]
        self.vibration = np.real(
            np.exp(1j * phase) @ (amp_urad * 1e-6 * strength[:, None] * direction)
        )

        c, s = np.cos(np.radians(uptilt)), np.sin(np.radians(uptilt))
        level = np.array([[0, -1.0, 0], [0, 0, -1], [1, 0, 0]])
        self.body_to_camera = np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) @ level
        self.camera_angle = self.angle @ self.body_to_camera.T

    def _slow_signal(self, cutoff, sd):
        """Random signal below `cutoff` Hz with standard deviation `sd`, at the times self.t."""
        n = int(len(self.t) / (self.fs / SLOW_RATE)) + 2
        low_pass = butter(2, cutoff, fs=SLOW_RATE, output="sos")
        x = sosfiltfilt(low_pass, self.rng.standard_normal(n))
        return np.interp(self.t, self.t[0] + np.arange(n) / SLOW_RATE, sd * x / x.std())

    def _add_wobble(self):
        for center in (2.5, self.duration - 3.0):
            envelope = np.exp(-(((self.t - center) / 1.1) ** 2))
            phases = self.rng.uniform(0, 6, 3)
            for k, (degrees, f) in enumerate(((7, 1.1), (7, 0.9), (9, 0.7))):
                wave = np.sin(2 * np.pi * f * self.t + phases[k])
                self.angle[:, k] += np.radians(degrees) * envelope * wave

    def _add_shake(self):
        for k, (degrees, f) in enumerate(((6, 2.3), (6, 2.9), (8, 2.0))):
            phase = self.rng.uniform(0, 6)
            phase = 2 * np.pi * f * self.t + phase + 1.5 * self._slow_signal(0.3, 1.0)
            self.angle[:, k] += np.radians(degrees) * np.sin(phase)

    def _throttle_steps(self):
        """Every 4 s the common speed steps by up to 14 Hz."""
        steps = np.zeros(len(self.t))
        for c in np.arange(4.0, self.duration, 4.0):
            up = 1 / (1 + np.exp(-(self.t - c) / 0.12))
            down = 1 / (1 + np.exp(-(self.t - c - 4) / 0.12))
            steps += self.rng.uniform(-14, 14) * (up - down)
        return steps

    def log(self, path, rate=2000, erpm=True, n_poles=12, erpm_scale=1.0):
        """Write a CSV in the layout of blackbox_decode, and its header file.

        The logged rotor speed is the true one divided by `erpm_scale`. Returns (column names,
        values).
        """
        k = np.arange(0, len(self.t), int(self.fs / rate))
        noise = self.rng.normal(0, 0.8, self.angle.shape)
        unfiltered = np.gradient(self.angle + self.vibration, 1 / self.fs, axis=0)
        unfiltered = np.degrees(unfiltered) + noise
        filtered = np.degrees(np.gradient(self.angle, 1 / self.fs, axis=0))
        t_us = (self.t[k] * (1 + self.ppm * 1e-6) + self.offset + 5) * 1e6 + 31e6
        names = ["loopIteration", "time (us)"]
        columns = [np.arange(len(k)) * 2, np.round(t_us)]
        for name, gyro in (("gyroADC", filtered[k]), ("gyroUnfilt", unfiltered[k])):
            for i in range(3):
                names.append(f"{name}[{i}]")
                columns.append(np.round(gyro[:, i]))
        for i in range(3):
            names.append(f"accSmooth[{i}]")
            columns.append(np.round(2048 * (i == 2) + self.rng.normal(0, 20, len(k))))
        for i in range(4):
            names.append(f"motor[{i}]")
            columns.append(np.round(600 + self.speeds[k, i]))
        if erpm:
            for i in range(4):
                names.append(f"eRPM[{i}]")
                electrical = self.speeds[k, i] / erpm_scale * 60 * (n_poles / 2)
                columns.append(np.round(electrical / 100))
        values = np.stack(columns, 1).astype(np.int64)
        with open(path, "w") as f:
            f.write(", ".join(names) + "\n")
            np.savetxt(f, values, fmt="%d", delimiter=", ")
        with open(path[:-4] + ".header.txt", "w") as f:
            f.write(f"motor_poles:{n_poles}\n")
        return names, values

    def video(
        self,
        path,
        w=1280,
        h=720,
        fps=FPS,
        readout=7.5e-3,
        exposure=1 / 2000,
        codec="libx264",
        mbps=14.4,
        stabilized=False,
        noise=1.5,
    ):
        """Render and encode the video.

        14.4 Mbit/s at 720p is the 130 Mbit/s of the DJI O4 Pro at 4K, scaled by the pixel count.
        `readout` and `exposure` are in s, `noise` in gray levels.
        """
        yy, xx = np.mgrid[:h, :w]
        rays = Camera(w, h).rays(xx.astype(float), yy.astype(float)).astype(np.float32)
        tex = texture(1)
        slow = self._stabilized_angle() if stabilized else self.camera_angle
        blur = np.sinc(320 * exposure)
        angle = slow + self.vibration @ self.body_to_camera.T * blur

        options = ["-threads", "2", "-c:v", codec]
        options += ["-preset", "veryfast" if codec == "libx264" else "ultrafast"]
        options += ["-b:v", f"{mbps}M", "-maxrate", f"{1.2 * mbps}M", "-bufsize", f"{mbps}M"]
        options += ["-g", "60"]
        if codec == "libx265":
            options += ["-tag:v", "hvc1", "-x265-params", "log-level=error"]
        writer = ffmpeg_writer(path, w, h, f"{round(fps * 1001)}/1001", options)

        frame = np.empty((h, w), np.float32)
        grain = self.rng.normal(0, noise, (h + 64, w + 64)).astype(np.float32)
        row_time = (np.arange(h) / h - 0.5) * readout
        for i in range(int(self.duration * fps)):
            t = i / fps + row_time
            rotation = np.stack([np.interp(t, self.t, angle[:, k]) for k in range(3)], 1)
            position = np.stack([np.interp(t, self.t, self.position[:, k]) for k in range(3)], 1)
            _render(rays, _rotation_matrices(rotation), position, tex, frame, 1.2, 6.0, 130.0, 85.0)
            a, b = self.rng.integers(0, 64, 2)
            noisy = frame + grain[a : a + h, b : b + w] + 0.5
            writer.stdin.write(np.clip(noisy, 0, 255).astype(np.uint8).tobytes())
        close_writer(writer)

    def _stabilized_angle(self):
        """The camera rotation without its motion above about 0.5 Hz."""
        step = 20
        low_pass = butter(2, 0.5, fs=self.fs / step, output="sos")
        smooth = [sosfiltfilt(low_pass, self.camera_angle[::step, k]) for k in range(3)]
        return np.stack([np.interp(self.t, self.t[::step], x) for x in smooth], 1)
