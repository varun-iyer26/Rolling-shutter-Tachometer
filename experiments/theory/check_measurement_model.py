"""Check the measurement model of Eqs. (1) to (3) against rendered images and exact projection.

Written to ``measurement_model.json``:

a_render
    Patches of a random texture are rendered with a row-wise exposure and tracked. Columns:
    frequency (Hz), exposure (ms), patch height (rows), measured gain, sinc(f T_e) times the
    average over the patch height, sinc(f T_e) of Eq. (3), phase error (deg), residual scatter
    over vibration amplitude.
b_linear_rel_err
    Relative rms difference between exact perspective projection with row times from the actual
    position and the small-angle model of Eq. (3).
c_translation
    The vibration also translates the camera, and a rotation-only tone is fitted. Columns: lever
    arm (m), nearest and farthest depth (m), lever arm times rms inverse depth, tone energy left
    unexplained, frequency shift (Hz), relative amplitude error. The last three support the
    statement that depth is not needed to measure speed.
"""

import numpy as np
from numerics import image_jacobian, parabola_offset, parse_results_dir, print_table, save_json

HALF_HEIGHT, HALF_WIDTH = 1440 / 1457, 1920 / 1457  # normalized image coordinates


class Texture:
    """Smooth random brightness pattern made of plane waves, with an analytic gradient."""

    def __init__(self, rng, n_waves=150):
        k = rng.normal(size=(n_waves, 2)) * 0.55  # rad/px
        self.k = k[np.hypot(*k.T) < 1.6]
        self.phase = rng.uniform(0, 6.3, len(self.k))
        self.amplitude = rng.normal(size=len(self.k))

    def _argument(self, x, y):
        return x[..., None] * self.k[:, 0] + y[..., None] * self.k[:, 1] + self.phase

    def value(self, x, y):
        """Brightness at pixel coordinates (x, y)."""
        return np.cos(self._argument(x, y)) @ self.amplitude

    def gradient(self, x, y):
        """Brightness gradient along x and y, per pixel."""
        s = -np.sin(self._argument(x, y)) * self.amplitude
        return s @ self.k[:, 0], s @ self.k[:, 1]


def track_patch(texture, image, X, Y):
    """Gauss-Newton displacement (px) of a rendered patch relative to the texture."""
    p = np.zeros(2)
    for _ in range(6):
        gx, gy = texture.gradient(X - p[0], Y - p[1])
        G = np.stack([-gx.ravel(), -gy.ravel()], 1)
        residual = image - texture.value(X - p[0], Y - p[1])
        p += np.linalg.lstsq(G, residual.ravel(), rcond=None)[0]
    return p


def rendered_gain(rng):
    """Gain and phase of the tracked vibration in rendered rolling-shutter patches."""
    height, T_r = 480, 0.012  # rows, s
    amplitude = 0.3  # px
    texture = Texture(rng)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    rows = []
    for f, exposure, patch in (
        (320, 0.0002, 21),
        (320, 0.001, 21),
        (320, 0.002, 21),
        (200, 0.0025, 21),
        (320, 0.0005, 41),
        (200, 0.0005, 61),
        (320, 0.0002, 81),
    ):
        tracked = []
        phases = []
        half = patch // 2
        for _ in range(60):
            cx, cy = rng.uniform(50, 600), rng.uniform(60, height - 60)
            t0 = rng.uniform(0, 1)
            X, Y = np.meshgrid(
                np.arange(-half, half + 1) + np.round(cx),
                np.arange(-half, half + 1) + np.round(cy),
            )
            t = t0 + Y / height * T_r
            # Gauss-Legendre quadrature over the exposure of every row.
            image = sum(
                weights[q]
                / 2
                * texture.value(
                    X - amplitude * np.cos(2 * np.pi * f * (t + nodes[q] * exposure / 2)), Y
                )
                for q in range(8)
            )
            tracked.append(track_patch(texture, image, X, Y)[0])
            phases.append(2 * np.pi * f * (t0 + np.round(cy) / height * T_r))
        B = np.stack([np.cos(phases), -np.sin(phases)], 1)
        c = np.linalg.lstsq(B, np.array(tracked), rcond=None)[0]
        rows.append(
            [
                f,
                exposure * 1e3,
                patch,
                np.hypot(*c) / amplitude,
                float(np.sinc(f * exposure) * np.sinc(f * T_r * patch / height)),
                float(np.sinc(f * exposure)),
                np.degrees(np.arctan2(c[1], c[0])),
                np.std(np.array(tracked) - B @ c) / amplitude,
            ]
        )
    return rows


def project_points(f, rotation, translation, F, T_r, n_frames, depth, u0, v0):
    """Exact perspective positions of static points seen by a vibrating rolling-shutter camera.

    Parameters
    ----------
    f : float
        Vibration frequency, Hz.
    rotation : ndarray, shape (3,), complex
        Rotation amplitude about the body axes (x forward, y left, z up), rad.
    translation : ndarray, shape (3,), complex
        Translation amplitude along the body axes, m.
    F, T_r : float
        Frame rate (frames/s) and readout time (s).
    n_frames : int
        Number of frames.
    depth : ndarray, shape (n,)
        Depth of the points, m.
    u0, v0 : ndarray, shape (n,)
        Normalized image coordinates at rest, to the right and down.

    Returns
    -------
    positions : ndarray, shape (n_frames, n, 2)
        Normalized image coordinates.
    times : ndarray, shape (n_frames, n)
        Capture times, s.
    """
    points = np.stack([depth, -u0 * depth, -v0 * depth], -1)
    positions = np.empty((n_frames, len(depth), 2))
    times = np.empty((n_frames, len(depth)))
    for n in range(n_frames):
        v = v0.copy()
        for _ in range(4):  # the capture time depends on the row, which depends on the time
            t = n / F + (v / HALF_HEIGHT + 1) / 2 * T_r
            tone = np.exp(2j * np.pi * f * t)[:, None]
            angles = np.real(tone * rotation)
            p = points - np.real(tone * translation)
            angle = np.linalg.norm(angles, axis=1, keepdims=True) + 1e-18
            axis = -angles / angle
            q = (
                p * np.cos(angle)
                + np.cross(axis, p) * np.sin(angle)
                + axis * (axis * p).sum(1, keepdims=True) * (1 - np.cos(angle))
            )
            image = np.stack([-q[:, 1] / q[:, 0], -q[:, 2] / q[:, 0]], -1)
            v = image[:, 1]
        positions[n] = image
        times[n] = t
    return positions, times


def exact_projection(rng):
    """Error of the linear model and effect of camera translation on a rotation-only fit."""
    F, T_r, n_frames, n_points, f = 60.0, 0.0136, 60, 250, 320.0
    u0 = rng.uniform(-HALF_WIDTH, HALF_WIDTH, n_points)
    v0 = rng.uniform(-HALF_HEIGHT, HALF_HEIGHT, n_points)
    depth = rng.uniform(2, 20, n_points)
    rotation = np.array([30, 20 + 25j, -40j]) * 1e-6
    jacobians = image_jacobian(u0, v0)

    positions, _ = project_points(f, rotation, np.zeros(3), F, T_r, n_frames, depth, u0, v0)
    rest_times = np.arange(n_frames)[:, None] / F + (v0 / HALF_HEIGHT + 1) / 2 * T_r
    linear = np.stack(
        [np.real(np.exp(2j * np.pi * f * rest_times) * (J @ rotation)) for J in jacobians], -1
    )
    exact = positions - np.stack([u0, v0], -1)
    linear_error = float(np.sqrt(((exact - linear) ** 2).sum() / (exact**2).sum()))

    poly = np.stack(
        [(u0 / HALF_WIDTH) ** i * (v0 / HALF_HEIGHT) ** j for i in range(3) for j in range(3 - i)],
        1,
    )
    Q = np.linalg.qr(poly)[0]

    def fit_rotation(positions, times, frequency):
        """Explained share of the motion and complex amplitudes of a rotation-only tone."""
        tone = np.exp(2j * np.pi * frequency * times)
        columns = []
        for J in jacobians:
            s = tone[:, :, None] * J
            D = np.concatenate([s.real, -s.imag], -1)
            D = D - D.mean(0)
            columns.append(D - np.einsum("ij,mjc->mic", Q @ Q.T, D))
        D = np.stack(columns, 2).reshape(-1, 6)
        y = positions.reshape(-1)
        c = np.linalg.lstsq(D, y, rcond=None)[0]
        return ((D @ c) ** 2).sum() / (y @ y), c[:3] + 1j * c[3:]

    rows = []
    step = 0.05  # Hz
    for lever_arm, (nearest, farthest) in (
        (0.05, (3, 30)),
        (0.05, (1, 3)),
        (0.2, (1, 3)),
        (0.05, (0.3, 1)),
    ):
        depth = 1 / rng.uniform(1 / farthest, 1 / nearest, n_points)
        direction = rng.normal(size=3) + 1j * rng.normal(size=3)
        translation = lever_arm * np.linalg.norm(rotation) * (direction / np.linalg.norm(direction))
        positions, times = project_points(f, rotation, translation, F, T_r, n_frames, depth, u0, v0)
        moved = positions - positions.mean(0)
        moved = moved - np.einsum("ij,mjc->mic", Q @ Q.T, moved)
        grid = f + np.arange(-6, 7) * step
        explained = [fit_rotation(moved, times, g)[0] for g in grid]
        i = int(np.argmax(explained))
        peak = grid[i] + parabola_offset(step, *explained[i - 1 : i + 2])
        amplitude = fit_rotation(moved, times, f)[1]
        rows.append(
            [
                lever_arm,
                nearest,
                farthest,
                lever_arm * np.sqrt(np.mean(1 / depth**2)),
                1 - max(explained),
                peak - f,
                np.linalg.norm(amplitude - rotation) / np.linalg.norm(rotation),
            ]
        )
    return linear_error, rows


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    rng = np.random.default_rng(8)
    result = {"a_render": rendered_gain(rng)}
    result["b_linear_rel_err"], result["c_translation"] = exact_projection(rng)
    print_table(
        "rendered patches: f Te(ms) rows | gain measured, with patch height, sinc(f Te) | phase "
        "error (deg) | scatter",
        result["a_render"],
        "%.3g",
    )
    print("relative rms error of the linear model:", result["b_linear_rel_err"])
    print_table(
        "lever arm, depth range (m) | arm * rms(1/Z) | energy unexplained | frequency shift (Hz)"
        " | amplitude error",
        result["c_translation"],
        "%.3g",
    )
    save_json(out_dir / "measurement_model.json", result)


if __name__ == "__main__":
    main()
