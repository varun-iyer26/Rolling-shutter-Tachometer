"""Lens model and the image motion caused by a small camera rotation."""

import numpy as np

# DJI O4 Pro, Wide, 3840 px wide: focal length and OpenCV-fisheye coefficients that DJI stored in
# one clip (github.com/parhipov/DJIFix, docs/HANDOFF.md). Used only when the video carries no lens
# data.
O4PRO_FOCAL_PER_WIDTH = 1457.07 / 3840
O4PRO_K = (0.15513, 0.13714, -0.09386, 0.0041704)


class Camera:
    """Fisheye camera with the principal point at the image center.

    Camera axes: x right, y down, z forward.

    Parameters
    ----------
    w, h : int
        Image size, px.
    focal : float, optional
        Focal length, px. If missing, the DJI O4 Pro Wide lens is assumed.
    k : sequence of 4 floats, optional
        OpenCV-fisheye distortion coefficients. If missing, they are zero for a given focal length.
    """

    def __init__(self, w, h, focal=None, k=None):
        self.w, self.h = w, h
        self.source = "video metadata" if focal else "assumed O4 Pro Wide"
        self.f = float(focal or O4PRO_FOCAL_PER_WIDTH * w)
        if k is not None:
            self.k = tuple(k)
        else:
            self.k = O4PRO_K if not focal else (0, 0, 0, 0)

    def rays(self, x, y):
        """Unit rays, shape (..., 3), of the pixels (x, y)."""
        k = self.k
        a, b = (x - self.w / 2 + 0.5) / self.f, (y - self.h / 2 + 0.5) / self.f
        radius = np.hypot(a, b)
        # Newton iterations for the angle from the optical axis; the clip keeps corners stable.
        theta = np.minimum(radius, 1.5)
        for _ in range(12):
            t2 = theta * theta
            p = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
            dp = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])))
            theta = np.clip(theta - (p - radius) / np.maximum(dp, 0.2), 0, 1.5)
        q = np.sin(theta) / np.maximum(radius, 1e-12)
        return np.stack([a * q, b * q, np.cos(theta)], -1)

    def project(self, X):
        """Pixel coordinates, shape (..., 2), of points or rays X with shape (..., 3)."""
        k = self.k
        r = np.hypot(X[..., 0], X[..., 1])
        theta = np.arctan2(r, X[..., 2])
        t2 = theta * theta
        d = theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) / np.maximum(r, 1e-12)
        return np.stack(
            [
                self.f * d * X[..., 0] + self.w / 2 - 0.5,
                self.f * d * X[..., 1] + self.h / 2 - 0.5,
            ],
            -1,
        )

    def jac(self, x, y):
        """Pixels moved per radian of camera rotation about its x, y and z axes, static scene.

        Returns shape (..., 2, 3), by central differences through the lens model.
        """
        X = self.rays(x, y)
        J = np.empty(np.shape(x) + (2, 3))
        eps = 1e-4
        for axis in range(3):
            w = np.zeros(3)
            w[axis] = eps
            dX = np.cross(X, w)  # a rotation w of the camera moves a ray by -w x ray
            J[..., :, axis] = (self.project(X + dX) - self.project(X - dX)) / (2 * eps)
        return J
