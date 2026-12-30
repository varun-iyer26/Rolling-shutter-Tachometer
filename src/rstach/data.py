"""The containers passed between stages. `VideoData` is all that an estimator is ever given."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VideoData:
    """One video, as measured.

    It holds nothing from the flight log except, for an uncalibrated run, the size or sign of the
    readout time. `readout_source` states where the readout time came from.

    The middle row of frame i is captured at t[i], and image row y at t[i] + (y/h - 0.5) * readout.
    """

    T: np.ndarray
    """[n, 7] one row per feature and frame pair: frame i, x0, y0 (px in frame i), x1, y1 (px in
    frame i+1), forward-backward error (px), track id. A feature keeps its id over time."""
    ptr: np.ndarray
    """[n_frames] the rows of frame pair i are T[ptr[i]:ptr[i+1]]."""
    t: np.ndarray
    """[n_frames] capture time of each frame's middle row, s."""
    J: np.ndarray
    """[n, 2, 3] px per rad of camera rotation (axes x right, y down, z forward)."""
    w: int
    h: int
    readout: float
    """Time from image row 0 to row h, s. Negative if the bottom row is read first."""
    readout_source: str
    exposure: float | None = None
    """Exposure time, s."""
    name: str = ""
    frame_pattern: int = 1
    """Compressed frame types repeat with this period; 1 if no pattern was found."""
    lens: str = ""
    """Where the lens data came from."""

    @property
    def n_frames(self):
        return len(self.t)

    @property
    def fps(self):
        return (len(self.t) - 1) / (self.t[-1] - self.t[0])

    def row_times(self):
        """Capture times [n], s, of each feature in frame i and in frame i+1."""
        i = self.T[:, 0].astype(int)
        return (
            self.t[i] + (self.T[:, 2] / self.h - 0.5) * self.readout,
            self.t[i + 1] + (self.T[:, 4] / self.h - 0.5) * self.readout,
        )


@dataclass
class Window:
    """One estimate. If `called` is False, the method names no speed and `why` says why."""

    t0: float  # start and end on the video clock, s
    t1: float
    f: float = float("nan")  # estimated rotor speed, Hz (revolutions per second)
    stat: float = 0.0  # detection statistic, larger is stronger
    threshold: float = float("inf")
    called: bool = False
    why: str = ""
    amp_urad: float = float("nan")  # peak camera rotation at f, microradians
    f2: float = float("nan")  # runner-up at least 3 Hz away
    stat2: float = 0.0
    noise_px: float = float("nan")
    n_pairs: int = 0
    n_points: int = 0
    extra: dict = field(default_factory=dict)


def build(tracks, t, camera, readout, source, exposure=None, name=""):
    """Pack the tracker's output into a `VideoData`.

    Parameters
    ----------
    tracks : dict
        `T` as described in `VideoData`, and the image size `w`, `h` in px.
    t : array
        Capture time of each frame's middle row, s.
    camera : Camera
    readout : float
        Signed readout time, s.
    source : str
        Where the readout time came from.
    exposure : float, optional
        Exposure time, s.
    name : str
    """
    T = tracks["T"].astype(float)
    T = T[np.argsort(T[:, 0], kind="stable")]
    T = T[T[:, 0] < len(t) - 1]
    ptr = np.searchsorted(T[:, 0], np.arange(len(t)))
    if len(T):
        J = camera.jac((T[:, 1] + T[:, 3]) / 2, (T[:, 2] + T[:, 4]) / 2)
    else:
        J = np.zeros((0, 2, 3))
    return VideoData(
        T=T,
        ptr=ptr,
        t=np.asarray(t, float),
        J=J,
        w=int(tracks["w"]),
        h=int(tracks["h"]),
        readout=readout,
        readout_source=source,
        exposure=exposure,
        name=name,
    )
