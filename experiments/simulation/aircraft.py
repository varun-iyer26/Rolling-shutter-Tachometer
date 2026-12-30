"""Model of the test aircraft: vibration amplitudes, gyroscope filter, camera mount, and camera.

The aircraft is a ducted quadrotor with an onboard 4K camera. Angles are in rad unless stated.
"""

from dataclasses import dataclass

import numpy as np

DEG = np.pi / 180  # rad per degree
ERPM_SCALE = 1.009  # vibration line over logged rotor speed, measured on the flight logs
CAMERA_PITCH = 20 * DEG  # camera pitched up relative to the airframe
MOUNT_DAMPING = 0.1  # assumed damping ratio of a rubber mount
GYRO_FILTER_HZ = 258.0  # assumed second-order anti-alias filter of the gyroscope

# Measured once-per-revolution amplitude in the logged unfiltered gyroscope signal, deg/s: rms
# over 250 ms windows of the peak amplitude, by order tracking. Rows: roll, pitch, yaw. Columns:
# rotors 1 to 4 in Betaflight order.
GYRO_AMPLITUDE = {
    "flight1": [[3.3, 2.7, 2.8, 11.7], [2.3, 1.8, 1.0, 6.2], [1.0, 0.7, 0.9, 2.4]],
    "flight2": [[1.7, 2.6, 1.6, 2.1], [1.0, 0.8, 0.7, 1.6], [2.2, 3.5, 1.3, 3.6]],
    "flight3": [[2.9, 8.2, 4.0, 6.2], [1.9, 2.5, 1.6, 2.0], [2.0, 3.9, 1.6, 3.9]],
    "flight4": [[4.4, 9.7, 6.4, 6.1], [2.2, 2.7, 2.8, 2.1], [2.4, 4.3, 2.1, 3.4]],
    "flight5": [[4.1, 6.5, 3.1, 4.8], [1.8, 1.1, 1.1, 1.0], [2.4, 3.3, 1.4, 2.7]],
    "flight6": [[3.6, 9.3, 3.7, 6.2], [2.0, 1.6, 1.3, 4.0], [2.2, 3.7, 1.2, 3.6]],
    "flight7": [[3.7, 6.8, 3.1, 4.2], [1.5, 2.2, 0.9, 2.5], [1.8, 4.0, 0.9, 3.0]],
}


@dataclass(frozen=True)
class Camera:
    """Pinhole camera; width, height, and focal length in px."""

    width: int
    height: int
    focal: float


CAMERA_4K = Camera(3840, 2160, 1457.0)


def gyro_filter_gain(f):
    """Gain of the assumed gyroscope anti-alias filter at f (Hz)."""
    return 1 / np.sqrt(1 + (f / GYRO_FILTER_HZ) ** 4)


def mount_response(f, natural_frequency, damping=MOUNT_DAMPING):
    """Complex ratio of camera to airframe angle for a base-excited one-degree-of-freedom mount.

    Parameters
    ----------
    f : float or ndarray
        Vibration frequency, Hz.
    natural_frequency : float or None
        Natural frequency of the mount, Hz; None for a rigid mount.
    damping : float, optional
        Damping ratio.

    Returns
    -------
    complex or ndarray
    """
    if natural_frequency is None:
        return np.ones_like(np.asarray(f, float)) + 0j
    r = np.asarray(f) / natural_frequency
    return (1 + 2j * damping * r) / (1 - r**2 + 2j * damping * r)


def exposure_gain(f, exposure):
    """Gain sinc(f T_e) of Eq. (3) for a frequency in Hz and an exposure in s."""
    return np.sinc(np.asarray(f) * exposure)


def body_to_camera(v):
    """Rotate body roll, pitch, yaw components to the camera axes (right, down, forward).

    Parameters
    ----------
    v : ndarray, shape (3, ...)
        Components in any unit.

    Returns
    -------
    ndarray, shape (3, ...)
    """
    roll, pitch, yaw = v
    c, s = np.cos(CAMERA_PITCH), np.sin(CAMERA_PITCH)
    return np.array([pitch, c * yaw - s * roll, c * roll + s * yaw])
