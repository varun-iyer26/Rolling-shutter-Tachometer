"""Numerical helpers shared by the checks: image Jacobian, tone fits, and result files."""

import argparse
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def image_jacobian(u, v):
    """Image motion of a static point per small camera rotation, Eq. (2) in body axes.

    Eq. (2) uses camera axes (right, down, forward) and the rotation of the camera. Here the
    columns are roll, pitch, and yaw of a body frame with x forward, y left, z up. The two forms
    differ by the order and sign of the columns, which does not change any fitted energy.

    Parameters
    ----------
    u, v : ndarray, shape (n,)
        Normalized image coordinates, to the right and down.

    Returns
    -------
    tuple of ndarray, each of shape (n, 3)
        Horizontal and vertical motion per radian, in normalized image coordinates.
    """
    return np.stack([v, -u * v, 1 + u * u], -1), np.stack([-u, -(1 + v * v), u * v], -1)


def projected_tone_basis(eta, xi, S, d, jacobians):
    """Three-axis tone within one frame after a 2-D image polynomial is removed.

    Parameters
    ----------
    eta, xi : ndarray, shape (n,)
        Row and column coordinates scaled to [-1, 1].
    S : float
        Signed vibration cycles per readout.
    d : int
        Total degree of the polynomial; -1 for none.
    jacobians : sequence of ndarray, each of shape (n, 3)
        Image Jacobians of the two image axes.

    Returns
    -------
    ndarray, shape (2 n, 3), complex
        Projected response to a unit amplitude about each axis, both image axes stacked.
    """
    if d >= 0:
        poly = np.stack([xi**i * eta**j for i in range(d + 1) for j in range(d + 1 - i)], -1)
    else:
        poly = np.zeros((len(eta), 0))
    Q = np.linalg.qr(poly)[0]
    tone = np.exp(1j * np.pi * S * eta)[:, None]
    responses = [J * tone for J in jacobians]
    return np.concatenate([A - Q @ (Q.T @ A) for A in responses])


def parabola_offset(step, left, center, right):
    """Offset of the peak of a parabola through three equally spaced samples.

    Parameters
    ----------
    step : float
        Sample spacing, any unit.
    left, center, right : float or ndarray
        Values at the maximum and its two neighbors.

    Returns
    -------
    float or ndarray
        Distance from the central sample, in the unit of `step`.
    """
    return step * 0.5 * (left - right) / (left - 2 * center + right)


def print_table(title, rows, fmt="%.4g"):
    """Print a title and a list of numeric rows."""
    print(title)
    for row in rows:
        print(*[fmt % value for value in row])


def parse_results_dir(description):
    """Read the ``--out`` option, the directory for result files (default: ``results/``)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=RESULTS, help="directory for result files")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(path, data, indent=1):
    """Write a result file; NumPy scalars are converted to float."""
    with open(path, "w") as file:
        json.dump(data, file, indent=indent, default=float)
