"""Small numerical helpers shared by several modules."""

import numpy as np


def distance_to_multiple(f, spacing):
    """Distance from `f` to the nearest integer multiple of `spacing` (same unit as `f`)."""
    return np.abs((f + spacing / 2) % spacing - spacing / 2)


def cumulative_integral(t, x):
    """Trapezoidal integral of the columns of `x` ([n, k]) from t[0] to each t; starts at 0."""
    steps = (x[1:] + x[:-1]) / 2 * np.diff(t)[:, None]
    return np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(steps, 0)])


def interp_columns(t_new, t, x, **kwargs):
    """`np.interp` applied to every column of `x` ([n, k]); the columns form the last axis."""
    return np.stack([np.interp(t_new, t, x[:, k], **kwargs) for k in range(x.shape[1])], -1)
