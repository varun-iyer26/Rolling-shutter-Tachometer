"""Reduced tone equations for every 83 ms block and trial frequency of a flight.

A flight is cut into blocks of a few frame pairs. In each block the camera rotation and the track
polynomials are eliminated. For every trial frequency f this leaves equations (A_b, g_b) for the six
tone amplitudes, with the phase zero at the block time t_b. Any smooth speed track f(t) can then be
tested over many blocks without going back to the video:

    phi_b = 2 pi (integral of f up to t_b),
    A = sum_b w_b R_b' A_b(f(t_b)) R_b,    g = sum_b w_b R_b' g_b(f(t_b)),

where R_b rotates the amplitudes by phi_b and w_b is the weight of the block.
"""

import numpy as np

from .core import fit_ego, make_window, tone_equations

F0, DF, NF = 60.0, 2.0, 211  # first trial frequency (Hz), step (Hz) and number
GRID = F0 + DF * np.arange(NF)
UPPER = np.triu_indices(6)


def compute_blocks(F, nb=10, max_points=250, dk=1 / 120, dk_fast=1 / 240, v_fast=200.0, q=2):
    """Reduced tone equations of every block of a flight.

    With a knot spacing of 1/240 s a tone can be traded against its alias at +120 Hz, so the wider
    spacing is used in slow motion. In fast motion the real rotation reaches higher frequencies and
    needs the closer knots.

    Parameters
    ----------
    F : core.Flight
    nb : int
        Frame pairs per block.
    max_points : int
        Thin the tracks to about this many per frame.
    dk, dk_fast : float
        Knot spacing of the rotation spline in slow and fast image motion, s.
    v_fast : float
        Median image speed above which `dk_fast` is used, px/s.
    q : int
        Polynomial terms for each track segment and image axis.

    Returns
    -------
    dict of arrays, one entry per block
        t : middle of the block, s. A : [blocks, NF, 21], upper triangle of the reduced matrix.
        g : [blocks, NF, 6]. s2 : residual variance, px^2, infinite if the block has no estimate.
        dof : degrees of freedom. scale : robust residual, px. speed : median image speed, px/s.
        npt : displacements per frame pair.
    """
    n = (len(F.frame_time) - 1) // nb
    out = dict(
        t=np.zeros(n),
        A=np.zeros((n, NF, 21), np.float32),
        g=np.zeros((n, NF, 6), np.float32),
        s2=np.full(n, np.inf),
        dof=np.zeros(n),
        scale=np.zeros(n),
        speed=np.zeros(n),
        npt=np.zeros(n),
    )
    for b in range(n):
        start, stop = F.frame_time[b * nb], F.frame_time[b * nb + nb]
        out["t"][b] = (start + stop) / 2
        w = make_window(F, start - 1e-4, stop + F.period / 2, segment=1.0, max_points=max_points)
        if w is None or w.n_frames < nb - 1:
            continue
        try:
            fit_ego(w, dk_fast if w.speed > v_fast else dk, q)
        except np.linalg.LinAlgError:
            continue
        if w.dof < 100:
            continue
        w.tm = out["t"][b]
        A, g = tone_equations(w, GRID)
        out["A"][b], out["g"][b] = A[:, UPPER[0], UPPER[1]], g
        out["s2"][b], out["dof"][b], out["scale"][b] = w.variance, w.dof, w.scale
        out["speed"][b], out["npt"][b] = w.speed, w.points
    return out
