"""Closed forms of the observability analysis (Sec. III of the paper).

Notation
--------
S : signed vibration cycles per readout, ``S = f * T_r`` (dimensionless).
d : degree of the row polynomial removed from every frame; ``d = -1`` removes nothing.
x : phase offset between the tone and a static offset over the window, in cycles, Eq. (10).
Lambda : energy-to-noise ratio of the tone, Eq. (9) (dimensionless).
T : window length, s.
F : frame rate, frames/s.

Frequencies are in Hz and times in seconds. Functions accept scalars or NumPy arrays unless
stated otherwise.
"""

import numpy as np
from scipy.special import fresnel, i0e, spherical_jn
from scipy.stats import ncx2, norm


def chi(S, d):
    """Share of a tone left after a row polynomial is removed from every frame, Eq. (8).

    The tone is equally strong in all rows, and the share is averaged over its phase.

    Parameters
    ----------
    S : float or ndarray
        Vibration cycles per readout.
    d : int
        Degree of the polynomial; -1 for none.

    Returns
    -------
    float or ndarray
        Share between 0 and 1.
    """
    b = np.pi * np.asarray(S, float)
    if d < 0:
        return np.ones_like(b)
    return 1 - sum((2 * l + 1) * spherical_jn(l, b) ** 2 for l in range(d + 1))


def projected_overlap(S1, S2, d):
    """Inner product of two tones after the same polynomial removal, numerator of Eq. (15).

    Parameters
    ----------
    S1, S2 : float or ndarray
        Cycles per readout of the two tones. For a feature share c < 1 of the rows, pass c*S.
    d : int
        Degree of the polynomial; -1 for none.

    Returns
    -------
    float or ndarray
        The bracket in the numerator of Eq. (15), before squaring.
    """
    b1, b2 = np.pi * np.asarray(S1, float), np.pi * np.asarray(S2, float)
    return np.sinc(np.asarray(S1) - np.asarray(S2)) - sum(
        (2 * l + 1) * spherical_jn(l, b1) * spherical_jn(l, b2) for l in range(d + 1)
    )


def R2(S1, S2, d=-1):
    """Share of a tone of slope S1 that an alias of slope S2 reproduces, Eq. (15).

    Parameters
    ----------
    S1, S2 : float or ndarray
        Cycles per readout of the tone and of the alias. For a feature share c < 1 of the rows,
        pass c*S. A mirror alias has the opposite sign.
    d : int, optional
        Degree of the polynomial removed from every frame; -1 (default) for none.

    Returns
    -------
    float or ndarray
        Squared normalized overlap, 0 to 1.
    """
    return projected_overlap(S1, S2, d) ** 2 / (chi(S1, d) * chi(S2, d))


def rho_shift(x):
    """Share of amplitude information left beside free rest positions, 1 - sinc^2(x).

    This is the quantity rho defined in the text between Eqs. (10) and (11).

    Parameters
    ----------
    x : float or ndarray
        Phase offset in cycles, Eq. (10).

    Returns
    -------
    float or ndarray
        Share between 0 and 1.
    """
    return 1 - np.sinc(x) ** 2


def two_tone_information(x):
    """Normalized speed information of one tone beside a second tone at phase offset x.

    A static rest position is the special case of a second tone at zero relative frequency.
    ``12 * q_own`` equals 1/V(x) of Eq. (11).

    Parameters
    ----------
    x : float or ndarray
        Frequency difference times window length, in cycles. Must not be 0.

    Returns
    -------
    q_own, q_cross : float or ndarray
        Diagonal and off-diagonal elements of the information matrix of the two frequencies,
        after both amplitudes are eliminated, in units of (2 pi T)^2 Lambda.
    """
    s = np.pi * np.asarray(x, float)
    g = np.sin(s) / s
    g1 = (np.sin(s) - s * np.cos(s)) / (2 * s * s)
    g2 = -((-s * s * np.sin(s) - 2 * s * np.cos(s) + 2 * np.sin(s)) / s**3) / 4
    q11 = 1 / 12 - g1**2 / (1 - g * g)
    q12 = g2 - g * g1**2 / (1 - g * g)
    return q11, q12


def infl(x, c=0.0):
    """Variance inflation of the speed estimate, V(x) of Eq. (11) for c = 0.

    Parameters
    ----------
    x : float or ndarray
        Phase offset in cycles, Eq. (10), or spacing of two rotors times window length.
    c : float, optional
        For a second rotor of unknown speed: Re(a1^H a2) / (|a1| |a2|) with the amplitudes
        referred to the window center. The default 0 also covers a static rest position.

    Returns
    -------
    float or ndarray
        Factor of at least 1 on the variance of an isolated tone.
    """
    a, b = two_tone_information(x)
    return 1 / (12 * a) / (1 - (c * b / a) ** 2)


def speed_variance_bound(Lambda, T):
    """Lower bound on the speed variance far from a multiple of the frame rate, Eq. (11), V = 1.

    Parameters
    ----------
    Lambda : float or ndarray
        Energy-to-noise ratio, Eq. (9).
    T : float
        Window length, s.

    Returns
    -------
    float or ndarray
        Variance in Hz^2.
    """
    return 12 / ((2 * np.pi * T) ** 2 * Lambda)


def estimator_share(f, F, T_b):
    """Share D(f) of the tone energy that the pairwise estimator uses, Eq. (12).

    Parameters
    ----------
    f : float or ndarray
        Vibration frequency, Hz.
    F : float
        Frame rate, frames/s.
    T_b : float
        Block length over which a line in time is removed from every track, s.

    Returns
    -------
    float or ndarray
        Share relative to the best frequency, 0 to 1.
    """
    f = np.asarray(f, float)
    return np.sin(np.pi * f / F) ** 2 * chi((f - F * np.round(f / F)) * T_b, 1)


def readout_tolerance(f, F):
    """Range of T_a / T_r in which the nearest-slope rule selects the true speed, Eq. (14).

    Parameters
    ----------
    f : float or ndarray
        Vibration frequency, Hz; must exceed F / 2.
    F : float
        Frame rate, frames/s.

    Returns
    -------
    low, high : float or ndarray
        Limits on assumed over true readout time.
    """
    return 2 * f / (2 * f + F), 2 * f / (2 * f - F)


def resolving_speed_step(f1, f2, k, F, T_r, sigma_S, z):
    """Speed change that separates the true speed from alias k, right side of Eq. (16).

    Parameters
    ----------
    f1, f2 : float
        Speeds before and after the change, Hz.
    k : int
        Alias index, not 0.
    F : float
        Frame rate, frames/s.
    T_r : float
        Readout time, s.
    sigma_S : float
        Standard deviation of each slope measurement, cycles.
    z : float
        Gaussian quantile; the error probability is about Q(z).

    Returns
    -------
    float
        Smallest sufficient |f2 - f1|, Hz.
    """
    return 2 * z * sigma_S * np.hypot(f1 + k * F, f2 + k * F) / (abs(k) * F * abs(T_r))


def mixture_weights(amplitudes, K=None):
    """Weights with which unresolved rotors enter the reported speed, Eq. (17).

    Parameters
    ----------
    amplitudes : ndarray, shape (n_rotors, n_axes)
        Complex vibration amplitudes, any common unit.
    K : ndarray, shape (n_axes, n_axes), optional
        Mean of J^T J over the features. The identity by default.

    Returns
    -------
    ndarray, shape (n_rotors,)
        Real weights that sum to one. A weight can be negative.
    """
    total = amplitudes.sum(0)
    if K is None:
        return np.real(amplitudes @ total.conj()) / (abs(total) ** 2).sum()
    weighted = K @ total
    return np.real(amplitudes.conj() @ weighted) / np.real(total.conj() @ weighted)


def ramp_gain(r, T):
    """Coherent energy gain of a constant tone fitted to a linear speed ramp (Sec. III.D).

    ``T * ramp_gain(r, T)`` is largest at T = 1.45 / sqrt(|r|), the upper window limit.

    Parameters
    ----------
    r : float or ndarray
        Rate of change of the speed, Hz/s.
    T : float or ndarray
        Window length, s.

    Returns
    -------
    float or ndarray
        Gain between 0 and 1.
    """
    v = T * np.sqrt(np.abs(r) / 2) + 1e-12
    fresnel_s, fresnel_c = fresnel(v)
    return (fresnel_s**2 + fresnel_c**2) / v**2


def slope_information(S, d):
    """Fisher information on S per unit energy of the unprojected tone, amplitude unknown.

    It supplies the slope error sigma_S = 1 / sqrt(Lambda * slope_information) used with Eq. (16),
    where Lambda is the energy-to-noise ratio before the polynomial is removed.

    Parameters
    ----------
    S : float or ndarray
        Vibration cycles per readout.
    d : int
        Degree of the row polynomial removed from every frame; -1 for none.

    Returns
    -------
    float or ndarray
        Information in cycles^-2; pi^2 / 3 when nothing is removed.
    """
    b = np.pi * np.asarray(S, float)

    def derivative(l):
        return spherical_jn(l, b, derivative=True)

    c = chi(S, d)
    dc = -2 * sum((2 * l + 1) * spherical_jn(l, b) * derivative(l) for l in range(d + 1))
    return np.pi**2 * (
        1 / 3 - sum((2 * l + 1) * derivative(l) ** 2 for l in range(d + 1)) - (dc / 2) ** 2 / c
    )


def _marcum_q1(a, b):
    """First-order Marcum Q function."""
    return ncx2.sf(b * b, 2, a * a)


def alias_error_noncoherent(Lambda, r2):
    """Probability that an alias of overlap r2 beats the true speed, amplitude and phase unknown.

    Textbook result for noncoherent detection of two correlated signals. It turns the overlap of
    Eq. (15) into an error rate.

    Parameters
    ----------
    Lambda : float or ndarray
        Tone energy over noise variance.
    r2 : float or ndarray
        Overlap, Eq. (15).

    Returns
    -------
    float or ndarray
        Probability.
    """
    q = np.sqrt(1 - r2)
    a, b = np.sqrt(Lambda / 4 * (1 - q)), np.sqrt(Lambda / 4 * (1 + q))
    return _marcum_q1(a, b) - 0.5 * np.exp(-((a - b) ** 2) / 2) * i0e(a * b)


def alias_error_coherent(Lambda, r2):
    """Large-energy approximation of `alias_error_noncoherent`, Q(sqrt(Lambda (1 - r2)) / 2).

    Parameters
    ----------
    Lambda : float or ndarray
        Tone energy over noise variance.
    r2 : float or ndarray
        Overlap, Eq. (15).

    Returns
    -------
    float or ndarray
        Probability.
    """
    return norm.sf(0.5 * np.sqrt(Lambda * (1 - r2)))
