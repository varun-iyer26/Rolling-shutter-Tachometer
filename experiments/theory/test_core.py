"""Tests of the closed forms in core.py against numerical integration and least squares."""

import numpy as np
import pytest
from core import (
    R2,
    alias_error_coherent,
    alias_error_noncoherent,
    chi,
    estimator_share,
    infl,
    mixture_weights,
    projected_overlap,
    ramp_gain,
    readout_tolerance,
    resolving_speed_step,
    rho_shift,
    slope_information,
    speed_variance_bound,
    two_tone_information,
)
from numerics import image_jacobian
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

ETA = (np.arange(4000) + 0.5) / 2000 - 1  # row coordinate in [-1, 1]


def remove_polynomial(tone, d, eta=ETA):
    """Residual of a least-squares fit of a polynomial of degree d."""
    if d < 0:
        return tone
    A = np.vander(eta, d + 1).astype(complex)
    return tone - A @ np.linalg.lstsq(A, tone, rcond=None)[0]


def row_tone(S, eta=ETA):
    return np.exp(1j * np.pi * S * eta)


@pytest.mark.parametrize("d", [-1, 0, 1, 2, 3])
@pytest.mark.parametrize("S", [0.3, 1.24, 2.7])
def test_chi_is_the_residual_of_a_polynomial_fit(S, d):
    residual = remove_polynomial(row_tone(S), d)
    assert chi(S, d) == pytest.approx(np.mean(abs(residual) ** 2), abs=1e-6)


def test_half_of_the_tone_remains_at_the_quoted_slope():
    assert brentq(lambda S: chi(S, 2) - 0.5, 0.5, 2) == pytest.approx(1.24, abs=0.005)
    assert 1.24 / 300 == pytest.approx(4.1e-3, abs=0.05e-3)


@pytest.mark.parametrize("d", [-1, 0, 2])
@pytest.mark.parametrize("S1, S2", [(1.58, 2.5), (1.58, -1.26), (4.35, 5.2)])
def test_overlap_matches_a_least_squares_fit(S1, S2, d):
    z1, z2 = (remove_polynomial(row_tone(S), d) for S in (S1, S2))
    inner = np.vdot(z2, z1)
    assert projected_overlap(S1, S2, d) == pytest.approx(inner.real / len(ETA), abs=1e-6)
    explained = abs(inner) ** 2 / np.vdot(z2, z2).real / np.vdot(z1, z1).real
    assert R2(S1, S2, d) == pytest.approx(explained, abs=1e-5)


def test_overlap_with_features_on_half_of_the_rows():
    """A feature share c enters as c S for a block of rows anywhere in the image."""
    eta = 0.5 + 0.5 * ETA
    z1, z2 = (remove_polynomial(row_tone(S, eta), 2, eta) for S in (3.0, 4.2))
    explained = abs(np.vdot(z2, z1)) ** 2 / np.vdot(z2, z2).real / np.vdot(z1, z1).real
    assert R2(0.5 * 3.0, 0.5 * 4.2, 2) == pytest.approx(explained, abs=1e-5)


@pytest.mark.parametrize("x", [0.3, 0.44, 1.0, 1.7])
def test_amplitude_information_beside_a_rest_position(x):
    mean = quad(lambda t: np.cos(2 * np.pi * x * t), -0.5, 0.5)[0]
    assert rho_shift(x) == pytest.approx(1 - mean**2)


def test_half_of_the_amplitude_information_is_lost_at_the_quoted_offset():
    assert brentq(lambda x: rho_shift(x) - 0.5, 0.1, 0.9) == pytest.approx(0.44, abs=0.005)


@pytest.mark.parametrize("x", [0.2, 0.44, 1.0, 2.3])
def test_speed_inflation(x):
    """V(x) in the form printed in Eq. (11), and by elimination of the nuisance functions."""
    s = np.pi * x
    printed = 1 - 3 * (np.sin(s) - s * np.cos(s)) ** 2 / (s**2 * (s**2 - np.sin(s) ** 2))
    assert 1 / infl(x) == pytest.approx(printed)
    assert 12 * two_tone_information(x)[0] == pytest.approx(printed)

    tone = np.exp(1j * s * ETA)
    nuisance = np.stack([tone, np.ones_like(tone)], 1)
    derivative = ETA * tone
    residual = derivative - nuisance @ np.linalg.lstsq(nuisance, derivative, rcond=None)[0]
    share = np.mean(abs(residual) ** 2) / np.mean(ETA**2)
    assert 1 / infl(x) == pytest.approx(share, abs=1e-5)


def test_speed_bound_of_an_isolated_tone():
    """Inverse information of frequency, amplitude, and phase for uniform samples."""
    T, n = 0.8, 4000
    t = (np.arange(n) + 0.5) / n * T - T / 2
    tone = np.exp(2j * np.pi * 200 * t)
    columns = np.stack([tone, 1j * tone, 2j * np.pi * t * tone], 1)
    information = np.real(columns.conj().T @ columns)
    variance = np.linalg.inv(information)[2, 2]
    assert speed_variance_bound(n, T) == pytest.approx(variance, rel=1e-4)


def test_two_rotor_inflation_matches_the_information_matrix():
    x = 0.7
    t = ETA / 2
    # Second rotor with a pattern across features that overlaps the first by 0.6.
    patterns = np.array([[1.0, 0.0], [0.6, 0.8]])
    tones = [np.exp(2j * np.pi * offset * t) for offset in (-x / 2, x / 2)]
    nuisance = np.concatenate(
        [np.stack([np.kron(e, tone) for tone in tones], 1) for e in np.eye(2)], 1
    )
    nuisance = np.concatenate([nuisance, 1j * nuisance], 1)
    derivatives = np.stack(
        [np.kron(p, 2j * np.pi * t * tone) for p, tone in zip(patterns, tones)], 1
    )

    def as_real(A):
        return np.concatenate([A.real, A.imag])

    N, D = as_real(nuisance), as_real(derivatives)
    D = D - N @ np.linalg.lstsq(N, D, rcond=None)[0]
    variance = np.linalg.inv(D.T @ D)[0, 0]
    assert variance / speed_variance_bound(len(t), 1.0) == pytest.approx(infl(x, 0.6), rel=1e-3)


def test_estimator_share_at_the_quoted_frequencies():
    T_b = 10 / 120
    relative = estimator_share([220, 225, 230], 120, T_b) / estimator_share(200, 120, T_b)
    assert np.round(relative, 2) == pytest.approx([0.31, 0.18, 0.04])
    assert estimator_share(240 + np.linspace(-11, 11, 45), 120, T_b).max() < 0.05
    assert estimator_share(255, 120, T_b) == pytest.approx(0.13, abs=0.005)


def test_estimator_share_against_a_line_fit():
    """Difference of two frames, then removal of a line in time over the block."""
    f, F, T_b = 226.0, 120.0, 10 / 120
    t = ETA * T_b / 2
    alias = np.exp(2j * np.pi * (f - 240) * t)
    pair_gain = abs(np.exp(2j * np.pi * f / F) - 1) ** 2 / 4
    share = pair_gain * np.mean(abs(remove_polynomial(alias, 1, t / t[-1])) ** 2)
    assert estimator_share(f, F, T_b) == pytest.approx(share, abs=1e-5)


@pytest.mark.parametrize("F, low, high", [(60, 0.91, 1.10), (120, 0.84, 1.23)])
def test_readout_tolerance_at_320_hz(F, low, high):
    assert readout_tolerance(320, F) == pytest.approx((low, high), abs=0.005)


def test_readout_tolerance_is_the_nearest_slope_rule():
    f, F, T_r = 200.0, 120.0, 7.9e-3
    signed = f + np.arange(-8, 9) * F  # mirror aliases are the negative frequencies
    assumed = np.linspace(0.5, 1.8, 2601) * T_r
    selected = signed[abs(signed[:, None] * assumed - f * T_r).argmin(0)]
    allowed = assumed[selected == f] / T_r
    assert (allowed.min(), allowed.max()) == pytest.approx(readout_tolerance(f, F), abs=1e-3)


def test_overlap_rule_at_200_hz():
    """Range of T_a / T_r quoted for S = 1.58 when a quadratic is removed from every frame."""
    ratio = np.linspace(0.5, 1.6, 1101)
    signed = np.array([200, 80, 320, -160, -280, -400])
    energy = [R2(1.58, 1.58 * ratio * s / 200, 2) for s in signed]
    allowed = ratio[np.argmax(energy, axis=0) == 0]
    assert (allowed.min(), allowed.max()) == pytest.approx((0.74, 1.26), abs=0.01)


def test_speed_step_places_the_alias_at_the_requested_distance():
    f1, k, F, T_r, sigma, z = 200.0, 1, 120.0, 8e-3, 0.02, 2.0
    f2 = brentq(lambda f: f - f1 - resolving_speed_step(f1, f, k, F, T_r, sigma, z), 201, 400)
    slopes = np.array([f1, f2]) * T_r
    alias = np.array([f1 + k * F, f2 + k * F])
    alias = alias / np.linalg.norm(alias)
    distance = np.linalg.norm(slopes - alias * (alias @ slopes))
    assert distance / 2 / sigma == pytest.approx(z)


def test_mixture_weights_predict_a_one_tone_fit():
    rng = np.random.default_rng(0)
    u, v = rng.uniform(-0.8, 0.8, (2, 60))
    J = np.concatenate(image_jacobian(u, v))
    K = J.T @ J / 60
    f = np.array([-0.02, -0.01, 0.005, 0.03])  # Hz, relative to a common speed
    a = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    t = np.linspace(-0.5, 0.5, 401)
    motion = np.exp(2j * np.pi * np.outer(t, f)) @ a @ J.T

    def energy(g):
        response = np.exp(-2j * np.pi * g * t) @ motion
        return np.real(response @ J @ np.linalg.solve(J.T @ J, J.T @ response.conj()))

    best = minimize_scalar(lambda g: -energy(g), bounds=(-0.5, 0.5), method="bounded").x
    w = mixture_weights(a, K)
    assert w.sum() == pytest.approx(1)
    assert w @ f == pytest.approx(best, abs=1e-3)


def test_mixture_weights_default_is_the_identity():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    assert mixture_weights(a) == pytest.approx(mixture_weights(a, np.eye(2)))


@pytest.mark.parametrize("r, T", [(4.0, 0.7), (30.0, 0.5)])
def test_ramp_gain(r, T):
    phase = np.exp(1j * np.pi * r * (ETA * T / 2) ** 2)
    assert ramp_gain(r, T) == pytest.approx(abs(phase.mean()) ** 2, abs=1e-6)


def test_longest_useful_window():
    best = minimize_scalar(lambda T: -T * ramp_gain(1.0, T), bounds=(0.5, 3), method="bounded").x
    assert best == pytest.approx(1.45, abs=0.005)


@pytest.mark.parametrize("d", [-1, 0, 2])
def test_slope_information(d):
    S = 1.6
    tone = remove_polynomial(row_tone(S), d)
    derivative = remove_polynomial(1j * np.pi * ETA * row_tone(S), d)
    residual = derivative - tone * np.vdot(tone, derivative) / np.vdot(tone, tone)
    assert slope_information(S, d) == pytest.approx(np.mean(abs(residual) ** 2), rel=1e-4)


def test_alias_error_rate():
    """Simulated choice between two partly overlapping tones of unknown phase."""
    rng = np.random.default_rng(2)
    Lambda, r2, n = 20.0, 0.6, 200_000
    noise = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
    true = np.sqrt(Lambda) + noise[0]
    alias = np.sqrt(r2) * true + np.sqrt(1 - r2) * noise[1]
    rate = np.mean(abs(alias) > abs(true))
    assert alias_error_noncoherent(Lambda, r2) == pytest.approx(rate, abs=0.003)
    assert alias_error_coherent(500.0, 0.95) == pytest.approx(
        alias_error_noncoherent(500.0, 0.95), rel=0.1
    )


def test_clear_frequency_ranges():
    """Eq. (18) with a guard band of F / 8 gives the ranges quoted in the paper."""
    ranges = [((k + 1 / 8) * F, (k + 7 / 8) * F) for F, k in ((120, 2), (100, 3), (60, 5))]
    assert ranges == [(255, 345), (312.5, 387.5), (307.5, 352.5)]


def test_best_exposure():
    """Signal energy over photon noise peaks at f T_e = 0.37."""
    best = minimize_scalar(lambda y: -(np.sinc(y) ** 2) * y, bounds=(0.05, 0.9), method="bounded").x
    assert best == pytest.approx(0.371, abs=0.001)
