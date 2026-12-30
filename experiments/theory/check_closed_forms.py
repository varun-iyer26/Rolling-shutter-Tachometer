"""Check the closed forms of Eqs. (8), (11), and (15) against direct least squares and dense sums.

Five checks are written to ``closed_forms.json``:

a. Energy of a three-axis tone on a static scene after free rest positions and per-frame
   polynomials are removed, by a full least-squares fit and by the separable expression that
   multiplies a frame factor by a row factor. The derivation of Eq. (9) relies on this
   separation.
b. Information of one moving track: its two eigenvalues are (rho -+ |kappa|) / 2, so their sum is
   the share rho used with Eq. (10).
c. Eq. (8) and the numerator of Eq. (15) against 20,000 rows.
d. Correctly whitened frame-pair displacements carry the same information as positions with a
   free rest position.
e. 1/V(x) of Eq. (11) against discrete sums over frames and rows. Rows of
   ``e_x_numeric_closed`` are x, numerical inflation, V(x).
"""

import numpy as np
from core import chi, infl, projected_overlap, speed_variance_bound
from numerics import image_jacobian, parse_results_dir, projected_tone_basis, save_json


def static_scene_error(rng):
    """Largest relative error of the separable tone energy over 40 random static scenes."""
    errors = []
    for _ in range(40):
        N, M = rng.integers(40, 80), rng.integers(8, 16)  # features, frames
        F = rng.choice([30, 50, 60, 120])
        T_r = rng.uniform(0.2, 0.95) / F
        # Two in five frequencies are placed within 1 Hz of a multiple of the frame rate.
        if rng.random() < 0.6:
            f = rng.uniform(80, 400)
        else:
            f = F * rng.integers(2, 7) + rng.uniform(-1, 1)
        half_height, half_width = 0.7, 1.1
        eta, xi = rng.uniform(-1, 1, N), rng.uniform(-1, 1, N)
        jacobians = image_jacobian(xi * half_width, eta * half_height)
        d = rng.integers(0, 3)
        a = rng.normal(size=3) + 1j * rng.normal(size=3)
        frame_tone = np.exp(2j * np.pi * f * (np.arange(M) / F))

        poly = np.stack([xi**i * eta**j for i in range(d + 1) for j in range(d + 1 - i)], -1)
        rest_positions = np.kron(np.ones((M, 1)), np.eye(N))
        frame_polynomials = np.kron(np.eye(M), poly)
        nuisance = np.concatenate([rest_positions, frame_polynomials], 1)
        left, singular, _ = np.linalg.svd(nuisance, full_matrices=False)
        nuisance = left[:, singular > 1e-9 * singular[0]]
        energy = 0
        for J in jacobians:
            tone = np.real(np.kron(frame_tone, np.exp(1j * np.pi * f * T_r * eta) * (J @ a)))
            tone = tone - nuisance @ (nuisance.T @ tone)
            energy += tone @ tone

        H = projected_tone_basis(eta, xi, f * T_r, d, jacobians)
        K = H.conj().T @ H
        L = H.T @ H
        mean1 = frame_tone.mean()
        mean2 = (frame_tone**2).mean()
        rho = 1 - abs(mean1) ** 2
        kappa = mean2 - mean1**2
        separable = M / 2 * np.real(rho * a.conj() @ K @ a + kappa * (a @ L @ a))
        errors.append(abs(energy - separable) / energy)
    return max(errors)


def track_information_error(rng):
    """Largest error of the closed-form eigenvalues over 200 random phase histories."""
    errors = []
    for _ in range(200):
        M = rng.integers(3, 60)
        start = rng.uniform(0, 6.3)
        steps = rng.normal(rng.uniform(-3, 3), rng.uniform(0.01, 2), M)
        phase = start + np.cumsum(steps)
        G = np.stack([np.cos(phase), -np.sin(phase)], 1)
        G = G - G.mean(0)
        information = G.T @ G / M
        mean1 = np.exp(1j * phase).mean()
        mean2 = np.exp(2j * phase).mean()
        rho, kappa = 1 - abs(mean1) ** 2, abs(mean2 - mean1**2)
        eigenvalues = np.linalg.eigvalsh(information)
        errors.append(
            max(
                abs(eigenvalues[0] - (rho - kappa) / 2),
                abs(eigenvalues[1] - (rho + kappa) / 2),
            )
        )
    return max(errors)


def polynomial_removal_errors(rng):
    """Largest errors of Eq. (8) and of the overlap in Eq. (15) against 20,000 rows."""
    eta = (np.arange(20000) + 0.5) / 10000 - 1
    chi_errors = []
    overlap_errors = []
    for d in (0, 1, 2, 3):
        legendre = np.stack(
            [
                np.polynomial.legendre.legval(eta, np.eye(d + 1)[l]) * np.sqrt(2 * l + 1)
                for l in range(d + 1)
            ],
            1,
        ) / np.sqrt(len(eta))
        for _ in range(20):
            S1, S2 = rng.uniform(0.1, 6, 2) * rng.choice([-1, 1], 2)
            tones = [np.exp(1j * np.pi * S * eta) / np.sqrt(len(eta)) for S in (S1, S2)]
            z1, z2 = [z - legendre @ (legendre.T @ z) for z in tones]
            chi_errors.append(abs(np.vdot(z1, z1).real - chi(abs(S1), d)))
            overlap_errors.append(abs(np.vdot(z1, z2) - projected_overlap(S1, S2, d)))
    return max(chi_errors), max(overlap_errors)


def pair_difference_error(rng):
    """Largest difference between whitened pair information and position information."""
    M = 12
    phase = rng.uniform(0, 6, M)
    G = np.stack([np.cos(phase), np.sin(phase), np.arange(M) * np.cos(phase)], 1)
    difference = np.diff(np.eye(M), axis=0)
    A = difference @ G
    from_pairs = A.T @ np.linalg.solve(difference @ difference.T, A)
    centered = G - G.mean(0)
    return float(abs(from_pairs - centered.T @ centered).max())


def speed_inflation_table():
    """Variance inflation near 300 Hz = 5 F from discrete sums, beside V(x) of Eq. (11)."""
    rows = []
    for x in (0.2, 0.5, 1, 2):
        M = 60
        F = 60
        f = 300 + x * F / M
        t = (np.arange(M) - (M - 1) / 2) / F
        eta = np.linspace(-1, 1, 200)
        tone = np.exp(2j * np.pi * f * t)[:, None] * np.exp(1j * np.pi * 4.3 * eta)
        columns = [tone.real, -tone.imag, np.real(2j * np.pi * t[:, None] * tone)]
        columns = [c - c.mean(0) for c in columns]
        information = np.array([[np.sum(p * q) for q in columns] for p in columns])
        variance = np.linalg.inv(information)[2, 2]
        Lambda = M * 200 / 2
        rows.append([x, variance / speed_variance_bound(Lambda, 1.0), float(infl(x))])
    return rows


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    rng = np.random.default_rng(1)
    result = {}
    result["a_static_kron_max_rel_err"] = static_scene_error(rng)
    result["b_track_eig_max_abs_err"] = track_information_error(rng)
    result["c_chi_max_abs_err"], result["c_overlap_max_abs_err"] = polynomial_removal_errors(rng)
    result["d_pair_vs_position_max_abs_err"] = pair_difference_error(rng)
    result["e_x_numeric_closed"] = speed_inflation_table()
    for key, value in result.items():
        print(key, value)
    save_json(out_dir / "closed_forms.json", result)


if __name__ == "__main__":
    main()
