"""Check the alias overlap of Eq. (15) and the error rate that follows from it.

A tone is placed on 24 frames of a static scene at 60 frames/s. Free rest positions and a
polynomial in the row coordinate of every frame are removed, and the tone is refitted at an alias.

Written to ``v3.json``:

scalar
    One amplitude. Columns: polynomial degree (-1 for none), frequency (Hz), alias (Hz), mirror
    flag, readout share of the frame interval, R^2 from Eq. (15), R^2 by least squares, energy
    Lambda, error rate by simulation (20,000 trials), noncoherent formula, coherent formula.
    The figure of alias overlap in the paper uses columns 5 and 7.
axes3
    Three free axes on a wide field of view, degree 2. Columns: frame rate (Hz), readout (s),
    frequency (Hz), worst alias (Hz), its sign, R^2 of the worst axis, mean over axes, scalar
    Eq. (15), sinc^2; then worst and mean R^2 over direct aliases and over mirror aliases.
minreadout
    Smallest readout share for a 5% error against the next alias at 320 Hz and 60 frames/s.
    Columns: Lambda, exact without polynomial, exact with degree 2, approximation for a short
    readout.
"""

import numpy as np
from core import R2, alias_error_coherent, alias_error_noncoherent, chi
from numerics import (
    image_jacobian,
    parse_results_dir,
    print_table,
    projected_tone_basis,
    save_json,
)

FRAME_RATE = 60.0
N_FRAMES = 24
N_ROWS = 60
N_TRIALS = 20000


def projected_tone(f, T_r, eta, poly):
    """Cosine and sine responses after rest positions and frame polynomials are removed.

    Parameters
    ----------
    f : float
        Frequency, Hz.
    T_r : float
        Readout time, s.
    eta : ndarray, shape (N_ROWS,)
        Row coordinate in [-1, 1].
    poly : ndarray, shape (N_ROWS, d + 1)
        Orthonormal polynomial basis.

    Returns
    -------
    ndarray, shape (N_FRAMES * N_ROWS, 2)
    """
    t = np.arange(N_FRAMES) / FRAME_RATE
    tone = np.exp(2j * np.pi * f * t)[:, None] * np.exp(1j * np.pi * f * T_r * eta)
    A = np.stack([tone.real, -tone.imag], 0)
    A = A - A.mean(1, keepdims=True)
    A = A - (A @ poly) @ poly.T
    return A.reshape(2, -1).T


def alias_frequency(f, k, mirror):
    """Direct alias f + kF, or the mirror alias nearest to f that differs from it by over 1 Hz."""
    F = FRAME_RATE
    if not mirror:
        return f + k * F
    return round(2 * f / F) * F - f + (F if abs(round(2 * f / F) * F - 2 * f) < 1 else 0)


def scalar_overlap(rng):
    """Compare Eq. (15) with least squares and the error formulas with simulation."""
    rows = []
    for d in (-1, 2):
        for f, k, mirror in ((320.0, 1, 0), (320.0, 1, 1), (152.0, 1, 0), (320.0, 2, 0)):
            slopes = (1.5, 2.0, 2.8, 3.6, 4.35) if f > 200 else (0.8, 1.2, 1.6, 2.07)
            for S in slopes:
                T_r = S / f
                eta = (np.arange(N_ROWS) + 0.5) / 30 - 1
                alias = alias_frequency(f, k, mirror)
                if d >= 0:
                    poly = np.linalg.qr(np.stack([eta**i for i in range(d + 1)], 1))[0]
                else:
                    poly = np.zeros((N_ROWS, 0))
                A, B = projected_tone(f, T_r, eta, poly), projected_tone(alias, T_r, eta, poly)
                r2 = float(R2(f * T_r, alias * T_r * (-1 if mirror else 1), d))
                # Energy at which the coherent error rate is Q(1.5), so that errors can be counted.
                Lambda = 4 * 1.5**2 / (1 - r2)
                tone = A @ np.array([1.0, 0.0])
                tone *= np.sqrt(Lambda) / np.linalg.norm(tone)
                Qa, Qb = np.linalg.qr(A)[0], np.linalg.qr(B)[0]
                r2_fit = np.linalg.norm(Qb.T @ tone) ** 2 / Lambda
                # Noise outside the span of both candidates does not affect the choice.
                span = np.linalg.qr(np.concatenate([Qa, Qb], 1))[0]
                z = (span.T @ tone) + rng.standard_normal((N_TRIALS, span.shape[1]))
                energy_true = ((z @ (span.T @ Qa)) ** 2).sum(1)
                energy_alias = ((z @ (span.T @ Qb)) ** 2).sum(1)
                rows.append(
                    [
                        d,
                        f,
                        alias,
                        mirror,
                        FRAME_RATE * T_r,
                        r2,
                        r2_fit,
                        Lambda,
                        np.mean(energy_alias > energy_true),
                        float(alias_error_noncoherent(Lambda, r2)),
                        float(alias_error_coherent(Lambda, r2)),
                    ]
                )
    return rows


def three_axis_overlap(rng):
    """Largest overlap over all aliases from 60 to 700 Hz when three amplitudes are free."""
    half_height, half_width = 1440 / 1457, 1920 / 1457  # normalized image coordinates
    n_features = 300
    rows = []
    for F, T_r, f in (
        (60.0, 0.0136, 320.0),
        (50.0, 0.0136, 320.0),
        (120.0, 0.008, 320.0),
        (100.0, 0.008, 320.0),
        (60.0, 0.004, 320.0),
        (60.0, 0.012, 146.0),
        (60.0, 0.008, 146.0),
    ):
        eta, xi = rng.uniform(-1, 1, n_features), rng.uniform(-1, 1, n_features)
        jacobians = image_jacobian(xi * half_width, eta * half_height)
        H0 = projected_tone_basis(eta, xi, f * T_r, 2, jacobians)
        aliases = []
        for m in range(1, 14):
            for alias, sign in ((f + m * F, 1), (f - m * F, 1), (m * F - f, -1)):
                if not 60 <= alias <= 700 or abs(alias - f) < 1:
                    continue
                H1 = projected_tone_basis(eta, xi, sign * alias * T_r, 2, jacobians)
                Q = np.linalg.qr(H1)[0]
                QH = Q.conj().T @ H0
                C = np.linalg.cholesky(H0.conj().T @ H0)
                half = np.linalg.solve(C, (QH.conj().T @ QH))
                shares, _ = np.linalg.eigh(np.linalg.solve(C, half.conj().T))
                aliases.append(
                    [
                        alias,
                        sign,
                        shares[-1],
                        shares.mean(),
                        float(R2(f * T_r, sign * alias * T_r, 2)),
                        float(np.sinc((f - sign * alias) * T_r) ** 2),
                    ]
                )
        aliases = np.array(aliases)
        worst = aliases[aliases[:, 2].argmax()]
        direct = aliases[aliases[:, 1] > 0]
        mirrors = aliases[aliases[:, 1] < 0]
        rows.append(
            [
                F,
                T_r,
                f,
                *worst,
                direct[:, 2].max(),
                direct[:, 3].max(),
                mirrors[:, 2].max(),
                mirrors[:, 3].max(),
            ]
        )
    return rows


def minimum_readout():
    """Smallest readout share that holds the error against the next alias at 5%."""
    shares = np.linspace(0.005, 1, 4000)
    z = 1.645
    rows = []
    for Lambda in (30, 50, 100, 300, 1000, 3000):
        exact = []
        for d in (-1, 2):
            S = 320 * shares / 60
            enough = Lambda * chi(S, d) * (1 - R2(S, S + shares, d)) >= 4 * z * z
            i = len(shares) - np.argmax(~enough[::-1]) if (~enough).any() else 0
            exact.append(shares[i] if i < len(shares) else np.nan)
        rows.append([Lambda, *exact, 2 * np.sqrt(3) * z / np.pi / np.sqrt(Lambda)])
    return rows


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    rng = np.random.default_rng(3)
    result = dict(scalar=scalar_overlap(rng), axes3=three_axis_overlap(rng))
    result["minreadout"] = minimum_readout()
    print_table(
        "scalar: d f alias mirror share | R2 formula, fit | Lambda | P simulated, noncoherent, "
        "coherent",
        result["scalar"],
    )
    print_table(
        "three axes: F Tr f | alias sign, R2 worst axis, mean axis, scalar, sinc^2 | direct "
        "worst, mean | mirror worst, mean",
        result["axes3"],
    )
    print_table(
        "minimum readout share: Lambda | exact d=-1, d=2 | approximation", result["minreadout"]
    )
    save_json(out_dir / "v3.json", result)


if __name__ == "__main__":
    main()
