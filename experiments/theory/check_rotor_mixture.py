"""Check Eq. (17) and the resolution of several rotors on simulated tracks.

The tracks have 120 frames at 120 frames/s, 12 rows, an 8 ms readout, two image axes, and white
noise. Free rest positions are removed. Written to ``rotor_mixture.json``:

joint_two
    Two rotors fitted jointly, 600 trials per row. Columns: |a1^H a2| for unit amplitudes, phase
    (rad), spacing times window, Lambda, simulated standard deviation (Hz), bound from
    ``core.infl`` (Hz), variance ratio.
one_on_two
    One tone fitted to two rotors without noise, over 16 beat phases. The reported speed is
    expressed as w = (f_hat - f1) / (f2 - f1). Columns: amplitude ratio r, |a1^H a2| for unit
    amplitudes, spacing times window, rms of w minus Eq. (17), minimum and maximum of w, minimum
    and maximum of Eq. (17), mean of w and its closed form, median of w, energy-weighted mean of
    w, r^2 / (1 + r^2).
four
    Four rotors fitted jointly. Columns: spacing times window, variance over bound, median and
    maximum inflation of the standard deviation.
four_unres
    One tone fitted to four rotors within 0.4 / T, 60 random cases: rms and median deviation from
    Eq. (17) (Hz), median deviation from the power-weighted mean (Hz), and the share of reports
    outside the range of the four speeds.
"""

import numpy as np
from core import infl, mixture_weights, speed_variance_bound
from numerics import parabola_offset, parse_results_dir, print_table, save_json

FRAME_RATE = 120.0  # frames/s
READOUT = 0.008  # s
WINDOW = 1.0  # s
N_FRAMES = 120
N_ROWS = 12

_frame_times = (np.arange(N_FRAMES) - (N_FRAMES - 1) / 2)[:, None] / FRAME_RATE
_row_times = READOUT * (np.arange(N_ROWS) + 0.5 - N_ROWS / 2) / N_ROWS
TIMES = (_frame_times + _row_times).ravel()  # s, from the window center
N_SAMPLES = len(TIMES)


def remove_rest_positions(X):
    """Subtract the mean over frames for every row; the first axis of X is (frame, row)."""
    X = X.reshape(N_FRAMES, N_ROWS, -1)
    return (X - X.mean(0)).reshape(N_SAMPLES, -1)


def phasors(frequencies):
    """Unit phasors of the given frequencies (Hz), shape (N_SAMPLES, n_tones)."""
    return np.exp(2j * np.pi * TIMES[:, None] * np.asarray(frequencies))


def tone_columns(frequencies):
    """Cosine and sine columns of the given frequencies (Hz)."""
    E = phasors(frequencies)
    return np.concatenate([E.real, -E.imag], 1)


def fit_tones(z, start, iterations=12):
    """Joint least-squares fit of several tones by variable projection and Gauss-Newton steps.

    Parameters
    ----------
    z : ndarray, shape (N_SAMPLES, 2)
        Tracks of two image axes with rest positions removed.
    start : sequence of float
        Initial frequencies, Hz.
    iterations : int
        Maximum number of steps.

    Returns
    -------
    f : ndarray, shape (n_tones,)
        Frequencies, Hz.
    a : ndarray, shape (n_tones, 2)
        Complex amplitudes at the last linearization point.
    """
    f = np.array(start, float)
    K = len(f)
    for _ in range(iterations):
        A = remove_rest_positions(tone_columns(f))
        c = np.linalg.lstsq(A, z, rcond=None)[0]
        E = phasors(f)
        a = c[:K] + 1j * c[K:]
        D = np.stack(
            [
                remove_rest_positions(
                    np.real(2j * np.pi * TIMES * E[:, k])[:, None] * a[k].real
                    - np.imag(2j * np.pi * TIMES * E[:, k])[:, None] * a[k].imag
                )
                for k in range(K)
            ],
            -1,
        )
        residual = z - A @ c
        Q = np.linalg.qr(A)[0]
        projected = np.stack([D[:, j] - Q @ (Q.T @ D[:, j]) for j in range(2)], 1)
        step = np.linalg.lstsq(projected.reshape(-1, K), residual.ravel(), rcond=None)[0]
        f = f + np.clip(step, -0.3, 0.3)
        if abs(step).max() < 1e-7:
            break
    return f, a


def search_one_tone(z, frequencies):
    """Frequency of the single tone that explains most of z, refined by a parabola (Hz)."""
    energy = []
    for f in frequencies:
        Q = np.linalg.qr(remove_rest_positions(tone_columns([f])))[0]
        energy.append(((Q.T @ z) ** 2).sum())
    energy = np.array(energy)
    i = energy.argmax()
    i = min(max(i, 1), len(frequencies) - 2)
    step = frequencies[1] - frequencies[0]
    return frequencies[i] + parabola_offset(step, *energy[i - 1 : i + 2])


def joint_fit_of_two(rng):
    """Variance of the joint estimator of two rotors against the bound."""
    rows = []
    for q, phi in ((1.0, 0.0), (1.0, np.pi / 2), (1.0, np.pi / 4), (0.0, 0.0), (0.6, 0.0)):
        for x in (0.35, 0.5, 0.75, 1.0, 1.5, 3.0):
            f1, f2 = 320.0 - x / 2, 320.0 + x / 2
            a1 = np.array([1.0, 0])
            a2 = np.exp(1j * phi) * np.array([q, np.sqrt(1 - q * q)])
            c = q * np.cos(phi)
            # More energy at small spacing keeps the estimator in its linear range.
            Lambda = 2500.0 * max(1, (1 / x) ** 4 if q else (1 / x) ** 2)
            sigma = np.sqrt(N_SAMPLES / 2 / Lambda)
            E = phasors([f1, f2])
            tones = np.real(E[:, :1] * a1 + E[:, 1:] * a2)
            estimates = []
            for _ in range(600):
                z = remove_rest_positions(tones + sigma * rng.standard_normal(tones.shape))
                estimates.append(fit_tones(z, (f1, f2))[0])
            estimates = np.array(estimates)
            variance = estimates.var(0, ddof=1).mean()
            bound = speed_variance_bound(Lambda, WINDOW) * infl(x, c)
            rows.append([q, phi, x, Lambda, np.sqrt(variance), np.sqrt(bound), variance / bound])
    return rows


def one_tone_on_two():
    """Speed reported by a one-tone search when two rotors are present, without noise."""
    rows = []
    for r, q in ((0.5, 1.0), (0.8, 1.0), (0.5, 0.0), (0.8, 0.0), (0.8, 0.5)):
        for x in (0.1, 0.3, 0.5, 0.8, 1.5, 3.0):
            w = []
            energy = []
            phases = np.arange(16) * 2 * np.pi / 16 + 0.1
            for phase in phases:
                a1 = np.array([1.0, 0])
                a2 = r * np.exp(1j * phase) * np.array([q, np.sqrt(1 - q * q)])
                E = phasors([320.0, 320.0 + x])
                z = remove_rest_positions(np.real(E[:, :1] * a1 + E[:, 1:] * a2))
                margin = 2.5 * max(1, x * 0.5)
                grid = np.arange(320 - margin, 320 + x + margin, 0.05)
                w.append((search_one_tone(z, grid) - 320.0) / x)
                energy.append((abs(a1 + a2) ** 2).sum())
            w = np.array(w)
            energy = np.array(energy)
            cross = r * np.exp(1j * phases) * q
            predicted = (r * r + cross.real) / (1 + r * r + 2 * cross.real)
            mean = 0.5 - (1 - r * r) / 2 / np.sqrt((1 + r * r) ** 2 - 4 * q * q * r * r)
            rows.append(
                [
                    r,
                    q,
                    x,
                    np.sqrt(np.mean((w - predicted) ** 2)),
                    w.min(),
                    w.max(),
                    predicted.min(),
                    predicted.max(),
                    w.mean(),
                    mean,
                    np.median(w),
                    np.average(w, weights=energy),
                    r * r / (1 + r * r),
                ]
            )
    return rows


def joint_fit_of_four(rng):
    """Variance of the joint estimator of four rotors against the general information matrix."""
    rows = []
    for spacing in (0.8, 1.5, 3.0):
        ratios = []
        inflation = []
        for _ in range(10):
            f = 320 + spacing * (np.arange(4) - 1.5) + rng.uniform(-0.15, 0.15, 4) * spacing
            a = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            a *= rng.uniform(0.6, 1.0, (4, 1))
            E = phasors(f)
            tones = remove_rest_positions(np.real(E @ a))
            Q = np.linalg.qr(remove_rest_positions(tone_columns(f)))[0]
            D = np.stack(
                [
                    remove_rest_positions(np.real((2j * np.pi * TIMES * E[:, k])[:, None] * a[k]))
                    for k in range(4)
                ],
                -1,
            )
            projected = np.stack([D[:, j] - Q @ (Q.T @ D[:, j]) for j in range(2)], 1)
            projected = projected.reshape(-1, 4)
            covariance = np.linalg.inv(projected.T @ projected)
            sigma = 0.02 * spacing / np.sqrt(np.diag(covariance).max())
            estimates = []
            for _ in range(25):
                noise = remove_rest_positions(sigma * rng.standard_normal(tones.shape))
                estimates.append(fit_tones(tones + noise, f)[0])
            estimates = np.array(estimates)
            bound = sigma**2 * np.diag(covariance)
            ratios.append((estimates.var(0, ddof=1) / bound).mean())
            Lambda = (abs(a) ** 2).sum(1) * N_SAMPLES / 2 / sigma**2
            isolated = speed_variance_bound(Lambda, WINDOW)
            inflation.append(np.sqrt((bound / isolated)).max())
        rows.append(
            [
                spacing,
                float(np.mean(ratios)),
                float(np.median(inflation)),
                float(np.max(inflation)),
            ]
        )
    return rows


def one_tone_on_four(rng):
    """Deviation of a one-tone search from Eq. (17) for four unresolved rotors."""
    rows = []
    for _ in range(60):
        f = 320 + np.sort(rng.uniform(-0.2, 0.2, 4))
        a = (rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))) / np.sqrt(2)
        w = mixture_weights(a)
        z = remove_rest_positions(np.real(phasors(f) @ a))
        report = search_one_tone(z, np.arange(316, 324, 0.05))
        power = (abs(a) ** 2).sum(1)
        rows.append(
            [report - w @ f, report - power @ f / power.sum(), report < f[0] or report > f[-1]]
        )
    rows = np.array(rows, float)
    return dict(
        rms_vs_law=float(np.sqrt((rows[:, 0] ** 2).mean())),
        med_abs_vs_law=float(np.median(abs(rows[:, 0]))),
        med_abs_vs_powermean=float(np.median(abs(rows[:, 1]))),
        share_outside_range=float(rows[:, 2].mean()),
    )


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    rng = np.random.default_rng(4)
    result = {}
    result["joint_two"] = joint_fit_of_two(rng)
    print_table(
        "two rotors: overlap phase x Lambda | sd simulated, bound | variance ratio",
        result["joint_two"],
    )
    result["one_on_two"] = one_tone_on_two()
    print_table(
        "one tone on two: r overlap x | rms(w - Eq. 17) | w min max | Eq. 17 min max | mean w, "
        "closed form | median | energy-weighted, r^2/(1+r^2)",
        result["one_on_two"],
        "%.3g",
    )
    result["four"] = joint_fit_of_four(rng)
    print_table(
        "four rotors: spacing | variance/bound | sd inflation median, max", result["four"], "%.3f"
    )
    result["four_unres"] = one_tone_on_four(rng)
    print(result["four_unres"])
    save_json(out_dir / "rotor_mixture.json", result)


if __name__ == "__main__":
    main()
