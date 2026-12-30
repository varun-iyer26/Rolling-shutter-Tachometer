"""Check Proposition 1, the readout tolerance, and the speed-change condition (Eqs. 13, 14, 16).

Written to ``joint_ambiguity.json``:

a_degeneracy_max_dev
    Largest difference between the phasors of a tone and of its aliases, Eq. (13), for tracks
    that move at random over the rows.
a_jitter_R2
    Overlap of two aliases when the frame times jitter by 0.2 ms rms, simulated and
    exp(-(2 pi F sigma)^2). Proposition 1 requires a constant frame interval.
b_slope
    Slope S of a tone, 3000 trials per row. Columns: S, polynomial degree, Lambda, simulated
    standard deviation, 1 / sqrt(Lambda * information), information relative to no polynomial,
    bias.
c_interval
    Assumed readout times that select the true speed. Columns: frequency (Hz), frame rate (Hz),
    true readout (ms), degree, lower and upper limit from Eq. (15) (ms), lower and upper limit
    from Eq. (14) (ms; NaN if the lower alias is outside the search).
d_step
    Two speeds measured, 200,000 trials. Columns: first speed (Hz), speed change (Hz), frame
    rate (Hz), readout (s), slope error, simulated share of wrong aliases, sum of Q(z) over the
    two nearest aliases with z from Eq. (16).
"""

import numpy as np
from core import R2, chi, readout_tolerance, slope_information
from numerics import parabola_offset, parse_results_dir, print_table, save_json
from scipy.stats import norm


def degeneracy(rng):
    """Deviation from Proposition 1 with a constant frame interval and with frame-time jitter."""
    F = 120.0
    T_r = 0.0075
    f = 200.0
    M, N = 240, 150  # frames, tracks
    eta = rng.uniform(-1, 1, N) + np.cumsum(rng.normal(0, 0.03, (M, N)), 0)
    n = np.arange(M)[:, None]

    def phase(f, T_r):
        return 2 * np.pi * f * (n / F + (eta + 1) / 2 * T_r)

    tone = np.exp(1j * phase(f, T_r))
    deviations = []
    for k in (-1, 1, 2):
        alias = f + k * F
        deviations.append(np.abs(tone - np.exp(1j * phase(alias, T_r * f / alias))).max())
    for k in (2, 3, 4, 5):
        alias = k * F - f
        mirrored = np.conj(np.exp(1j * phase(alias, -T_r * f / alias)))
        deviations.append(np.abs(tone - mirrored).max())

    jitter = rng.normal(0, 2e-4, (M, 1))
    alias = f + F
    jittered = np.exp(2j * np.pi * f * (n / F + jitter + (eta + 1) / 2 * T_r))
    jittered_alias = np.exp(2j * np.pi * alias * (n / F + jitter + (eta + 1) / 2 * T_r * f / alias))
    overlap = abs(np.vdot(jittered, jittered_alias) / jittered.size) ** 2
    return float(max(deviations)), [overlap, float(np.exp(-((2 * np.pi * F * 2e-4) ** 2)))]


def slope_table(rng):
    """Scatter of the fitted slope against ``core.slope_information``."""
    n_rows, n_trials, step = 400, 3000, 0.005
    rows = []
    for S, d in ((1.6, -1), (1.6, 2), (4.35, 2), (2.5, 2), (0.8, 2), (4.35, 0)):
        eta = (np.arange(n_rows) + 0.5) / 200 - 1
        poly = np.stack([eta**i for i in range(d + 1)], 1) if d >= 0 else np.zeros((n_rows, 0))
        Q = np.linalg.qr(poly)[0]
        Lambda = 4000 / min(1, float(slope_information(S, d)))
        sigma = np.sqrt(n_rows / Lambda)  # per real component
        tone = np.exp(1j * np.pi * S * eta)
        tone = tone - Q @ (Q.T @ tone)
        grid = S + np.arange(-60, 61) * step
        templates = np.exp(1j * np.pi * np.outer(eta, grid))
        templates = templates - Q @ (Q.T @ templates)
        norms = (abs(templates) ** 2).sum(0)
        noise = rng.normal(size=(n_trials, n_rows)) + 1j * rng.normal(size=(n_trials, n_rows))
        noise = noise * sigma
        noise = noise - (noise @ Q) @ Q.T
        energy = abs((tone + noise) @ templates.conj()) ** 2 / norms
        i = energy.argmax(1).clip(1, 119)
        trial = np.arange(n_trials)
        slopes = grid[i] + parabola_offset(
            step, energy[trial, i - 1], energy[trial, i], energy[trial, i + 1]
        )
        information = slope_information(S, d)
        rows.append(
            [
                S,
                d,
                Lambda,
                slopes.std(),
                float(1 / np.sqrt(Lambda * information)),
                float(information / (np.pi**2 / 3)),
                slopes.mean() - S,
            ]
        )
    return rows


def tolerance_table():
    """Interval of assumed readout times around the true one that selects the true speed."""
    rows = []
    for f, F, T_r in (
        (200, 120, 0.0075),
        (200, 120, 0.008),
        (320, 120, 0.008),
        (320, 120, 0.005),
        (320, 100, 0.008),
        (320, 60, 0.0136),
        (320, 50, 0.0136),
        (146, 60, 0.012),
    ):
        for d in (-1, 2):
            assumed = np.arange(0.3, 2.2, 0.002) * T_r
            candidates = [(f + k * F, 1) for k in range(-6, 6) if 60 <= f + k * F <= 700]
            candidates += [(m * F - f, -1) for m in range(1, 12) if 60 <= m * F - f <= 700]
            energy = np.array(
                [
                    chi(f * T_r, d) * R2(f * T_r, sign * alias * assumed, d)
                    for alias, sign in candidates
                ]
            )
            correct = np.array([abs(candidates[i][0] - f) < 1e-6 for i in energy.argmax(0)])
            low = high = np.argmin(abs(assumed - T_r))
            while low > 0 and correct[low - 1]:
                low -= 1
            while high < len(assumed) - 1 and correct[high + 1]:
                high += 1
            ratio_low, ratio_high = readout_tolerance(f, F)
            rows.append(
                [
                    f,
                    F,
                    T_r * 1e3,
                    d,
                    assumed[low] * 1e3,
                    assumed[high] * 1e3,
                    T_r * 1e3 * ratio_low,
                    T_r * 1e3 * ratio_high if f - F >= 60 else np.nan,
                ]
            )
    return rows


def speed_step_table(rng):
    """Share of wrong aliases when the slope is measured at two speeds."""
    rows = []
    for f1, change, F, T_r, sigma_S in (
        (200, 10, 120, 0.008, 0.01),
        (200, 30, 120, 0.008, 0.036),
        (200, 60, 120, 0.008, 0.036),
        (320, 20, 60, 0.0136, 0.01),
        (320, 40, 60, 0.0136, 0.02),
        (320, 80, 60, 0.0136, 0.03),
    ):
        f = np.array([f1, f1 + change], float)
        slopes = f * T_r + sigma_S * rng.normal(size=(200000, 2))
        aliases = np.array([f + k * F for k in range(-6, 8) if f1 + k * F >= 60])
        aliases = aliases[aliases.max(1) <= 900]
        # The best readout time is free, so each alias is a direction in the plane of two slopes.
        directions = aliases / np.linalg.norm(aliases, axis=1, keepdims=True)
        projection = slopes @ directions.T
        correct = np.abs(aliases[projection.argmax(1), 0] - f1) < 1
        # Distance of the true pair of slopes from the line of each alias, in cycles.
        distances = [
            T_r * abs(a[0] - f1) * change / np.hypot(*a) for a in aliases if abs(a[0] - f1) > 1
        ]
        predicted = sum(norm.sf(x / 2 / sigma_S) for x in sorted(distances)[:2])
        rows.append([f1, change, F, T_r, sigma_S, 1 - correct.mean(), predicted])
    return rows


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    rng = np.random.default_rng(7)
    result = {}
    result["a_degeneracy_max_dev"], result["a_jitter_R2"] = degeneracy(rng)
    result["b_slope"] = slope_table(rng)
    result["c_interval"] = tolerance_table()
    result["d_step"] = speed_step_table(rng)

    print("largest difference between alias phasors:", result["a_degeneracy_max_dev"])
    print("overlap with 0.2 ms frame-time jitter:", result["a_jitter_R2"])
    print_table(
        "slope: S d Lambda | sd simulated, formula | information share | bias", result["b_slope"]
    )
    print_table("readout interval (ms): f F Tr d | Eq. (15) | Eq. (14)", result["c_interval"])
    print_table(
        "speed change: f1 change F Tr sigma_S | wrong alias simulated, predicted",
        result["d_step"],
    )
    save_json(out_dir / "joint_ambiguity.json", result)


if __name__ == "__main__":
    main()
