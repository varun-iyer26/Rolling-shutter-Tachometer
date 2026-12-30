"""Check the exposure limit of Eq. (18) and the speed difference of two close rotors.

Written to ``exposure_separation.json``:

sep
    Speed difference of two equal rotors from a joint fit, 400 trials per row. Columns: cosine of
    their phase difference (+1 or -1), spacing times window, Lambda, simulated standard deviation
    (Hz), bound (Hz), bound for small spacing (Hz).
shot
    Displacement of a brightness pattern measured with Poisson noise. Columns: f T_e, measured
    signal-to-noise ratio, sinc^2(f T_e) T_e; the last two are divided by their maxima. The
    maximum lies at f T_e = 0.37.
"""

import numpy as np
from check_rotor_mixture import (
    N_SAMPLES,
    WINDOW,
    fit_tones,
    phasors,
    remove_rest_positions,
)
from core import two_tone_information
from numerics import parse_results_dir, print_table, save_json


def separation_table(rng):
    """Standard deviation of the difference of two close speeds."""
    rows = []
    for phi in (0.0, np.pi):
        for x in (0.2, 0.35, 0.5):
            s = np.pi * x
            c = np.cos(phi)
            q_own, q_cross = two_tone_information(x)
            Lambda = 3000 / x**2 if c > 0 else 3000 / x**4
            scale = (2 * np.pi * WINDOW) ** 2 * Lambda
            f1, f2 = 320 - x / 2, 320 + x / 2
            E = phasors([f1, f2])
            tones = np.real(E[:, :1] * np.array([1.0, 0]) + E[:, 1:] * np.array([c, 0.0]))
            sigma = np.sqrt(N_SAMPLES / 2 / Lambda)
            differences = []
            for _ in range(400):
                z = remove_rest_positions(tones + sigma * rng.standard_normal(tones.shape))
                f = fit_tones(z, (f1, f2))[0]
                differences.append(f[1] - f[0])
            if c > 0:
                small_spacing = np.sqrt(180 / scale) / s
            else:
                small_spacing = np.sqrt(25200 / scale) / s**2
            rows.append(
                [
                    c,
                    x,
                    Lambda,
                    np.std(differences),
                    float(np.sqrt(2 / (scale * (q_own - c * q_cross)))),
                    float(small_spacing),
                ]
            )
    return rows


def exposure_table(rng):
    """Signal-to-noise ratio of a tracked pattern against exposure, photon noise only."""
    f = 320.0  # Hz
    amplitude = 0.5  # px
    X = np.arange(200.0)

    def brightness(position):
        """Photons per pixel per millisecond of exposure."""
        return 200 + 100 * np.sin(position / 2.0)

    rows = []
    for exposure in np.array([0.3, 0.6, 0.9, 1.16, 1.4, 1.8, 2.3]) * 1e-3:
        # Golden-ratio steps spread 4000 frames evenly over the vibration phase.
        phase = 2 * np.pi * np.arange(4000) * 0.381966
        shift = amplitude * np.sinc(f * exposure) * np.cos(phase)
        photons = brightness(X[None] - shift[:, None]) * exposure / 1e-3
        image = rng.poisson(photons) / (exposure / 1e-3)
        gradient = -50 * np.cos(X / 2.0)
        measured = ((image - brightness(X)) @ gradient) / (gradient @ gradient)
        fitted = 2 * np.mean(measured * np.cos(phase))
        noise = np.var(measured - fitted * np.cos(phase))
        rows.append(
            [
                f * exposure,
                fitted * fitted / 2 / noise,
                np.sinc(f * exposure) ** 2 * exposure * 1e3,
            ]
        )
    rows = np.array(rows)
    rows[:, 1] /= rows[:, 1].max()
    rows[:, 2] /= rows[:, 2].max()
    return rows.tolist()


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    rng = np.random.default_rng(12)
    result = {"sep": separation_table(rng), "shot": exposure_table(rng)}
    print_table("cosine x Lambda | sd simulated, bound, small spacing (Hz)", result["sep"])
    print_table("f T_e | SNR measured, formula (each over its maximum)", result["shot"], "%.3f")
    save_json(out_dir / "exposure_separation.json", result)


if __name__ == "__main__":
    main()
