"""Check the coherent gain under a speed ramp and the longest useful window (Sec. III.D).

A single complex tone is sampled at 480 Hz. Written to ``speed_ramp.json``:

gain
    Columns: r T^2, gain from the sampled signal, gain from ``core.ramp_gain``, second-order
    approximation.
Topt_sqrt_r, G_at_opt, T_half
    Window of largest coherent energy times sqrt(|r|), the gain there, and the window at which
    the gain is one half, times sqrt(|r|).
ramp_detect
    Ramp of 4 Hz/s with Lambda = 60 per second of window, 1500 trials. Columns: window (s),
    simulated energy statistic minus 2, Lambda times gain, mean error (Hz), standard deviation
    of the speed (Hz), bound for a constant tone with the reduced energy (Hz).
"""

import numpy as np
from core import ramp_gain, speed_variance_bound
from numerics import parabola_offset, parse_results_dir, print_table, save_json
from scipy.optimize import brentq, minimize_scalar

SAMPLE_RATE = 480.0  # Hz


def centered_times(T):
    """Sample times of a window of length T (s), measured from its center."""
    n = int(SAMPLE_RATE * T)
    return (np.arange(n) - (n - 1) / 2) / SAMPLE_RATE


def estimate_frequency(z, span):
    """Maximum-likelihood frequency of a single tone by a zero-padded FFT.

    Parameters
    ----------
    z : ndarray, shape (n_trials, n_samples), complex
        Signals sampled at SAMPLE_RATE.
    span : float
        Search half-width around zero, Hz.

    Returns
    -------
    ndarray, shape (n_trials,)
        Frequencies, Hz.
    """
    n = z.shape[1]
    n_fft = 1 << int(np.ceil(np.log2(n * 32)))
    power = np.abs(np.fft.fft(z, n_fft, axis=1)) ** 2
    frequencies = np.fft.fftfreq(n_fft, 1 / SAMPLE_RATE)
    power[:, np.abs(frequencies) > span] = 0
    i = power.argmax(1)
    trial = np.arange(len(z))
    left, center, right = power[trial, i - 1], power[trial, i], power[trial, (i + 1) % n_fft]
    return frequencies[i] + parabola_offset(frequencies[1] - frequencies[0], left, center, right)


def gain_table():
    """Coherent gain of a constant tone against r T^2."""
    rows = []
    for y in (0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 9):
        z = np.exp(1j * np.pi * y * centered_times(1.0) ** 2)
        rows.append([y, abs(z.mean()) ** 2, float(ramp_gain(y, 1.0)), 1 - (np.pi * y) ** 2 / 180])
    return rows


def detection_table(rng, best_window):
    """Energy statistic and speed error against the window for a ramp of 4 Hz/s."""
    r = 4.0
    energy_rate = 60.0  # Lambda per second of window
    rows = []
    for T in (0.25, 0.4, 0.6, 0.8, best_window / 2, 1.2, 1.6, 2.0):
        t = centered_times(T)
        n = len(t)
        sigma = np.sqrt(n / T / energy_rate)
        noise = rng.normal(size=(1500, n)) + 1j * rng.normal(size=(1500, n))
        z = np.exp(1j * np.pi * r * t**2) + sigma * noise
        statistic = np.abs(z.mean(1)) ** 2 * n / sigma**2
        speed = estimate_frequency(z, 3.0)
        reduced = energy_rate * T * float(ramp_gain(r, T))
        rows.append(
            [
                T,
                statistic.mean() - 2,
                reduced,
                speed.mean(),
                speed.std(),
                np.sqrt(speed_variance_bound(reduced, T)),
            ]
        )
    return rows


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    rng = np.random.default_rng(5)
    result = {"gain": gain_table()}
    best = minimize_scalar(lambda T: -T * ramp_gain(1.0, T), bounds=(0.5, 4), method="bounded").x
    result["Topt_sqrt_r"] = best
    result["G_at_opt"] = float(ramp_gain(1.0, best))
    result["T_half"] = brentq(lambda T: float(ramp_gain(1.0, T)) - 0.5, 0.5, 2.5)
    result["ramp_detect"] = detection_table(rng, best)

    print_table("r T^2 | gain sampled, closed form, second order", result["gain"])
    print(
        "best window * sqrt(r) = %.4f, gain there %.3f, half-gain window * sqrt(r) = %.4f"
        % (result["Topt_sqrt_r"], result["G_at_opt"], result["T_half"])
    )
    print_table(
        "ramp 4 Hz/s: T | statistic - 2, Lambda * gain | bias, sd, sd of a constant tone (Hz)",
        result["ramp_detect"],
    )
    save_json(out_dir / "speed_ramp.json", result)


if __name__ == "__main__":
    main()
