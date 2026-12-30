"""Detection curves, flight prediction, and sample size (section "Predicted Detection").

    python predictions.py [--raw DIR] [--out DIR]

Reads the records of the simulation and writes four tables:

hit_vs_amplitude.csv
    Hit rate against vibration amplitude at the image. Left panel of the simulation figure.
amplitude_needed.csv
    Amplitude at which a fitted logistic curve reaches 50%, 80%, and 90% hits.
first_flight_prediction.csv
    Hit rate of a flight against the natural frequency of the camera mount, with and without the
    correction for the gyroscope filter. Right panel of the figure. Each simulated flight uses the
    detection curve of one random segment, so that windows of one flight are correlated.
sample_size.csv
    Number of windows and flights for a 95% interval of +-10 percentage points. It does not
    depend on the simulation.
"""

import argparse
from collections import defaultdict

import numpy as np
from aircraft import (
    CAMERA_4K,
    DEG,
    GYRO_AMPLITUDE,
    exposure_gain,
    gyro_filter_gain,
    mount_response,
)
from detection_rates import (
    is_hit,
    load_records,
    parse_directories,
    source_note,
    wilson,
    write_table,
)
from scipy.optimize import minimize

UNITS = (
    "px at 4K width 3840 (2-vector norm x focal 1457); for st* rows: uniform horizontal px at "
    "1440 width"
)
CLIP_CONFIGURATIONS = ("st60", "st60w", "st60p", "st120", "st120w")
MOUNTS = (None, 300.0, 250.0, 200.0, 180.0, 150.0, 120.0, 100.0, 80.0, 60.0, 40.0)  # Hz


def fit_curve(amplitude, hit):
    """Logistic detection curve with a ceiling, by maximum a posteriori.

    The curve is ``c / (1 + exp(-k (log a - m)))`` with weak normal priors on log k and logit c.

    Parameters
    ----------
    amplitude : ndarray
        Vibration amplitude, px.
    hit : ndarray
        0 or 1.

    Returns
    -------
    ndarray, shape (3,)
        m, log k, logit c.
    """
    log_amplitude = np.log(amplitude)
    y = np.asarray(hit, float)

    def negative_log_posterior(q):
        c = 1 / (1 + np.exp(-q[2]))
        p = np.clip(
            c / (1 + np.exp(-np.exp(q[1]) * (log_amplitude - q[0]))),
            1e-6,
            1 - 1e-6,
        )
        return (
            -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
            + 0.5 * ((q[1] - 1.0) / 1.0) ** 2
            + 0.5 * ((q[2] - 3) / 1.5) ** 2
        )

    fits = [
        minimize(
            negative_log_posterior,
            [m, 1.0, 3.0],
            method="Nelder-Mead",
            options=dict(maxiter=4000),
        )
        for m in (np.log(0.02), np.log(0.04))
    ]
    return min(fits, key=lambda fit: fit.fun).x


def crossing(q, target):
    """Amplitude (px) at which a fitted curve reaches the target rate; NaN if it does not."""
    c = 1 / (1 + np.exp(-q[2]))
    return float(np.exp(q[0] - np.log(c / target - 1) / np.exp(q[1]))) if c > target else np.nan


def select(records, configuration, estimator, T, kind=None, tags=("mount", "amp")):
    """Records of one curve with their amplitudes (px) and hits (0 or 1).

    kind is ``"S"`` (still throttle), ``"F"`` (free hover), or None for both; tags are the
    accepted beginnings of the condition tag.
    """
    chosen = [
        r
        for r in records
        if r["cfg"] == configuration
        and r["est"] == estimator
        and r["T"] == T
        and r["tag"].startswith(tags)
        and (kind is None or r["kind"] == kind)
    ]
    amplitude = np.array([max(r["amp"]) for r in chosen])
    return chosen, amplitude, np.array([is_hit(r) for r in chosen], float)


def amplitude_needed(records):
    """Rows of amplitude_needed.csv."""
    targets = (0.5, 0.8, 0.9)
    rows = []

    def readable(amplitude, lowest):
        """The amplitude, or a note if the curve ends before or starts after the target."""
        if amplitude != amplitude:
            return "not reached"
        return f"<{lowest}" if amplitude < lowest else amplitude

    for configuration in sorted({r["cfg"] for r in records}):
        lowest = 0.02 if configuration.startswith("st") else 0.0  # smallest simulated size, px
        for estimator, T in (
            ("path", 0.5),
            ("path", 1.0),
            ("path", 2.0),
            ("path", 4.0),
            ("guided", 1.0),
            ("guided", 2.0),
        ):
            for kind, throttle in ((None, "all"), ("S", "still"), ("F", "free")):
                chosen, amplitude, hit = select(
                    records, configuration, estimator, T, kind, ("mount", "amp", "u")
                )
                if len(chosen) < 60:
                    continue
                q = fit_curve(amplitude, hit)
                trial = np.array([r["j"] for r in chosen])
                trials = np.unique(trial)
                samples = []
                if configuration in ("main", *CLIP_CONFIGURATIONS):
                    rng = np.random.default_rng(1)
                    members = {j: np.flatnonzero(trial == j) for j in trials}
                    for _ in range(60):
                        i = np.concatenate([members[j] for j in rng.choice(trials, len(trials))])
                        fitted = fit_curve(amplitude[i], hit[i])
                        samples.append([crossing(fitted, target) for target in targets])
                samples = np.array(samples)
                cells = []
                for k, target in enumerate(targets):
                    cells.append(readable(round(crossing(q, target), 4), lowest))
                    for percentile in (2.5, 97.5):
                        if len(samples):
                            limit = round(float(np.nanpercentile(samples[:, k], percentile)), 4)
                            cells.append(readable(limit, lowest))
                        else:
                            cells.append("")
                ceiling = round(float(1 / (1 + np.exp(-q[2]))), 3)
                rows.append([configuration, estimator, T, throttle, len(trials), *cells, ceiling])
    return rows


def hit_vs_amplitude(records):
    """Rows of hit_vs_amplitude.csv, 1 s windows."""
    rows = []
    for configuration in ("main", "st60", "st60w", "st60p", "st120", "st120w"):
        for estimator in ("path", "guided"):
            chosen, amplitude, hit = select(
                records, configuration, estimator, 1.0, None, ("mount", "amp", "u")
            )
            if not chosen:
                continue
            if configuration == "main":
                edges = np.exp(np.linspace(np.log(0.002), np.log(1.5), 15))
            else:
                edges = np.array([0.01, 0.025, 0.035, 0.047, 0.062, 0.085, 0.12, 0.2])
            for low_edge, high_edge in zip(edges[:-1], edges[1:]):
                inside = (amplitude >= low_edge) & (amplitude < high_edge)
                n = inside.sum()
                if n < 15:
                    continue
                share, low, high = wilson(hit[inside].sum(), n)
                rows.append(
                    [
                        configuration,
                        estimator,
                        round(float(np.exp(np.log(amplitude[inside]).mean())), 4),
                        int(n),
                        round(share, 3),
                        round(low, 3),
                        round(high, 3),
                    ]
                )
    return rows


def simulate_flights(rng, curves, mount_hz, filter_correction, n_flights=4000, n_windows=20):
    """Hits of simulated flights at one mount frequency.

    Parameters
    ----------
    rng : numpy.random.Generator
    curves : ndarray, shape (n_segments, 3)
        Detection curves of `fit_curve`, one per segment.
    mount_hz : float or None
        Natural frequency of the mount, Hz.
    filter_correction : bool
        Correct the gyroscope amplitudes for the assumed anti-alias filter.
    n_flights, n_windows : int, optional

    Returns
    -------
    amplitude : ndarray, shape (n_flights,)
        Amplitude of the strongest rotor at the image, px.
    rate : float
        Mean probability of a hit in a window.
    hits : ndarray, shape (n_flights,)
        Number of windows with a hit.
    """
    names = list(GYRO_AMPLITUDE)
    q = curves[rng.integers(0, len(curves), n_flights)]
    f = rng.uniform(305, 345, n_flights)  # Hz, hover speed
    table = np.array(
        [np.array(GYRO_AMPLITUDE[names[i]]) for i in rng.integers(0, len(names), n_flights)]
    )
    rate = np.linalg.norm(table, axis=1) * np.exp(0.2 * rng.standard_normal((n_flights, 4)))
    correction = gyro_filter_gain(f)[:, None] if filter_correction else 1
    amplitude = (
        (rate * DEG / (2 * np.pi * f[:, None]) / correction).max(1)
        * CAMERA_4K.focal
        * abs(mount_response(f, mount_hz))
        * exposure_gain(f, 1 / 2000)
    )
    varied = amplitude[:, None] * np.exp(0.28 * rng.standard_normal((n_flights, n_windows)))
    p = (1 / (1 + np.exp(-q[:, 2:3]))) / (
        1 + np.exp(-np.exp(q[:, 1:2]) * (np.log(varied) - q[:, :1]))
    )
    hits = rng.random((n_flights, n_windows)) < p
    return amplitude, p.mean(), hits.sum(1)


def flight_prediction(records):
    """Rows of first_flight_prediction.csv."""
    curves = {}
    for configuration in ("main", "f120r8"):
        for kind, throttle in (("S", "still"), ("F", "free")):
            chosen, amplitude, hit = select(records, configuration, "path", 1.0, kind)
            segment = np.array([r["seg"] for r in chosen])
            if not chosen:
                continue
            curves[configuration, throttle] = np.array(
                [fit_curve(amplitude[segment == k], hit[segment == k]) for k in np.unique(segment)]
            )
    rng = np.random.default_rng(3)
    rows = []
    for configuration in ("main", "f120r8"):
        for correction in (True, False):
            for throttle in ("still", "free"):
                if (configuration, throttle) not in curves:
                    print(f"flight prediction: no records of {configuration}, {throttle}; skipped")
                    continue
                for mount in MOUNTS:
                    amplitude, rate, hits = simulate_flights(
                        rng, curves[configuration, throttle], mount, correction
                    )
                    rows.append(
                        [
                            configuration,
                            "2nd-order" if correction else "none",
                            throttle,
                            "rigid" if mount is None else int(mount),
                            round(float(np.median(amplitude)), 4),
                            round(float(rate), 3),
                            round(float((hits >= 10).mean()), 3),
                            round(float((hits >= 5).mean()), 3),
                        ]
                    )
    return rows


def windows_needed(rate, design_effect):
    """Smallest number of windows with a Wilson half-width of at most 10 points."""
    for n in range(5, 3000):
        effective = n / design_effect
        p = rate * effective / effective  # rounds as the share of a count would
        spread = 1.96 * np.sqrt(p * (1 - p) / effective + 0.9604 / effective / effective)
        center = p + 1.92 / effective
        scale = 1 + 3.8416 / effective
        if ((center + spread) / scale - (center - spread) / scale) / 2 <= 0.10:
            return n
    return None


def sample_size():
    """Rows of sample_size.csv."""
    rows = []
    for rate in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        for per_flight in (5, 10, 20):
            for correlation in (0.0, 0.1, 0.3, 0.5):
                n = windows_needed(rate, 1 + (per_flight - 1) * correlation)
                rows.append([rate, per_flight, correlation, n, int(np.ceil(n / per_flight))])
    return rows


def segment_correlation(records):
    """Intraclass correlation of hits within a flight segment."""
    by_segment = defaultdict(list)
    for r in records:
        by_segment[r["seg"]].append(float(is_hit(r)))
    groups = [np.array(v) for v in by_segment.values()]
    n = np.mean([len(g) for g in groups])
    between = n * np.var([g.mean() for g in groups], ddof=1)
    within = np.mean([g.var(ddof=1) for g in groups])
    return (between - within) / (between + (n - 1) * within + 1e-12)


def main():
    args = parse_directories(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    records = load_records(args.raw)
    note = source_note(records)
    write_table(
        args.out / "amplitude_needed.csv",
        [
            *("config", "estimator", "window_s", "throttle", "clips"),
            *("px_50pct", "lo", "hi", "px_80pct", "lo", "hi", "px_90pct", "lo", "hi", "ceiling"),
        ],
        amplitude_needed(records),
        f"{note}SIMULATED. Strongest-rotor amplitude at the camera needed for a hit (called and "
        "within 3 Hz of a rotor). Logistic fit, 95% bootstrap over clips. Units: " + UNITS,
    )
    write_table(
        args.out / "hit_vs_amplitude.csv",
        ["config", "estimator", "px_geomean", "n_trial_settings", "hit", "lo", "hi"],
        hit_vs_amplitude(records),
        f"{note}SIMULATED, 1 s windows. Same clips reused across amplitudes, so points are not "
        "independent. Units: " + UNITS,
    )
    write_table(
        args.out / "first_flight_prediction.csv",
        [
            "config",
            "gyro_filter_correction",
            "throttle",
            "mount_hz",
            "median_strongest_px4K",
            "window_hit_rate",
            "P_at_least_10_of_20_windows",
            "P_at_least_5_of_20_windows",
        ],
        flight_prediction(records),
        f"{note}SIMULATED prediction for one healthy-propeller hover flight, 20 windows of 1 s, "
        "main = 4K60 (10.2 ms readout), f120r8 = 4K120 (assumed 8 ms), 1/2000 s, blind path "
        "estimator, hover 305-345 Hz, amplitude drawn from the seven logged flights, detection "
        "curve of one random log segment per flight",
    )
    write_table(
        args.out / "sample_size.csv",
        [
            "true_hit_rate",
            "windows_per_flight",
            "intraflight_correlation",
            "windows_needed",
            "flights_needed",
        ],
        sample_size(),
        "DERIVED: Wilson 95% interval with half-width <= 10 points, design effect 1+(m-1)*icc",
    )
    print("correlation of hits within a segment, main, path, 1 s:")
    for tag in ("mountR", "mount150", "mount120", "mount100"):
        chosen = [
            r
            for r in records
            if (r["cfg"], r["est"], r["T"], r["tag"]) == ("main", "path", 1.0, tag)
        ]
        if len(chosen) >= 36:
            print(f"  {tag}: {segment_correlation(chosen):.2f}")
    print(f"tables written to {args.out}")


if __name__ == "__main__":
    main()
