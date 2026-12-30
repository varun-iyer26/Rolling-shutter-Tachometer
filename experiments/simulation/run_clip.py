"""Simulated detection with the camera geometry of an existing 1440 x 1080 clip.

    python run_clip.py CONFIGURATION [--segments FILE] [--trials N] [--part P --parts N]

The vibration is set by its size in the image: the uniform horizontal motion of the strongest
rotor takes fixed values from 0.02 to 0.15 px, motion blur included. ``st60`` and ``st120`` are the
two frame rates; the suffix ``w`` adds white tracker noise of 0.5 px, and ``p`` triples the
parallax. The output format is that of ``run_hover.py`` with the condition tag u<px>, amplitudes
in px of horizontal motion, and

rms                 residual of the displacements without vibration (px)
est = guided1       log-guided estimator with the scale of the logged speed fixed at 1
"""

import numpy as np
from aircraft import Camera
from estimators import estimate_tone, guided_statistics, make_condition, pair_statistics
from simulator import simulate
from trials import path_errors, run_trials, window_length

CAMERA = Camera(1440, 1080, 546.0)
FRAME_RATES = {
    "st60": dict(frame_rate=59.94, readout=11e-3),
    "st120": dict(frame_rate=119.88, readout=8e-3),
}
NOISE_CASES = {"": dict(), "w": dict(noise=0.5), "p": dict(drift=0.75)}
CONFIGURATIONS = {
    base + suffix: {**FRAME_RATES[base], **NOISE_CASES[suffix]}
    for base, suffix in (("st60", ""), ("st60", "w"), ("st60", "p"), ("st120", ""), ("st120", "w"))
}
CLIP_LENGTH = 2.08  # s
N_FEATURES = 240


def score(stats, start, stop, estimator, condition, strongest):
    """Statistic, reported frequency (Hz), and errors to the nearest and strongest rotor (Hz)."""
    truth = stats.clip.mean_true_speed(start, stop)
    if estimator == "path":
        frequency, statistic, nearest, errors = path_errors(stats, start, stop, condition)
        return statistic, frequency, nearest, float(errors[strongest])
    if estimator == "tone":
        frequency, statistic = estimate_tone(stats, start, stop, condition)
        errors = abs(truth - frequency)
        return float(statistic), float(frequency), float(errors.min()), float(errors[strongest])
    per_rotor = guided_statistics(
        stats, start, stop, condition, scale=1.0 if estimator == "guided1" else None
    )
    found = per_rotor.argmax()
    # 99 Hz marks a line at the speed of another rotor.
    return float(per_rotor.max()), float(truth[found]), 0.0, 0.0 if found == strongest else 99.0


def trial(segments, name, j):
    """Simulate clip j of a configuration and return the records of all conditions."""
    index = j % len(segments)
    segment = segments[index]
    seed = 5000 + j
    rng = np.random.default_rng(seed)
    latest = max(0, segment.duration - CLIP_LENGTH)
    clip = simulate(
        segment,
        rng,
        n_features=N_FEATURES,
        duration=CLIP_LENGTH,
        start=float(np.random.default_rng(9500 + j).uniform(0, latest)),
        camera=CAMERA,
        **CONFIGURATIONS[name],
    )
    stats = pair_statistics(clip)
    available = len(clip.pair_times)

    # Horizontal motion for a pitch rotation, averaged over the image width.
    mean_factor = 1 + (0.9 * CAMERA.width / 2 / CAMERA.focal) ** 2 / 3
    motion = CAMERA.focal * abs(clip.amplitude[:, 1]) * mean_factor
    strongest = int(motion.argmax())
    rms = float(np.sqrt(stats.gram[:, :2, :2].sum((1, 2)).sum() / stats.dof.sum()))
    records = []
    for T in (0.5, 1.0, 2.0):
        n = window_length(T, clip.frame_rate, available, 0.93)
        if n is None:
            continue
        first = int(rng.integers(0, available - n + 1))
        sizes = (0.0, 0.04, 0.07) if T == 0.5 else (0.0, 0.02, 0.03, 0.04, 0.055, 0.07, 0.1, 0.15)
        for size in sizes:
            scale = size / motion[strongest]
            # The size includes motion blur, so the exposure is set to almost zero.
            condition = make_condition(
                stats, first, first + n, scale=scale, exposure=1e-9, vibration=size > 0
            )
            for estimator in ("path", "guided", "guided1") + (("tone",) if T == 1 else ()):
                statistic, frequency, nearest, strong = score(
                    stats, first, first + n, estimator, condition, strongest
                )
                records.append(
                    dict(
                        cfg=name,
                        j=j,
                        seed=seed,
                        seg=index,
                        kind=segment.kind,
                        fl=segment.label,
                        T=T,
                        tag="null" if size == 0 else f"u{size:g}",
                        est=estimator,
                        stat=statistic,
                        fhat=frequency,
                        near=nearest,
                        strong=strong,
                        amp=[round(float(a), 5) for a in motion * scale],
                        rms=rms,
                    )
                )
    return records


def main():
    run_trials(__doc__.splitlines()[0], CONFIGURATIONS, lambda name: 108, trial)


if __name__ == "__main__":
    main()
