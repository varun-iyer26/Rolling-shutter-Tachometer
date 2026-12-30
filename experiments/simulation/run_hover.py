"""Simulated detection for the test aircraft with its 4K camera (section "Predicted Detection").

    python run_hover.py CONFIGURATION [--segments FILE] [--trials N] [--part P --parts N]

``main`` is the camera at 60 frames/s with a 10.2 ms readout, 216 trials. The other
configurations change one setting and use 72 trials. The records go to
``$RSTACH_DATA/simulation/raw/raw_<configuration>_<part>.jsonl``, one JSON object per line:

cfg, j, seed, seg   configuration, trial, seed, index of the flight segment
kind, fl            S (still throttle) or F (free hover), flight label
T, tag              window (s), condition: null (no vibration), mount<Hz> or mountR (rigid),
                    amp<factor>, exp<1/s>_<mount>, nz<factor> and nznull<factor> (tracker noise)
est                 estimator: path, tone, chirp, guided
stat, fhat          detection statistic, reported frequency (Hz)
near, strong        distance to the nearest rotor and to the rotor strongest at the camera (Hz);
                    for guided, the rotor with the largest statistic stands for the estimate
amp, truth          amplitude (px) and true mean frequency (Hz) of the four rotors
"""

import numpy as np
from aircraft import CAMERA_4K
from estimators import estimate_tone, guided_statistics, make_condition, pair_statistics
from simulator import simulate
from trials import path_errors, run_trials, window_length

CONFIGURATIONS = {
    "main": dict(),
    "f50": dict(frame_rate=50.0, noise=0.050),
    "f60r8": dict(readout=8e-3),
    "f60r14": dict(readout=13.6e-3),
    "f100r8": dict(frame_rate=100.0, readout=8e-3, noise=0.063),
    "f120r8": dict(frame_rate=120.0, readout=8e-3, noise=0.067),
    "f120r6": dict(frame_rate=120.0, readout=6e-3, noise=0.067),
    "n100": dict(n_features=100),
    "n400": dict(n_features=400),
    "drift": dict(drift=0.75),
    "hp0": dict(),  # track means are not subtracted
}
MOUNTS = [None, 300.0, 250.0, 200.0, 150.0, 120.0, 100.0, 80.0, 60.0, 40.0]  # Hz, None: rigid
SHORT_CLIP = 1.32  # s, clip length of all configurations but main
MINIMUM_SHARE = {1.0: 0.93, 4.0: 0.97}  # a clip this much shorter than the window is still used


def score(stats, start, stop, estimator, condition, vibration):
    """Run one estimator and compare it with the true speeds; see the module docstring."""
    truth = stats.clip.mean_true_speed(start, stop)
    amplitude = condition.amplitude * CAMERA_4K.focal
    strongest = int(amplitude.argmax()) if vibration else None
    if estimator == "path":
        frequency, statistic, nearest, errors = path_errors(stats, start, stop, condition)
    elif estimator in ("tone", "chirp"):
        rates = None
        if estimator == "chirp":
            short = (stop - start) / stats.clip.frame_rate < 0.8
            rates = np.arange(-120, 121, 3.0 if short else 1.5)
        frequency, statistic = estimate_tone(stats, start, stop, condition, rates)
        errors = abs(truth - frequency)
        nearest = float(errors.min())
    else:
        per_rotor = guided_statistics(stats, start, stop, condition)
        found = per_rotor.argmax()
        statistic = per_rotor.max()
        frequency = truth[found]
        nearest = 0.0
        errors = abs(truth[found] - truth)
    return dict(
        est=estimator,
        stat=float(statistic),
        fhat=float(frequency),
        near=nearest,
        strong=None if strongest is None else float(errors[strongest]),
        amp=[round(float(a), 5) for a in amplitude],
        truth=[round(float(f), 1) for f in truth],
    )


def mount_tag(mount_hz):
    """Text for a mount in the condition tags."""
    return "R" if mount_hz is None else str(int(mount_hz))


def conditions(name, T):
    """Yield (estimator, tag, condition arguments) for a configuration and window length."""
    main = name == "main"
    yield "path", "null", dict(vibration=False)
    for mount in MOUNTS if main and T in (1.0, 2.0) else [None, 150.0, 100.0, 60.0]:
        yield "path", "mount" + mount_tag(mount), dict(mount_hz=mount)
    if main or name in ("hp0", "f120r8"):
        for estimator in ("tone", "guided") + (("chirp",) if T <= 1 else ()):
            if estimator == "guided" and T == 4.0:
                continue
            yield estimator, "null", dict(vibration=False)
            guided_mounts = [None, 150.0, 100.0, 60.0, 40.0]
            for mount in guided_mounts if estimator == "guided" else [None, 100.0, 60.0]:
                yield estimator, "mount" + mount_tag(mount), dict(mount_hz=mount)
    if T != 1.0:
        return
    main_scales = (0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5)
    for scale in main_scales if main else (0.04, 0.07, 0.1, 0.15, 0.25):
        yield "path", f"amp{scale:g}", dict(scale=scale)
    if main:
        for scale in (0.02, 0.04, 0.07):
            yield "guided", f"amp{scale:g}", dict(scale=scale)
        for rate in (8000, 4000, 1000, 500, 240, 120):
            for mount in (None, 100.0):
                tag = f"exp{rate}_{mount_tag(mount)}"
                yield "path", tag, dict(mount_hz=mount, exposure=1 / rate)
        for noise in (0.5, 1.5, 2.0, 4.0):
            yield "path", f"nz{noise:g}", dict(mount_hz=100.0, noise_scale=noise)
            yield "path", f"nznull{noise:g}", dict(vibration=False, noise_scale=noise)


def trial(segments, name, j):
    """Simulate clip j of a configuration and return the records of all conditions."""
    index = j % len(segments)
    segment = segments[index]
    seed = 1000 + j
    span = {}
    if name != "main":
        latest = max(0, segment.duration - SHORT_CLIP)
        start = float(np.random.default_rng(9000 + j).uniform(0, latest))
        span = dict(duration=SHORT_CLIP, start=start)
    rng = np.random.default_rng(seed)
    clip = simulate(segment, rng, **CONFIGURATIONS[name], **span)
    stats = pair_statistics(clip, half_width=0 if name == "hp0" else 3)
    available = len(clip.pair_times)
    records = []
    for T in (0.5, 1.0, 2.0, 4.0) if name == "main" else (1.0,):
        n = window_length(T, clip.frame_rate, available, MINIMUM_SHARE.get(T, 1.0))
        if n is None:
            continue
        first = int(rng.integers(0, available - n + 1))
        for estimator, tag, settings in conditions(name, T):
            condition = make_condition(stats, first, first + n, **settings)
            vibration = settings.get("vibration", True)
            record = score(stats, first, first + n, estimator, condition, vibration)
            record.update(
                cfg=name,
                j=j,
                seed=seed,
                seg=index,
                kind=segment.kind,
                fl=segment.label,
                T=T,
                tag=tag,
            )
            records.append(record)
    return records


def main():
    run_trials(
        __doc__.splitlines()[0],
        CONFIGURATIONS,
        lambda name: 216 if name == "main" else 72,
        trial,
    )


if __name__ == "__main__":
    main()
