"""Rules for comparing an estimate with the references, fixed together with the estimator.

A window is steady when the commanded speed of every rotor has a standard deviation below 4 Hz. The
answer for a window is compared with a set of frequencies: the four guided tracks at its center and,
in steady windows, every accelerometer peak within 10 dB of the strongest.
"""

import numpy as np

STEADY_LIMIT = 4  # Hz
EDGE = 0.2  # s at takeoff and landing that are not scored


def reference_rows(reference, centers, length):
    """References of every window.

    Parameters
    ----------
    reference : reference.Reference
    centers : [n]
        Window centers, s.
    length : float
        Window length, s.

    Returns
    -------
    list of dict
        air, steady : bool. command : [4], mean commanded speed. command_sd : largest standard
        deviation of the four. line, line_height : strongest accelerometer line and its power over
        the median. guided : [4]. truth : all accepted frequencies. Frequencies are in Hz.
    """
    rows = []
    for t in centers:
        start, stop = t - length / 2, t + length / 2
        mean, sd = reference.command_statistics(start, stop)
        line, height, peaks = reference.line(start, stop)
        steady = sd.max() < STEADY_LIMIT and np.isfinite(line)
        first, last = reference.airborne
        guided = reference.guided(t)
        rows.append(
            dict(
                air=first + EDGE < start and stop < last - EDGE,
                steady=bool(steady),
                command=mean,
                command_sd=float(sd.max()),
                line=line,
                line_height=height,
                truth=np.r_[guided, peaks] if steady else guided,
                guided=guided,
            )
        )
    return rows


def distance(f, truth):
    """Distance from f to the nearest member of `truth`, Hz."""
    return float(np.min(np.abs(np.asarray(f) - truth)))


def alias_distance(f, truth, frame_rate):
    """Distance after f is allowed to move to any of its frame-rate aliases, k * rate +/- f, Hz."""
    a = np.mod(np.r_[f, -f][:, None] - np.r_[truth][None], frame_rate)
    return float(np.minimum(a, frame_rate - a).min())


def chance_rate(answers, truths, repetitions=200, seed=0, tolerance=5.0):
    """Share of hits when the same answers are assigned to the windows at random.

    Parameters
    ----------
    answers : [n]
        Hz.
    truths : list of n arrays
        Accepted frequencies of each window, Hz.
    repetitions : int
        Random permutations to average.
    seed : int
    tolerance : float
        Hz.
    """
    rng = np.random.default_rng(seed)
    n = len(answers)
    if n <= 1:
        return np.nan
    hit = np.array([[distance(a, t) < tolerance for t in truths] for a in np.asarray(answers)])
    shares = [hit[np.arange(n), rng.permutation(n)].mean() for _ in range(repetitions)]
    return float(np.mean(shares))
