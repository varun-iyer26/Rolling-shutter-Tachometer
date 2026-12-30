"""Scoring against eRPM. Runs only after the video-only estimates have been written and hashed.

Throughout, `reference` is the pair (t, speeds) from `logs.truth`: log time, s, and rotor speeds [n,
rotors], Hz, and `sync` is a result of `sync.match`.
"""

import numpy as np

from .numerics import cumulative_integral, interp_columns
from .sync import log_to_video, video_to_log


def _window_means(t, speeds, a, b):
    """Mean and standard deviation of each rotor's speed in [a, b), or None if not covered."""
    k = (t >= a) & (t < b)
    if k.sum() < 20 or a < t[0] or b > t[-1]:
        return None
    return speeds[k].mean(0), speeds[k].std(0)


def steadiness(reference, a, b):
    """Share of each rotor's line power that the best constant frequency keeps in [a, b).

    1 is a perfectly steady rotor. Below about 0.5, a constant-tone search is not a fair test.
    """
    step = 2e-3
    t = np.arange(a, b, step)
    f = interp_columns(t, *reference)
    phase = 2 * np.pi * np.cumsum(f - f.mean(0), 0) * step
    spectrum = np.abs(np.fft.fft(np.exp(1j * phase), 8 * len(t), 0))
    return (spectrum**2).max(0) / len(t) ** 2


def gyro_amplitude(motion, reference, a, b):
    """Size of the gyro line at each rotor's logged phase in [a, b), deg/s.

    None if the log holds no unfiltered gyro or too few samples.
    """
    k = (motion["t"] >= a) & (motion["t"] < b)
    if not motion["unfiltered"] or k.sum() < 200:
        return None
    t, gyro = motion["t"][k], motion["gyro"][k]
    n_slow = 6  # polynomial terms for the slow motion
    columns = [np.vander((t - a) / (b - a) * 2 - 1, n_slow)]
    phases = 2 * np.pi * cumulative_integral(t, interp_columns(t, *reference))
    for phase in phases.T:
        columns += [np.cos(phase)[:, None], np.sin(phase)[:, None]]
    coef = np.linalg.lstsq(np.concatenate(columns, 1), gyro, rcond=1e-6)[0][n_slow:]
    return np.sqrt((coef.reshape(-1, 2, 3) ** 2).sum((1, 2)))


def _nearest_error(f, rotors):
    """Distance, Hz, of each estimate f [n] to the nearest of the rotors [n, rotors]."""
    return np.abs(f[:, None] - rotors).min(1)


def score(windows, V, motion, sync, reference, cfg):
    """Compare the estimates of one flight with the logged rotor speeds.

    Parameters
    ----------
    windows : list of Window
    V : VideoData
    motion : dict
        From `logs.motion`.
    sync, reference
        See the top of this file.
    cfg : dict

    Returns
    -------
    rows : list of dict, one per window
        scored, and reason if not. For a scored window: rotor_hz and rotor_sd (mean and standard
        deviation of each rotor's speed), steadiness, steady, still, and where available strongest
        (rotor with the largest gyro line), nearest, err_nearest, err_strongest (Hz).
    summary : dict
        Counts and call rates and, if any scored window was called, the hit rate, the median error
        and the same measures for the controls. Keys starting with an underscore hold control
        samples for the figures.
    """
    t_log, speeds = reference
    # Turns per second of the camera's clock, which is what the video measures.
    on_camera_clock = speeds * (1 + sync["drift"])
    rows = [_score_window(w, motion, sync, reference, on_camera_clock, cfg) for w in windows]
    scored = [i for i, r in enumerate(rows) if r["scored"]]
    called = [i for i in scored if windows[i].called]
    summary = _counts(windows, rows, scored, called, cfg)
    if not called:
        return rows, summary

    tol = cfg["tolerance_hz"]
    f = np.array([windows[i].f for i in called])
    rotors = np.array([rows[i]["rotor_hz"] for i in called])
    error = _nearest_error(f, rotors)
    nearest_hz = [rows[i]["rotor_hz"][rows[i]["nearest"]] for i in called]
    summary.update(
        hits=int((error < tol).sum()),
        hit_rate=float((error < tol).mean()),
        median_err_hz=float(np.median(error)),
        median_estimate_hz=float(np.median(f)),
        median_nearest_rotor_hz=float(np.median(nearest_hz)),
    )
    if all("err_strongest" in rows[i] for i in called):
        x = np.abs([rows[i]["err_strongest"] for i in called])
        summary.update(
            hit_rate_strongest=float((x < tol).mean()),
            median_err_strongest_hz=float(np.median(x)),
        )
    summary["chance_rate"] = _chance_rate(rotors, cfg)

    rng = np.random.default_rng(cfg["seed"])
    span = [
        video_to_log(sync, windows[scored[0]].t0),
        video_to_log(sync, windows[scored[-1]].t1),
    ]
    if span[1] - span[0] > 4 * cfg["shift_min_s"]:
        starts = video_to_log(sync, np.array([windows[i].t0 for i in called]))
        length = windows[called[0]].t1 - windows[called[0]].t0
        hit, err = _time_shift_control(f, starts, length, span, (t_log, on_camera_clock), cfg, rng)
        summary.update(_control_summary("shift", hit, err, summary))
    if len(called) >= 5:
        hit, err = _shuffle_control(f, rotors, cfg, rng)
        summary.update(_control_summary("shuffle", hit, err, summary))
    # Always answering the flight's own median rotor speed. It needs eRPM, so it is generous.
    guess = np.full(len(f), np.median(rotors))
    summary["constant_guess_hit_rate"] = float((_nearest_error(guess, rotors) < tol).mean())
    summary["rotor_range_hz"] = [float(rotors.min()), float(rotors.max())]
    summary["misses_folded_by_frame_rate"] = _folded_misses(f, rotors, error, V.fps, tol)
    hint = _ratio_hint(f, rotors, summary["hit_rate"], tol)
    if hint:
        summary["ratio_hint"] = hint
    return rows, summary


def _score_window(window, motion, sync, reference, on_camera_clock, cfg):
    a, b = video_to_log(sync, [window.t0, window.t1])
    row = dict(scored=False, reason="")
    means = _window_means(reference[0], on_camera_clock, a, b)
    if means is None:
        row["reason"] = "log does not cover this window"
        return row
    rotor_hz, rotor_sd = means
    if (rotor_hz < cfg["min_rotor_hz"]).any():
        row["reason"] = "not airborne"
        return row
    steady = np.median(steadiness(reference, a, b))
    row.update(
        scored=True,
        rotor_hz=rotor_hz,
        rotor_sd=rotor_sd,
        steadiness=float(steady),
        steady=bool(steady >= cfg["steady"]),
        still=bool(np.median(rotor_sd) <= cfg["still_hz"]),
    )
    amplitude = gyro_amplitude(motion, reference, a, b)
    if amplitude is not None:
        row["strongest"] = int(np.argsort(-amplitude)[0])
    if np.isfinite(window.f):
        error = window.f - rotor_hz
        k = int(np.abs(error).argmin())
        row.update(nearest=k, err_nearest=float(error[k]))
        if amplitude is not None:
            row["err_strongest"] = float(error[row["strongest"]])
    return row


def _counts(windows, rows, scored, called, cfg):
    """How many windows were scored, called and steady."""
    steady = [i for i in scored if rows[i]["steady"]]
    steady_called = [i for i in steady if windows[i].called]
    summary = dict(
        windows=len(windows),
        scored=len(scored),
        called=len(called),
        call_rate=len(called) / len(scored) if scored else 0.0,
        steady=len(steady),
        steady_called=len(steady_called),
        steady_call_rate=len(steady_called) / len(steady) if steady else 0.0,
        median_steadiness=None,
        median_speed_sd_hz=None,
    )
    if scored:
        spreads = [np.median(rows[i]["rotor_sd"]) for i in scored]
        summary["median_steadiness"] = float(np.median([rows[i]["steadiness"] for i in scored]))
        summary["median_speed_sd_hz"] = float(np.median(spreads))
    if steady_called:
        hit = [abs(rows[i]["err_nearest"]) < cfg["tolerance_hz"] for i in steady_called]
        summary["steady_hit_rate"] = float(np.mean(hit))
    return summary


def _chance_rate(rotors, cfg):
    """Share of the searched band that lies within the tolerance of some rotor."""
    band = np.arange(cfg["fmin"], cfg["fmax"], 0.5)
    shares = [
        (_nearest_error(band, np.repeat(r[None], len(band), 0)) < cfg["tolerance_hz"]).mean()
        for r in rotors
    ]
    return float(np.mean(shares))


def _time_shift_control(f, starts, length, span, reference, cfg, rng):
    """Score the estimates against the same rotor speeds slid in time.

    The shift is circular within `span`, the airborne part of the log, s. `starts` are the log times
    of the windows and `length` is in s. Returns the hit rate and the median error, Hz, of each
    shift.
    """
    t_log, speeds = reference
    turns = cumulative_integral(t_log, speeds)
    first, last = span
    duration = last - first
    hit, err = [], []
    for shift in rng.uniform(cfg["shift_min_s"], duration - cfg["shift_min_s"], cfg["n_shift"]):
        t = first + (starts - first + shift) % (duration - length)
        mean_speed = (
            interp_columns(t + length, t_log, turns) - interp_columns(t, t_log, turns)
        ) / length
        e = _nearest_error(f, mean_speed)
        hit.append((e < cfg["tolerance_hz"]).mean())
        err.append(np.median(e))
    return np.array(hit), np.array(err)


def _shuffle_control(f, rotors, cfg, rng):
    """Hit rate and median error, Hz, of the estimates dealt to random windows, for each deal."""
    errors = [_nearest_error(f[rng.permutation(len(f))], rotors) for _ in range(cfg["n_shuffle"])]
    hit = np.array([(e < cfg["tolerance_hz"]).mean() for e in errors])
    return hit, np.array([np.median(e) for e in errors])


def _control_summary(name, hit, err, measured):
    """Mean, 95th percentile and p values of a control against the measured scores."""
    n = 1 + len(hit)
    return {
        f"{name}_hit_mean": float(hit.mean()),
        f"{name}_hit_95": float(np.quantile(hit, 0.95)),
        f"p_{name}": float((1 + (hit >= measured["hit_rate"]).sum()) / n),
        f"{name}_err_median": float(np.median(err)),
        f"p_{name}_err": float((1 + (err <= measured["median_err_hz"]).sum()) / n),
        f"_{name}": hit,
    }


def _folded_misses(f, rotors, error, fps, tol):
    """Number of misses that sit at a frame-rate alias of a rotor."""
    folded = np.zeros(len(f), bool)
    for k in range(-8, 9):
        if k:
            for sign in (1, -1):
                folded |= _nearest_error(f, sign * rotors + k * fps) < tol
    return int(((error >= tol) & folded).sum())


def _ratio_hint(f, rotors, hit_rate, tol):
    """A message if the estimates fit the rotor speed times a simple ratio much better, or None.

    Ratios of 12, 14 and 16 point to a wrong number of motor poles, 2 and 3 to a harmonic.
    """
    ratios = ((14, 12), (12, 14), (14, 16), (16, 14), (2, 1), (3, 1))
    share, ratio = max(
        ((_nearest_error(f, rotors * a / b) < tol).mean(), f"{a}/{b}") for a, b in ratios
    )
    if share <= 0.5 or share <= 2 * hit_rate:
        return None
    if ratio in ("2/1", "3/1"):
        return (
            f"estimates match {ratio[0]} x rotor speed in {100 * share:.0f}% of calls (a harmonic)"
        )
    return (
        f"estimates match rotor speed x {ratio} in {100 * share:.0f}% of calls: check motor_poles"
    )


def hits(windows, rows, cfg):
    """(hits, windows) over the best peaks of all scored windows, called or not."""
    scored = [i for i, r in enumerate(rows) if r["scored"]]
    error = [
        np.abs(windows[i].f - rows[i]["rotor_hz"]).min() if np.isfinite(windows[i].f) else np.inf
        for i in scored
    ]
    return int((np.array(error) < cfg["tolerance_hz"]).sum()), len(scored)


def guided(estimator, V, windows, rows, sync, reference, cfg):
    """Does a line that follows the logged speed beat the same log slid in time?

    This looks the video up at the speeds eRPM gives. It is a test for signal in the video, never an
    estimate. It adds `guided`, `guided_control_95` (log evidence) and `guided_beats` to the rows of
    scored windows.
    """
    if not hasattr(estimator, "guided"):  # any other method: use the default one's stored blocks
        from .path import PathTracker

        estimator = PathTracker()
        estimator.estimate(V, cfg)
    t = log_to_video(sync, reference[0])
    speeds = reference[1] * (1 + sync["drift"])
    scored = [i for i, r in enumerate(rows) if r["scored"]]
    if not scored:
        return
    start = windows[scored[0]].t0
    duration = windows[scored[-1]].t1 - start
    smallest = cfg["shift_min_s"]
    largest = max(duration - smallest, smallest + 0.1)
    rng = np.random.default_rng(cfg["seed"])
    for i in scored:
        w = windows[i]
        evidence = estimator.guided(w.t0, w.t1, t, speeds)
        control = []
        for shift in rng.uniform(smallest, largest, cfg["n_guided"]):
            slid = start + (w.t0 - start + shift) % max(duration - (w.t1 - w.t0), 1e-6)
            control.append(estimator.guided(w.t0, w.t1, t - (slid - w.t0), speeds))
        control = np.array(control)
        if np.isfinite(evidence) and np.isfinite(control).sum() > 10:
            limit = np.nanquantile(control, 0.95)
            rows[i].update(
                guided=float(evidence),
                guided_control_95=float(limit),
                guided_beats=bool(evidence > max(limit, 0)),
            )


# ---- several flights


def between_flights(flights, cfg):
    """Permutation test that exchanges whole flights.

    Windows inside one flight are not independent, so the estimates of a flight are compared with
    the rotor speeds of another one.

    Parameters
    ----------
    flights : list of (estimates [n], rotor speeds [n, rotors])
        Called windows of each flight, Hz.

    Returns
    -------
    dict or None
        flights, median_err_hz, exchanged_median_err_hz, p. None below 4 flights of 5 or more
        windows.
    """
    flights = [f for f in flights if len(f[0]) >= 5]
    n = len(flights)
    if n < 4:
        return None

    def errors(estimates, rotors):
        return np.abs(estimates[:, None] - rotors[np.arange(len(estimates)) % len(rotors)]).min(1)

    table = [[errors(a[0], b[1]) for b in flights] for a in flights]

    def median_error(order):
        return float(np.median(np.concatenate([table[i][order[i]] for i in range(n)])))

    measured = median_error(range(n))
    rng = np.random.default_rng(cfg["seed"])
    draws = 5000
    exchanged = np.array([median_error(rng.permutation(n)) for _ in range(draws)])
    return dict(
        flights=n,
        median_err_hz=measured,
        exchanged_median_err_hz=float(np.median(exchanged)),
        p=float((1 + (exchanged <= measured).sum()) / (draws + 1)),
    )


def pooled(first_windows, cfg):
    """Mean hit rate over flights, with a 95% interval from resampling whole flights.

    Parameters
    ----------
    first_windows : list of list of bool
        Per flight, whether each of its first 10 still windows was right. A window without a call is
        not right. Flights with fewer than 10 are left out.

    Returns
    -------
    dict or None
        flights, left_out, rate, lo, hi. None below 4 flights.
    """
    rates = np.array([np.mean(w) for w in first_windows if len(w) == 10])
    if len(rates) < 4:
        return None
    draw = np.random.default_rng(cfg["seed"]).integers(0, len(rates), (10000, len(rates)))
    means = rates[draw].mean(1)
    return dict(
        flights=len(rates),
        left_out=len(first_windows) - len(rates),
        rate=float(rates.mean()),
        lo=float(np.quantile(means, 0.025)),
        hi=float(np.quantile(means, 0.975)),
    )
