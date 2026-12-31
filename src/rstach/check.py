"""`rstach check`: read and judge the settings of videos and logs, without tracking."""

import os

import numpy as np

from . import erpm, logs, videofile
from .errors import StopRun, UnusableLog
from .numerics import distance_to_multiple


def hover_speeds(motion, reference, cfg):
    """Hover speed of each rotor: the median over still seconds.

    Parameters
    ----------
    motion : dict
        From `logs.motion`.
    reference : (t, speeds)
        From `logs.truth`.
    cfg : dict

    Returns
    -------
    speeds : [rotors] or None
        Hz, corrected with the fitted scale if that worked. The median over all airborne seconds if
        none is still; None if there are none.
    n_still : int
        Number of still seconds.
    scale : dict
        From `erpm.fit`.
    """
    t, speeds = reference
    scale = erpm.fit(motion, t, speeds)
    if scale["ok"]:
        speeds = speeds * scale["scale"]
    seconds = [speeds[(t >= a) & (t < a + 1)] for a in np.arange(t[0], t[-1] - 1, 1.0)]
    airborne = [s for s in seconds if len(s) and (s > cfg["min_rotor_hz"]).all()]
    still = [s for s in airborne if np.median(s.std(0)) <= cfg["still_hz"]]
    if not airborne:
        return None, 0, scale
    return np.median(np.concatenate(still or airborne), 0), len(still), scale


def clear_of_weak_bands(f, frame_rate, cfg):
    """True where a rotor speed, Hz, is easy to see at a frame rate.

    That is, inside the search range and at least `cfg["guard"]` times the frame rate away from
    every multiple of the frame rate.
    """
    f = np.asarray(f, float)
    away = distance_to_multiple(f, frame_rate) >= cfg["guard"] * frame_rate
    return away & (f > cfg["fmin"]) & (f < cfg["fmax"])


def clear_ranges(frame_rate, cfg):
    """The speeds that `clear_of_weak_bands` accepts, as a list of (low, high) in Hz."""
    guard = cfg["guard"] * frame_rate
    ranges = []
    for k in range(int(cfg["fmax"] // frame_rate) + 1):
        low = max(k * frame_rate + guard, cfg["fmin"])
        high = min((k + 1) * frame_rate - guard, cfg["fmax"])
        if low < high:
            ranges.append((low, high))
    return ranges


def choose_frame_rate(speeds, cfg, frame_rates=(120.0, 100.0)):
    """First frame rate that leaves at least two rotors clear of the weak bands.

    Returns (frame rate or None, {frame rate: number of clear rotors}).
    """
    n_clear = {r: int(clear_of_weak_bands(speeds, r, cfg).sum()) for r in frame_rates}
    return next((r for r in frame_rates if n_clear[r] >= 2), None), n_clear


def check(folder, cfg):
    """Print the settings, problems and advice for every video and log in a folder."""
    videos = videofile.find(folder)
    for path in videos:
        _check_video(path, cfg)
    found = logs.decode(folder, os.path.join(folder, "rstach_results", "decoded"))
    for log in found:
        _check_log(log, cfg)
    if not videos and not found:
        print("no videos or logs found in", folder)
    return 0


def _check_video(path, cfg):
    name = os.path.basename(path)
    try:
        problems, warnings, facts = videofile.judge(videofile.read_metadata(path), cfg)
    except StopRun as e:
        print(f"{name}\n   PROBLEM {e}")
        return
    print(f"{name}: " + ", ".join(facts))
    for text in problems:
        print("   PROBLEM", text)
    for text in warnings:
        print("   note   ", text)


def _check_log(log, cfg):
    try:
        motion = logs.motion(log)
    except UnusableLog as e:
        print(f"{log['name']}: PROBLEM {e}")
        return
    print(
        f"{log['name']}: {motion['duration']:.1f} s at {motion['rate']:.0f} Hz, "
        f"eRPM {'yes' if motion['has_erpm'] else 'NO'}, "
        f"motor_poles {log['header'].get('motor_poles', 'unknown')}"
    )
    for text in logs.advice(log, motion):
        print("   note   ", text)
    n_poles, _ = logs.poles(log, cfg)
    reference = logs.truth(log, n_poles or 14) if motion["has_erpm"] else None
    if reference is None:
        return
    if n_poles:  # without it the speeds are not known well enough for advice
        _print_hover(motion, reference, cfg)
    _print_stillness(reference, n_poles, cfg)


def _print_hover(motion, reference, cfg):
    speeds, n_still, scale = hover_speeds(motion, reference, cfg)
    if speeds is not None:
        if n_still:
            basis = f"median of {n_still} still seconds"
        else:
            basis = "NO still second: median of the whole flight"
        print(f"   hover   rotors at {', '.join(f'{x:.0f}' for x in speeds)} Hz ({basis})")
        frame_rate, n_clear = choose_frame_rate(speeds, cfg)
        if frame_rate is None:
            choice = "Change the ballast: neither rate leaves two rotors clear"
        elif frame_rate == 120:
            choice = "Use 120 fps"
        else:
            choice = (
                f"Use {frame_rate:.0f} fps, if the aircraft offers it, and calibrate the readout "
                "for that mode"
            )
        counts = []
        for rate, n in n_clear.items():
            ranges = ", ".join(f"{low:.0f}-{high:.0f}" for low, high in clear_ranges(rate, cfg))
            counts.append(f"{n} of {len(speeds)} at {rate:.0f} fps ({ranges or 'none'} Hz)")
        print(f"   camera  rotors clear of the weak bands: {', '.join(counts)}. {choice}")
    if "scale" in scale:
        lo, hi = cfg["go_scale_lo"], cfg["go_scale_hi"]
        inside = lo <= min(scale["scale"]) and max(scale["scale"]) <= hi
        text = ", ".join(f"{x:.4f}" for x in scale["scale"])
        text += f" ({'inside' if inside else 'OUTSIDE'} {lo}-{hi})"
    else:
        text = "not measured"
    print(f"   scale   {text}" + ("" if scale["ok"] else "  PROBLEM " + scale["why"]))


def _print_stillness(reference, n_poles, cfg):
    t, speeds = reference
    counts = []
    for length in (0.5, 1.0):
        windows = [
            speeds[(t >= a) & (t < a + length)] for a in np.arange(t[0], t[-1] - length, length)
        ]
        spreads = [np.median(w.std(0)) for w in windows if (w > cfg["min_rotor_hz"]).all()]
        if spreads:
            n_still = (np.array(spreads) <= cfg["still_hz"]).sum()
            counts.append(
                f"{n_still} of {len(spreads)} windows of {length:g} s "
                f"(median spread {np.median(spreads):.1f} Hz)"
            )
    if not counts:
        print("   rotors  never all spinning")
        return
    airborne = speeds[(speeds > cfg["min_rotor_hz"]).all(1)]
    print(
        f"   rotors  median {np.median(airborne):.0f} Hz{'' if n_poles else ' IF 14 poles'}; "
        f"still enough (spread at or below {cfg['still_hz']:g} Hz): {', '.join(counts)}"
    )
