"""`rstach calibrate`: measure the readout time of one video mode and store it."""

import os

from . import logs, readout, sync, track, videofile
from .errors import StopRun, UnusableLog


def calibrate(kind, video, log, out, cfg, hz=None):
    """Measure the readout time from a calibration clip.

    Parameters
    ----------
    kind : {'shake', 'led'}
    video : str
        Path of the clip.
    log : str or None
        Blackbox log of the shake.
    out : str or None
        Calibration file; default `calibration.json` beside the clip.
    cfg : dict
    hz : float, optional
        Flash frequency of the light.

    Raises
    ------
    StopRun
        If the clip does not give a value to trust. Nothing is saved then.
    """
    beside_video = os.path.dirname(os.path.abspath(video))
    out = out or os.path.join(beside_video, "calibration.json")
    meta = videofile.read_metadata(video)
    mode = readout.mode(meta["width"], meta["height"], meta["fps"])
    print(f"{os.path.basename(video)}: mode {mode}")
    problems, _, facts = videofile.judge(meta, cfg)
    print("  " + ", ".join(facts))
    if problems:
        raise StopRun("; ".join(problems))
    if kind == "shake":
        cache = os.path.join(beside_video, "rstach_cache")
        value, se, detail = _measure_shake(video, log, cache, cfg)
    else:
        value, se, detail = _measure_led(video, meta["fps"], hz)
    value_ms, se_ms, frame_ms = 1e3 * value, 1e3 * se, 1e3 / meta["fps"]
    if abs(value_ms) > frame_ms * 1.02:
        raise StopRun(
            f"measured {value_ms:.2f} ms, longer than one frame ({frame_ms:.2f} ms), "
            "which is impossible"
        )
    first_row = "top" if value_ms > 0 else "bottom"
    print(
        f"  readout {value_ms:+.2f} ms, standard error {se_ms:.2f} ms ({first_row} row first). "
        f"{detail}"
    )
    entry = dict(
        readout_ms=value_ms,
        se_ms=se_ms,
        method=kind,
        clip=os.path.basename(video),
        detail=detail,
    )
    _compare(entry, meta["dji"].get("readout_s"), readout.load([out])[0].get(mode))
    readout.save(out, mode, entry)
    print(f"  saved in {out}")
    return 0


def _measure_shake(video, log, cache, cfg):
    """(readout, standard error, details), in s, from a hand shake."""
    candidates = logs.decode_one(log, os.path.join(cache, "decoded"))
    if not candidates:
        raise StopRun(f"{log} holds no usable log")
    _, _, (t, rate, row_slope), _ = videofile.prepare(video, cfg, cache)
    best = None
    for candidate in candidates:
        try:
            motion = logs.motion(candidate)
        except UnusableLog:
            continue
        match = sync.match(t, rate, motion, cfg)
        if best is None or (match["ok"], match["r2"]) > (best[0]["ok"], best[0]["r2"]):
            best = match, motion
    if best is None:
        raise StopRun("the clip does not match the log: no readable log")
    match, motion = best
    if not match["ok"]:
        raise StopRun("the clip does not match the log: " + "; ".join(match["why"]))
    _, fast_gain, suspicious = sync.stabilized(t, rate, motion, match)
    if suspicious:
        raise StopRun(
            f"image motion looks stabilized (it follows {100 * fast_gain:.0f}% of the fast "
            "rotation): turn stabilization off"
        )
    r = readout.shake(t, rate, row_slope, motion, match)
    if r is None or r["se"] > cfg["readout_max_se_ms"] * 1e-3 or r["r2"] < 0.4:
        found = ""
        if r:
            found = f" ({1e3 * r['readout']:.2f} +/- {1e3 * r['se']:.2f} ms, R2 {r['r2']:.2f})"
        raise StopRun(
            f"too weak to trust{found}: shake faster and for longer, 3 m or more from a well-lit "
            "textured scene"
        )
    per_axis = ", ".join(f"{1e3 * v:.2f}" for v in r["per_axis"])
    return r["readout"], r["se"], f"R2 {r['r2']:.2f}, by axis {per_axis} ms"


def _measure_led(video, fps, hz):
    """(readout, standard error, details), in s, from a flashing light."""
    if not hz:
        raise StopRun("give the light's frequency with --hz")
    r = readout.led(track.row_profiles(video), fps, hz)
    if r is None:
        raise StopRun(
            "no clear bands: use a faster shutter, a brighter light, and fill the view evenly"
        )
    if not r["sign_known"]:
        raise StopRun(r["sign"])
    detail = f"{r['cycles']:.2f} bands per frame height, direction {r['sign']}"
    return r["readout"], r["se"], detail


def _compare(entry, in_file, earlier):
    """Print how a new calibration compares with the video file and with an earlier calibration.

    Both values are added to `entry`. `in_file` is in s, or None; `earlier` is a stored entry or
    None.
    """
    value_ms = entry["readout_ms"]
    if in_file:
        entry["file_metadata_ms"] = 1e3 * in_file
        d = abs(abs(value_ms) - 1e3 * in_file)
        verdict = "agrees" if d <= 1 else f"DIFFERS by {d:.2f} ms. Find out why before flying"
        print(f"  the file itself says {1e3 * in_file:.2f} ms: {verdict}")
    if earlier:
        d = abs(earlier["readout_ms"] - value_ms)
        verdict = "consistent" if d < 1 else f"DIFFERS by {d:.2f} ms. Repeat both"
        print(
            f"  earlier calibration ({earlier['method']}, {earlier['clip']}): "
            f"{earlier['readout_ms']:+.2f} ms, {verdict}"
        )
        entry["previous"] = {k: earlier[k] for k in ("readout_ms", "se_ms", "method", "clip")}
