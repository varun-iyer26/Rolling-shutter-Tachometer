"""The go/no-go rule of docs/flight_test.md, applied to the score of one flight."""


def marks(windows, rows, scale, cfg):
    """The numbers the rule uses, from the first `cfg["go_windows"]` still windows in time order.

    Parameters
    ----------
    windows, rows
        Estimates, and rows from `score.score` after `score.guided`.
    scale : dict
        From `erpm.fit`.

    Returns
    -------
    dict
        still : number of still windows in the flight
        used : how many of them count
        ten : right or not in each of the first 10
        guided : how many show the logged line
        blind : how many were found from video alone
        scale : factor of each rotor, or None
    """
    still = [i for i, r in enumerate(rows) if r["scored"] and r["still"]]
    used = still[: cfg["go_windows"]]

    def right(i):
        error = rows[i].get("err_nearest")
        return bool(windows[i].called and abs(error) < cfg["tolerance_hz"])

    return dict(
        still=len(still),
        used=len(used),
        ten=[right(i) for i in still[:10]],
        guided=sum(rows[i].get("guided_beats", False) for i in used),
        blind=sum(right(i) for i in used),
        scale=[float(x) for x in scale["scale"]] if "scale" in scale else None,
    )


def verdict(summary, problems, cfg):
    """Apply the rule.

    Parameters
    ----------
    summary : dict
        From `score.score`, with `marks` and `scale` added.
    problems : list of str
        Anything that makes the flight invalid.

    Returns
    -------
    (str, str)
        GO, CHANGE, NO-GO, REPEAT or INVALID, and the reason.
    """
    if problems:
        return "INVALID", "; ".join(problems)
    m, n = summary["marks"], cfg["go_windows"]
    if m["still"] < n:
        return "INVALID", (
            f"mark 1: {m['still']} one-second windows with rotor speed spread at or below "
            f"{cfg['still_hz']:g} Hz, {n} needed. Hold the throttle stick still for longer"
        )
    scale = summary["scale"]
    if m["scale"] is None or not scale["ok"]:
        return "INVALID", (
            "mark 2: the scale of the logged rotor speed could not be measured "
            f"({scale.get('why', '')})"
        )
    lo, hi = min(m["scale"]), max(m["scale"])
    if lo < cfg["go_scale_lo"] or hi > cfg["go_scale_hi"]:
        return "INVALID", (
            f"mark 2: logged rotor speed needs a factor of {lo:.3f} to {hi:.3f}, outside "
            f"{cfg['go_scale_lo']:.3f}-{cfg['go_scale_hi']:.3f}. Check motor_poles"
        )
    counts = (
        f"{m['guided']} of {n} still windows show the logged line (mark 3 needs "
        f"{cfg['go_guided']}); {m['blind']} of {n} found from video alone (mark 4 needs "
        f"{cfg['go_blind']})"
    )
    if m["guided"] < cfg["go_guided"]:
        return "NO-GO", (
            f"{counts}. Little rotor vibration reaches the picture: suspect the camera mount"
        )
    if m["blind"] < cfg["go_change"]:
        return "NO-GO", f"{counts}. No claim of a video-only estimate"
    if m["blind"] < cfg["go_blind"]:
        return "CHANGE", f"{counts}. Change settings and fly again"
    controls = (("time-shift", "p_shift_err"), ("shuffled-window", "p_shuffle_err"))
    failed = [
        f"{name} control p = {summary.get(key, 1.0):.3f}"
        for name, key in controls
        if summary.get(key, 1.0) > cfg["go_max_p"]
    ]
    if failed:
        return "REPEAT", (
            f"{counts}. {'; '.join(failed)}: the estimates do not follow this flight's changes of "
            "speed, so a fixed line is not ruled out. Fly the heavier hover"
        )
    return "GO", f"{counts}. Both controls beaten"
