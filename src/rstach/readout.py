"""Rolling-shutter readout time: two propeller-free calibrations and one rule for choosing.

shake
    The camera is shaken by hand with the propellers off while the blackbox records. Rows are
    exposed one after another, so the rotation rate seen by row s (from -1/2 to 1/2) is w(t + s Tr).
    To first order the row slope of the rate is b(t) = Tr dw/dt, and Tr is the regression of b on
    the gyro's angular acceleration.
led
    A light flashing at a known rate F fills the view. Row y of frame i is lit with phase
    2 pi F (i/fps + y Tr/h), so the bands across one frame count F Tr cycles, and their drift from
    frame to frame gives the reading direction.

Everywhere, a positive readout time means that row 0 (top) is read first. Neither calibration can
see a rotor speed: eRPM is never loaded here.
"""

import json
import os
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .numerics import interp_columns
from .sync import video_to_log

LO, HI = 2.0, 12.0  # band of the hand shake, Hz


# ---- hand shake


def shake(t_video, rate, row_slope, motion, sync, lo=LO, hi=HI):
    """Readout time from hand shaking, or from the slow motion of any flight.

    Parameters
    ----------
    t_video, rate, row_slope : arrays
        From `egomotion.rates`.
    motion : dict
        From `logs.motion`.
    sync : dict
        An accepted match from `sync.match`.
    lo, hi : float
        Band used, Hz.

    Returns
    -------
    dict or None
        readout, se : signed readout time and its standard error, s
        r2 : share of the row slope explained
        per_axis : the three single-axis values, s
        accel_rms : rad/s^2
        seconds : length used

        None if there is less than 3 s of data.
    """
    start, end = sync["video_span"]
    used = (t_video > start + 0.3) & (t_video < end - 0.3)
    fps = 1 / np.median(np.diff(t_video))
    hi = min(hi, 0.35 * fps, 0.35 * motion["rate"])
    # The fitted matrix, not the nearest rotation: an error in the focal length then cancels.
    gyro = np.radians(motion["gyro"]) @ np.asarray(sync["matrix"]).T
    band = butter(2, [lo, hi], "band", fs=motion["rate"], output="sos")
    accel = np.gradient(sosfiltfilt(band, gyro, axis=0), motion["t"], axis=0)
    A = interp_columns(video_to_log(sync, t_video), motion["t"], accel)[used]
    band = butter(2, [lo, hi], "band", fs=fps, output="sos")
    B = sosfiltfilt(band, row_slope, axis=0)[used]
    if len(A) < 3 * fps:
        return None
    # Weight the axes by their own noise.
    residual = B - A * ((A * B).sum() / (A * A).sum())
    noise = np.sqrt(np.median(residual**2, 0)) + 1e-9
    A, B = A / noise, B / noise
    seconds = t_video[used][-1] - t_video[used][0]
    n = max(6, int(seconds / 1.0))
    blocks = np.array_split(np.arange(len(A)), n)
    xy = np.array([(A[i] * B[i]).sum(0) for i in blocks])
    xx = np.array([(A[i] * A[i]).sum(0) for i in blocks])
    yy = np.array([(B[i] * B[i]).sum(0) for i in blocks])
    w = np.ones(n)
    for _ in range(4):  # down-weight one-second blocks that disagree
        readout = (w[:, None] * xy).sum() / (w[:, None] * xx).sum()
        e = (yy - 2 * readout * xy + readout * readout * xx).sum(1)
        w = 1 / np.maximum(e, np.median(e))
    rng = np.random.default_rng(0)
    draw = rng.integers(0, n, (400, n))
    top = (w[draw][..., None] * xy[draw]).sum((1, 2))
    bootstrap = top / (w[draw][..., None] * xx[draw]).sum((1, 2))
    per_axis = (w[:, None] * xy).sum(0) / (w[:, None] * xx).sum(0)
    return dict(
        readout=float(readout),
        se=float(bootstrap.std()),
        r2=float(1 - (w * e).sum() / (w[:, None] * yy).sum()),
        per_axis=[float(v) for v in per_axis],
        accel_rms=float(np.sqrt((accel**2).sum(1).mean())),
        seconds=float(seconds),
    )


# ---- flashing light


def suggest(fps):
    """Light frequency, Hz, near 1 kHz whose bands drift by a quarter cycle per frame.

    The reading direction is then clearest.
    """
    return round((round(1000 / fps - 0.25) + 0.25) * fps)


def led(profiles, fps, light_hz, tolerance=0.005):
    """Readout time from the bands that a flashing light leaves in the picture.

    Parameters
    ----------
    profiles : [frames, rows]
        Mean brightness of each image row.
    fps : float
        Frame rate, Hz.
    light_hz : float
        Flash frequency, Hz, true to within the share `tolerance`.

    Returns
    -------
    dict or None
        readout, se : signed readout time and its standard error, s
        cycles : bands per frame height
        sign_known : whether the reading direction is resolved
        sign : how, or why not
        drift : of the bands, cycles per frame

        None if there are no clear bands.
    """
    P = np.asarray(profiles, float)
    P = P / np.maximum(P.mean(0), 1e-6)  # remove the fixed shading
    P = P - P.mean(1, keepdims=True)
    n, h = P.shape
    trial = np.arange(0.5, min(60, h / 6), 0.02)  # cycles per image height
    y = np.arange(h) / h - 0.5
    X = (P * np.hanning(h)) @ np.exp(-2j * np.pi * np.outer(y, trial))
    power = (np.abs(X) ** 2).sum(0)
    if power.max() < 20 * np.median(power):
        return None
    best = int(power.argmax())
    cycles = trial[best]
    z = X[:, best]
    drift = np.angle((z[1:] * np.conj(z[:-1])).sum()) / (2 * np.pi)
    sign, how = _reading_direction(drift, fps, light_hz, tolerance)
    # The spread over eight parts of the clip gives the error.
    parts = [trial[np.argmax(p.sum(0))] for p in np.array_split(np.abs(X) ** 2, 8)]
    return dict(
        readout=float((sign or 1) * cycles / light_hz),
        se=float(max(np.std(parts) / np.sqrt(8), 0.01) / light_hz),
        cycles=float(cycles),
        sign_known=bool(sign),
        sign=how,
        drift=float(drift),
    )


def _reading_direction(drift, fps, light_hz, tolerance):
    """(1: top row first, -1: bottom row first, 0: not known; explanation) from the bands' drift."""
    expected = (light_hz / fps + 0.5) % 1 - 0.5  # cycles per frame
    tol = max(0.03, light_hz * tolerance / fps)
    if min(abs(expected), 0.5 - abs(expected)) < 1.5 * tol:
        return 0, f"direction not resolved: flash the light at {suggest(fps)} Hz instead"
    # Brightness is about cos(2 pi F (i/fps + s Tr)). For Tr < 0 the component with positive spatial
    # frequency runs backwards in time.
    top_first = abs(np.angle(np.exp(2j * np.pi * (drift - expected))))
    bottom_first = abs(np.angle(np.exp(2j * np.pi * (drift + expected))))
    if min(top_first, bottom_first) > 2 * np.pi * tol:
        return 0, (
            f"bands drift by {drift:+.3f} cycles per frame, expected +/-{abs(expected):.3f}: "
            "the light frequency is not what you typed"
        )
    return (1 if top_first < bottom_first else -1), "from the drift of the bands"


# ---- calibration file


def mode(w, h, fps):
    """Name of a video mode, such as 3840x2160@120. A calibration holds for one mode."""
    return f"{w}x{h}@{round(fps)}"


def load(paths):
    """(contents, path) of the first calibration file that exists, or ({}, None)."""
    for path in paths:
        if path and os.path.exists(path):
            with open(path) as f:
                return json.load(f), path
    return {}, None


def save(path, key, entry):
    """Store the calibration `entry` of video mode `key`, keeping the file's other modes."""
    calibration = load([path])[0]
    calibration[key] = entry | dict(saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "w") as f:
        json.dump(calibration, f, indent=1)


def choose(calibration, key, user, in_file, in_flight, uncalibrated=False):
    """Decide which readout time to use.

    The command line or the calibration decides. The file's own value and the value measured from
    the slow motion in flight are only compared with it.

    Parameters
    ----------
    calibration : dict
        Contents of the calibration file.
    key : str
        Video mode, from `mode`.
    user : float or None
        Signed value from the command line, s.
    in_file : float or None
        Unsigned value from the video's metadata, s.
    in_flight : dict or None
        Result of `shake` on the flight itself.
    uncalibrated : bool
        Fall back on `in_file` and `in_flight` when there is no calibration.

    Returns
    -------
    (readout, source, warnings)
        Signed readout time, s, or None if there is no value to trust.
    """
    if user is not None:
        readout, source = user, "given on the command line"
    elif key in calibration:
        entry = calibration[key]
        readout = entry["readout_ms"] * 1e-3
        source = f"calibration ({entry['method']}, +/-{entry['se_ms']:.2f} ms)"
    elif uncalibrated and (in_file or in_flight):
        if in_file and in_flight:
            readout = np.sign(in_flight["readout"]) * in_file
        else:
            readout = in_file or in_flight["readout"]
        source = "UNCALIBRATED, " + ("video metadata" if in_file else "in-flight gyro")
    else:
        reason = (
            f"no readout calibration for {key}: run 'rstach calibrate' on a calibration clip in "
            "this video mode"
        )
        return None, "none", [reason]
    warnings = []
    if in_file and abs(abs(readout) - in_file) > 1e-3:
        warnings.append(
            f"readout used ({1e3 * readout:.2f} ms) differs from the file's own value "
            f"({1e3 * in_file:.2f} ms) by more than 1 ms"
        )
    if in_flight and in_flight["se"] < 0.7e-3:
        limit = max(1.5e-3, 3 * in_flight["se"])
        if abs(in_flight["readout"] - readout) > limit:
            warnings.append(
                f"readout used ({1e3 * readout:.2f} ms) disagrees with the slow motion in this "
                f"flight ({1e3 * in_flight['readout']:.2f} +/- {1e3 * in_flight['se']:.2f} ms)"
            )
    return readout, source, warnings
