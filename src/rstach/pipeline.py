"""`rstach run`: from a folder of videos and logs to estimates, scores and figures.

The order of the steps keeps the reference away from the estimator:

1. Read the motion (gyro) of every log. Rotor speeds are not loaded.
2. For each video: track features, match the video to a log by slow rotation, choose the readout
   time, estimate rotor speed from the video alone, and write the estimates.
3. Hash all estimate files.
4. Only then read the logged rotor speeds, score the estimates and draw the figures.
"""

import glob
import hashlib
import os
import platform
import time
from dataclasses import dataclass, field

import numpy as np

from . import (
    __version__,
    baselines,
    erpm,
    figures,
    logs,
    method,
    readout,
    report,
    score,
    sync,
    verdict,
    videofile,
)
from .check import clear_of_weak_bands
from .data import VideoData
from .errors import StopRun, UnusableLog


@dataclass
class Flight:
    """One video on its way through the pipeline."""

    path: str
    record: dict
    """Everything that is written to results.json."""
    video: VideoData | None = None
    rates: tuple | None = None
    """(t, rate) from `egomotion.rates`."""
    log: dict | None = None
    """The best-matching log with its `motion`, even if the match was refused. `record["log"]` holds
    the name of a log only if the match was accepted."""
    estimator: object = None
    windows: list | None = None
    """Estimates, or None if the video could not be analyzed."""
    baselines: dict = field(default_factory=dict)
    reference: tuple | None = None
    """(t, rotor speeds) used for scoring, after the scale correction."""
    rows: list | None = None
    """Score of every window."""

    @property
    def name(self):
        return self.record["video"]

    @property
    def problems(self):
        return self.record["problems"]

    @property
    def warnings(self):
        return self.record["warnings"]


def run(
    folder,
    out,
    cfg,
    spec,
    readout_ms=None,
    focal=None,
    video_only=False,
    calibration=None,
    uncalibrated=False,
):
    """Process every video and log in a folder.

    Parameters
    ----------
    folder : str
    out : str or None
        Results folder; default `<folder>/rstach_results`.
    cfg : dict
        Settings, see config.py.
    spec : str
        Estimator, see `method.load`.
    readout_ms : float, optional
        Signed readout time, ms, to use instead of a calibration.
    focal : float, optional
        Focal length, px, at full video width.
    video_only : bool
        Never open the logs.
    calibration : str, optional
        Calibration file. By default it is looked for in the folder, its sub-folder `calibration`
        and a folder `calibration` beside it.
    uncalibrated : bool
        Without a calibration, use the readout time stated in the file and mark the result INVALID.

    Raises
    ------
    StopRun
        If there is nothing to process or the calibration file is missing.
    """
    started = time.time()
    if not os.path.isdir(folder):
        raise StopRun(f"no such folder: {folder}")
    out = out or os.path.join(folder, "rstach_results")
    for sub in ("", "estimates", "figures", "cache"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    paths = videofile.find(folder, out)
    if not paths:
        raise StopRun(f"no .mp4 or .mov files in {folder}")
    estimator = method.load(spec)
    print(f"RSTach {__version__}, estimator: {estimator.name} {estimator.version}")
    calibrated_modes = _load_calibration(folder, calibration)
    available_logs = [] if video_only else _load_motion(folder, os.path.join(out, "decoded"))

    flights = []
    for path, name in zip(paths, _unique_names(paths)):
        print(f"Video {name}")
        flight = Flight(path, _new_record(name, path))
        flights.append(flight)
        rates, meta = _measure_video(flight, cfg, os.path.join(out, "cache"), focal)
        if meta is None:
            continue
        in_flight = _match_log(flight, available_logs, rates, cfg) if available_logs else None
        user = readout_ms * 1e-3 if readout_ms is not None else None
        if not _set_readout(flight, meta, calibrated_modes, user, in_flight, uncalibrated):
            continue
        _estimate(flight, spec, cfg)
        _write_estimates(flight, os.path.join(out, "estimates"))
    _hash_estimates(flights, os.path.join(out, "estimates"))

    # The estimates are fixed from here on, and the rotor speeds may be read.
    for flight in flights:
        if flight.windows is not None:
            _score(flight, cfg)
        _judge(flight, bool(available_logs), cfg)
        _draw(flight, os.path.join(out, "figures"), cfg)
    across = _across_flights(flights, cfg)

    figures.overall(
        os.path.join(out, "figures", "all_flights"), _valid_calls(flights), cfg["tolerance_hz"]
    )
    report.write_windows(os.path.join(out, "windows.csv"), flights)
    report.write_summary(os.path.join(out, "summary.csv"), flights)
    results = dict(
        **across,
        version=__version__,
        method=dict(
            name=estimator.name,
            version=estimator.version,
            spec=spec,
            source_sha256=estimator.source_sha256,
        ),
        package_sha256=_package_hash(),
        config=cfg,
        python=platform.python_version(),
        machine=platform.platform(),
        seconds=time.time() - started,
        videos=[flight.record for flight in flights],
    )
    report.write_json(os.path.join(out, "results.json"), results)
    text = report.summary_text(flights, estimator, across, cfg)
    with open(os.path.join(out, "SUMMARY.txt"), "w") as f:
        f.write(text)
    print("\n" + text + f"\nResults in {out} ({time.time() - started:.0f} s)")
    return 0


# ---- set-up


def _unique_names(paths):
    """File names without extension; a number is added where two videos share a name."""
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    return [n if names.count(n) == 1 else f"{n}_{i}" for i, n in enumerate(names)]


def _new_record(name, path):
    return dict(
        video=name,
        file=os.path.basename(path),
        problems=[],
        warnings=[],
        sync=None,
        log=None,
        score={},
    )


def _load_calibration(folder, given):
    """Contents of the calibration file, {video mode: entry}."""
    beside = os.path.dirname(os.path.abspath(folder))
    modes, path = readout.load(
        [
            given,
            os.path.join(folder, "calibration.json"),
            os.path.join(folder, "calibration", "calibration.json"),
            os.path.join(beside, "calibration", "calibration.json"),
        ]
    )
    if given and not path:
        raise StopRun(f"no such file: {given}")
    print("Readout calibration: " + (f"{path} ({', '.join(modes)})" if modes else "none found"))
    return modes


def _load_motion(folder, work):
    """All usable logs of a folder, with `motion` added. The rotor speeds are not loaded."""
    print("Logs")
    usable = []
    for log in logs.decode(folder, work):
        try:
            log["motion"] = logs.motion(log)
            usable.append(log)
        except UnusableLog as e:
            print(f"  {log['name']}: skipped, {e}")
    if not usable:
        print("  none found: estimates will be made but not scored")
    return usable


# ---- one video, without its rotor speeds


def _measure_video(flight, cfg, cache, focal):
    """Judge the settings, track the features and store the video data in `flight`.

    Returns the output of `egomotion.rates` and the file's metadata, or (None, None) if the file
    cannot be read.
    """
    record = flight.record
    try:
        meta = videofile.read_metadata(flight.path)
    except StopRun as e:
        flight.problems.append(str(e))
        return None, None
    problems, warnings, facts = videofile.judge(meta, cfg)
    flight.problems.extend(problems)
    flight.warnings.extend(warnings)
    record["facts"] = facts
    print("  " + ", ".join(facts))
    meta, V, rates, tracks = videofile.prepare(flight.path, cfg, cache, focal)
    flight.video, flight.rates = V, rates[:2]
    n_listed = len(meta["pts"])
    if abs(tracks["n_frames"] - n_listed) > 2 and not cfg["max_seconds"]:
        flight.warnings.append(f"decoded {tracks['n_frames']} frames, the file lists {n_listed}")
    density = len(tracks["T"]) / max(V.n_frames - 1, 1)
    brightness = float(np.median(tracks["luma"])) if len(tracks["luma"]) else 0.0
    record.update(
        fps=float(V.fps),
        width=meta["width"],
        height=meta["height"],
        duration=float(V.t[-1]),
        exposure_s=meta["dji"].get("exposure_s"),
        lens=V.lens,
        track_seconds=tracks["secs"],
        points_per_pair=density,
        luma=brightness,
    )
    speed = ""
    if not tracks["cached"]:
        speed = f", tracked at {V.n_frames / tracks['secs']:.0f} frames per second"
    print(f"  {density:.0f} points per frame pair{speed}")
    if density < 120:
        flight.warnings.append(
            f"only {density:.0f} tracked points per frame pair: scene too plain, dark or blurred"
        )
    if not 40 < brightness < 215:
        flight.warnings.append(f"mean brightness {brightness:.0f} of 255")
    return rates, meta


def _match_log(flight, available_logs, rates, cfg):
    """Find the log of this video by slow rotation.

    Returns the readout time measured from the slow motion of this flight (see `readout.shake`), or
    None if no log matched.
    """
    record = flight.record
    t, rate, row_slope = rates
    matches = [(sync.match(t, rate, log["motion"], cfg), log) for log in available_logs]
    matches.sort(key=lambda m: (-m[0]["ok"], -m[0]["r2"]))
    match, log = matches[0]
    record["sync_all"] = [dict(log=x["name"], r2=m["r2"], ok=m["ok"]) for m, x in matches]
    if sum(m["ok"] for m, _ in matches) > 1:
        flight.warnings.append("more than one log matches this video; the best was taken")
    record["sync"], flight.log = match, log
    if not match["ok"]:
        print(f"  NOT matched to any log. Closest {log['name']}: " + "; ".join(match["why"]))
        return None
    record["log"] = log["name"]
    print(
        f"  matched to {log['name']}: R2 {match['r2']:.3f}, next best {match['second']:.2f}, "
        f"offset {match['offset']:+.3f} s +/- {1e3 * match['offset_se']:.1f} ms, "
        f"clock {1e6 * match['drift']:+.0f} ppm"
    )
    slow_gain, fast_gain, suspicious = sync.stabilized(t, rate, log["motion"], match)
    record["rotation_gain"] = [slow_gain, fast_gain]
    if suspicious:
        flight.problems.append(
            f"image motion looks stabilized: it follows only {100 * fast_gain:.0f}% of the gyro's "
            "2-8 Hz rotation"
        )
    in_flight = readout.shake(t, rate, row_slope, log["motion"], match)
    record["readout_in_flight"] = None
    if in_flight:
        record["readout_in_flight"] = {k: in_flight[k] for k in ("readout", "se", "r2")}
    flight.warnings.extend(logs.advice(log, log["motion"]))
    return in_flight


def _set_readout(flight, meta, calibrated_modes, user, in_flight, uncalibrated):
    """Give the video data a readout time; returns False if there is none to trust."""
    mode = readout.mode(meta["width"], meta["height"], meta["fps"])
    in_file = meta["dji"].get("readout_s")
    value, source, warnings = readout.choose(
        calibrated_modes, mode, user, in_file, in_flight, uncalibrated
    )
    flight.record.update(
        mode=mode,
        readout_ms=1e3 * value if value else None,
        readout_source=source,
        readout_in_file_ms=1e3 * in_file if in_file is not None else None,
    )
    if value is None:
        flight.problems.extend(warnings)
        print("  REFUSED: " + warnings[0])
        return False
    flight.warnings.extend(warnings)
    if source.startswith("UNCALIBRATED"):
        flight.problems.append("readout time not calibrated")
    flight.video.readout, flight.video.readout_source = value, source
    comparison = ""
    if in_flight:
        comparison = (
            f"; in-flight check {1e3 * in_flight['readout']:+.2f} "
            f"+/- {1e3 * in_flight['se']:.2f} ms"
        )
    print(f"  readout {1e3 * value:+.2f} ms, {source}{comparison}")
    return True


def _estimate(flight, spec, cfg):
    """Run the estimator and the baselines on the video data alone."""
    started = time.time()
    # A new estimator for each video, because scoring looks up its stored blocks later.
    flight.estimator = method.load(spec)
    windows = flight.estimator.estimate(flight.video, dict(cfg), log=lambda *a: None)
    flight.windows = windows
    flight.record["method_info"] = getattr(flight.estimator, "info", {})
    flight.record["estimate_seconds"] = time.time() - started
    if not cfg["skip_baselines"]:
        flight.baselines["constant tone"] = baselines.constant_tone(flight.video, cfg)
        flight.baselines["row bands"] = baselines.BandSpectrum().estimate(flight.video, cfg)
        _add_audio_baseline(flight, cfg)
    n_called = sum(w.called for w in windows)
    print(f"  {n_called} of {len(windows)} windows called from video alone")


def _add_audio_baseline(flight, cfg):
    """Analyze the sound file beside the video, if there is one."""
    path, starts_at = baselines.find_audio(flight.path)
    if not path:
        return
    windows, tol = flight.windows, cfg["tolerance_hz"]
    try:
        spans = [(w.t0 - starts_at, w.t1 - starts_at) for w in windows]
        heard = baselines.audio(*baselines.read_audio(path), spans, cfg, blades=cfg["blades"])
        for w, h in zip(windows, heard):
            h.t0, h.t1 = w.t0, w.t1
        flight.baselines["audio"] = heard
        agree = [
            abs(w.f - h.f) < tol for w, h in zip(windows, heard) if w.called and np.isfinite(h.f)
        ]
        flight.record["audio_agreement"] = [int(sum(agree)), len(agree)]
    except Exception as e:  # a bad recording must not stop the video analysis
        flight.warnings.append(f"sound file not used: {e}")


def _write_estimates(flight, folder):
    stem = os.path.join(folder, flight.name)
    report.write_baselines(stem + "_baselines.csv", flight.baselines)
    report.write_estimates(stem + ".csv", flight.windows)


def _hash_estimates(flights, folder):
    """Write SHA256SUMS, which shows later that no estimate changed after the logs were opened."""
    lines = []
    for flight in flights:
        if flight.windows is None:
            continue
        for name in (flight.name + ".csv", flight.name + "_baselines.csv"):
            with open(os.path.join(folder, name), "rb") as f:
                lines.append(f"{hashlib.sha256(f.read()).hexdigest()}  {name}")
    with open(os.path.join(folder, "SHA256SUMS"), "w") as f:
        f.write("\n".join(lines) + "\n")


# ---- scoring


def _score(flight, cfg):
    """Read the logged rotor speeds and score the estimates; does nothing without a matched log."""
    record = flight.record
    if not record["log"]:
        return
    log, match = flight.log, record["sync"]
    n_poles, source = logs.poles(log, cfg)
    record["motor_poles"], record["motor_poles_source"] = n_poles, source
    if any("stabiliz" in text for text in flight.problems):
        flight.warnings.append("not scored: stabilization was on")
        return
    if not n_poles:
        flight.warnings.append(
            "number of motor poles unknown: give --motor-poles (count the magnets)"
        )
        return
    raw = logs.truth(log, n_poles)
    if raw is None:
        flight.warnings.append("the log has no rotor speed: estimates are not scored")
        return

    V, windows, motion = flight.video, flight.windows, log["motion"]
    scale = erpm.fit(motion, *raw)
    reference = (raw[0], raw[1] * scale["scale"]) if scale["ok"] else raw
    rows, s = score.score(windows, V, motion, match, reference, cfg)
    flight.reference, flight.rows, record["score"] = reference, rows, s
    s["scale"] = scale
    s["raw"] = None
    if scale["ok"]:
        unscaled = score.score(windows, V, motion, match, raw, cfg)[1]
        s["raw"] = {k: unscaled[k] for k in ("hits", "hit_rate", "median_err_hz") if k in unscaled}
    score.guided(flight.estimator, V, windows, rows, match, reference, cfg)
    marks = s["marks"] = verdict.marks(windows, rows, scale, cfg)
    _warn_of_weak_bands(flight, cfg)
    methods = {"this estimator": windows} | flight.baselines
    s["compare"] = {name: score.hits(w, rows, cfg) for name, w in methods.items()}
    if "ratio_hint" in s:
        flight.warnings.append(s["ratio_hint"])
    s.update(  # repeated under the names of the columns of summary.csv
        still=marks["still"],
        mark3_guided=marks["guided"],
        mark4_blind=marks["blind"],
        scale_min=min(marks["scale"]) if marks["scale"] else None,
        scale_max=max(marks["scale"]) if marks["scale"] else None,
        raw_hit_rate=(s["raw"] or {}).get("hit_rate"),
        raw_median_err_hz=(s["raw"] or {}).get("median_err_hz"),
    )


def _warn_of_weak_bands(flight, cfg):
    """Count the still windows with fewer than two rotors clear of the weak bands.

    This comes after the estimates are hashed and changes no estimate, call or score.
    """
    fps = flight.video.fps
    n_clear = np.array(
        [
            clear_of_weak_bands(row["rotor_hz"], fps, cfg).sum()
            for row in flight.rows
            if row["scored"] and row["still"]
        ]
    )
    n_weak = int((n_clear < 2).sum())
    flight.record["score"]["weak_band_windows"] = n_weak
    if n_weak:
        flight.warnings.append(
            f"logged rotor speeds: in {n_weak} of {len(n_clear)} still windows fewer than two "
            f"rotors are clear of the weak bands (within {cfg['guard'] * fps:.1f} Hz of a multiple "
            "of the frame rate). `check` says which frame rate suits them"
        )


def _judge(flight, any_logs, cfg):
    """Set the verdict and its reason."""
    record = flight.record
    problems = list(flight.problems)
    if flight.windows is not None:
        if not record["log"]:
            if any_logs:
                why = "; ".join(record["sync"]["why"])
                problems.append(f"no log matched (closest, {flight.log['name']}: {why})")
            else:
                problems.append("no log")
        elif flight.reference is None and not problems:
            problems.append("no rotor speed to score against")
    record["verdict"], record["reason"] = verdict.verdict(record["score"], problems, cfg)


def _draw(flight, folder, cfg):
    record, base = flight.record, os.path.join(folder, flight.name)
    if flight.windows is not None:
        figures.speeds(
            base + "_speed",
            flight.name,
            flight.windows,
            flight.reference,
            record["sync"] if record["log"] else None,
            getattr(flight.estimator, "spectra", None),
            cfg,
        )
    if record["sync"]:
        title = f"{flight.name} against {flight.log['name']}"
        if not record["log"]:
            title += " (refused)"
        figures.sync_plot(
            base + "_sync", title, *flight.rates, flight.log["motion"], record["sync"]
        )
    if record["score"]:
        figures.null_plot(base + "_controls", flight.name, record["score"], cfg["tolerance_hz"])


# ---- all flights


def _called_and_scored(flight):
    """Indices of the windows that count across flights; none if the flight has a problem."""
    if flight.problems or not flight.rows:
        return []
    return [i for i, r in enumerate(flight.rows) if r["scored"] and flight.windows[i].called]


def _valid_calls(flights):
    """(nearest rotor speed, estimate), Hz, of the called and scored windows of valid flights."""
    pairs = []
    for flight in flights:
        for i in _called_and_scored(flight):
            row = flight.rows[i]
            pairs.append((row["rotor_hz"][row["nearest"]], flight.windows[i].f))
    return pairs


def _across_flights(flights, cfg):
    """Results that need several flights: `score.between_flights` and `score.pooled`."""
    calls = []
    for flight in flights:
        used = _called_and_scored(flight)
        if used:
            estimates = np.array([flight.windows[i].f for i in used])
            rotors = np.array([flight.rows[i]["rotor_hz"] for i in used])
            calls.append((estimates, rotors))
    first_windows = [
        flight.record["score"]["marks"]["ten"]
        for flight in flights
        if "marks" in flight.record["score"]
    ]
    return dict(
        between_flights=score.between_flights(calls, cfg),
        pooled=score.pooled(first_windows, cfg),
    )


def _package_hash():
    """Hash of the package's source files, to tell later which code made a result."""
    h = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))):
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()
