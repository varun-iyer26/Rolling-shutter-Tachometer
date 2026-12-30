"""Files written by `rstach run`: CSV tables, results.json and SUMMARY.txt.

Several functions take the list of `pipeline.Flight` objects of a run.
"""

import csv
import json

import numpy as np

ESTIMATE_COLUMNS = [
    "t0",
    "t1",
    "f",
    "stat",
    "threshold",
    "called",
    "why",
    "amp_urad",
    "f2",
    "stat2",
    "noise_px",
    "n_pairs",
    "n_points",
]
N_ROTOR_COLUMNS = 4
WINDOW_COLUMNS = [
    "video",
    "log",
    *ESTIMATE_COLUMNS,
    "scored",
    "not_scored_because",
    "still",
    "rotor_sd_hz",
    "log_guided_evidence",
    "log_guided_control_95",
    *(f"rotor{k + 1}_hz" for k in range(N_ROTOR_COLUMNS)),
    "nearest_rotor",
    "err_nearest_hz",
    "strongest_gyro_rotor",
    "err_strongest_hz",
]
FLIGHT_COLUMNS = [
    "video",
    "verdict",
    "reason",
    "log",
    "sync_r2",
    "sync_next_best",
    "offset_s",
    "offset_se_ms",
    "clock_ppm",
    "fps",
    "width",
    "height",
    "shutter_s",
    "readout_ms",
    "readout_source",
    "readout_in_file_ms",
]
SCORE_COLUMNS = [
    "windows",
    "scored",
    "still",
    "mark3_guided",
    "mark4_blind",
    "scale_min",
    "scale_max",
    "raw_hit_rate",
    "raw_median_err_hz",
    "steady",
    "median_steadiness",
    "median_speed_sd_hz",
    "called",
    "call_rate",
    "steady_call_rate",
    "steady_hit_rate",
    "hit_rate",
    "median_err_hz",
    "median_estimate_hz",
    "median_nearest_rotor_hz",
    "hit_rate_strongest",
    "median_err_strongest_hz",
    "chance_rate",
    "constant_guess_hit_rate",
    "shift_hit_mean",
    "shift_hit_95",
    "p_shift",
    "p_shift_err",
    "shuffle_hit_mean",
    "shuffle_hit_95",
    "p_shuffle",
    "p_shuffle_err",
]


# ---- tables


def _cell(x):
    """Six significant digits for a float, an empty cell for None."""
    if x is None:
        return ""
    return f"{x:.6g}" if isinstance(x, (float, np.floating)) else x


def _write_table(path, header, rows):
    with open(path, "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(header)
        table.writerows(rows)


def _estimate_cells(window):
    return [_cell(getattr(window, name)) for name in ESTIMATE_COLUMNS]


def write_estimates(path, windows):
    """One row per window of one video, from the video alone."""
    _write_table(path, ESTIMATE_COLUMNS, [_estimate_cells(w) for w in windows])


def write_baselines(path, baselines):
    """The best peak of every baseline ({method: windows}) in every window of one video."""
    rows = [
        [method, _cell(w.t0), _cell(w.t1), _cell(w.f), _cell(w.stat)]
        for method, windows in baselines.items()
        for w in windows
    ]
    _write_table(path, ["method", "t0", "t1", "f", "stat"], rows)


def write_windows(path, flights):
    """windows.csv: every window of every flight with its score."""
    rows = []
    for flight in flights:
        for i, window in enumerate(flight.windows or []):
            scores = flight.rows[i] if flight.rows else {}
            name, log = flight.record["video"], flight.record["log"] or ""
            rows.append([name, log] + _estimate_cells(window) + _score_cells(scores))
    _write_table(path, WINDOW_COLUMNS, rows)


def _score_cells(row):
    speeds = [""] * N_ROTOR_COLUMNS
    if row.get("scored"):
        speeds = [_cell(float(v)) for v in row["rotor_hz"]]
        speeds += [""] * (N_ROTOR_COLUMNS - len(speeds))
    return [
        row.get("scored", False),
        row.get("reason", ""),
        row.get("still", ""),
        _cell(float(np.median(row["rotor_sd"]))) if "rotor_sd" in row else "",
        _cell(row.get("guided")),
        _cell(row.get("guided_control_95")),
        *speeds,
        row["nearest"] + 1 if "nearest" in row else "",
        _cell(row.get("err_nearest")),
        row["strongest"] + 1 if "strongest" in row else "",
        _cell(row.get("err_strongest")),
    ]


def write_summary(path, flights):
    """summary.csv: one row per flight."""
    rows = []
    for flight in flights:
        r = flight.record
        sync, score = r["sync"] or {}, r["score"]
        rows.append(
            [
                r["video"],
                r["verdict"],
                r["reason"],
                r["log"] or "",
                _cell(sync.get("r2")),
                _cell(sync.get("second")),
                _cell(sync.get("offset")),
                _cell(1e3 * sync["offset_se"] if sync else None),
                _cell(1e6 * sync["drift"] if sync else None),
                _cell(r.get("fps")),
                r.get("width"),
                r.get("height"),
                _cell(r.get("exposure_s")),
                _cell(r.get("readout_ms")),
                r.get("readout_source"),
                _cell(r.get("readout_in_file_ms")),
                *(_cell(score.get(name)) for name in SCORE_COLUMNS),
                "; ".join(r["problems"]),
                "; ".join(r["warnings"]),
            ]
        )
    header = FLIGHT_COLUMNS + SCORE_COLUMNS + ["problems", "warnings"]
    _write_table(path, header, rows)


# ---- results.json


def _to_json(x):
    """Plain Python values, NaN and infinity as None, without the curves kept for the figures."""
    if isinstance(x, dict):
        return {
            k: _to_json(v)
            for k, v in x.items()
            if not str(k).startswith("_") and k not in ("curve", "lags")
        }
    if isinstance(x, (list, tuple)):
        return [_to_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return _to_json(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


def write_json(path, results):
    with open(path, "w") as f:
        json.dump(_to_json(results), f, indent=1)


# ---- SUMMARY.txt


def summary_text(flights, estimator, across, cfg):
    """The report for people.

    `across` holds the results over several flights: `between_flights` and `pooled`, either of which
    may be None.
    """
    lines = [
        f"RSTach results. Estimator: {estimator.name} {estimator.version}. A hit is a called "
        f"window within {cfg['tolerance_hz']:g} Hz of some rotor.",
        "",
    ]
    for flight in flights:
        r, s = flight.record, flight.record["score"]
        lines.append(f"{r['video']}: {r['verdict']}. {r['reason']}")
        body = []
        if r.get("audio_agreement"):
            agree, compared = r["audio_agreement"]
            body.append(
                "called windows that agree with the sound recording within "
                f"{cfg['tolerance_hz']:g} Hz: {agree}/{compared}"
            )
        if s.get("scored"):
            body += _scored_lines(s, cfg)
        if "hit_rate" in s:
            body += _hit_lines(s, cfg) + _control_lines(s)
        body += ["note: " + text for text in r["warnings"]]
        lines += ["   " + text for text in body] + [""]
    return "\n".join(lines) + _across_text(**across)


def _scored_lines(s, cfg):
    marks, scale = s["marks"], s["scale"]
    if "scale" in scale:
        text = ", ".join(f"{x:.4f}" for x in scale["scale"])
        text += (
            f"; rotor lines explain {100 * scale['explained']:.0f}% of the gyro's 180-490 Hz "
            f"energy ({100 * scale['explained_raw']:.0f}% unscaled)"
        )
        if not scale["ok"]:
            text += f". {scale['why']}. Scores use the raw log"
    else:
        text = f"not measured, {scale['why']}. Scores use the raw log"
    return [
        f"{s['scored']} airborne windows, {marks['still']} still (rotor speed spread at or below "
        f"{cfg['still_hz']:g} Hz; median spread {s['median_speed_sd_hz']:.1f} Hz); "
        f"{s['called']} called",
        f"scale of logged rotor speed, from the gyro: {text}",
        f"first {marks['used']} still windows: log-guided line beats its control in "
        f"{marks['guided']}, video-only estimate right in {marks['blind']}",
    ]


def _hit_lines(s, cfg):
    within = f"within {cfg['tolerance_hz']:g} Hz"
    lines = [
        f"nearest rotor:   {s['hits']}/{s['called']} {within}, "
        f"median error {s['median_err_hz']:.2f} Hz"
    ]
    if s.get("raw") and "hits" in s["raw"]:
        lines.append(
            f"with the unscaled log: {s['raw']['hits']}/{s['called']}, "
            f"median error {s['raw']['median_err_hz']:.2f} Hz"
        )
    lines.append(
        f"medians of called windows: video {s['median_estimate_hz']:.1f} Hz, "
        f"nearest rotor's eRPM {s['median_nearest_rotor_hz']:.1f} Hz"
    )
    if "hit_rate_strongest" in s:
        lines.append(
            f"strongest rotor (gyro line): {100 * s['hit_rate_strongest']:.0f}% {within}, "
            f"median error {s['median_err_strongest_hz']:.2f} Hz"
        )
    return lines


def _control_lines(s):
    controls = [
        f"random frequency {100 * s['chance_rate']:.0f}%",
        f"constant guess {100 * s['constant_guess_hit_rate']:.0f}%",
    ]
    for title, name in (("eRPM slid in time", "shift"), ("windows shuffled", "shuffle")):
        if f"{name}_hit_mean" in s:
            controls.append(
                f"{title} {100 * s[f'{name}_hit_mean']:.0f}% "
                f"(95th pct {100 * s[f'{name}_hit_95']:.0f}%, p = {s[f'p_{name}']:.3f}; "
                f"on error p = {s[f'p_{name}_err']:.3f})"
            )
    lines = ["same score for controls: " + "; ".join(controls)]
    if s.get("compare"):
        lines.append(
            "best peak within tolerance, every airborne window, no threshold: "
            + "; ".join(f"{name} {hits}/{n}" for name, (hits, n) in s["compare"].items())
        )
    if s.get("shift_hit_95", 0) > 0.6:
        lo, hi = s["rotor_range_hz"]
        lines.append(
            f"The controls score high because rotor speed barely changed ({lo:.0f}-{hi:.0f} Hz). "
            "A hover with ballast (docs/flight_test.md) is the stronger test."
        )
    if s["misses_folded_by_frame_rate"]:
        lines.append(
            f"{s['misses_folded_by_frame_rate']} misses sit at a frame-rate alias of a rotor: "
            "check the readout time"
        )
    return lines


def _across_text(between_flights, pooled):
    text = ""
    if between_flights:
        b = between_flights
        text += (
            f"Between {b['flights']} flights: median error {b['median_err_hz']:.2f} Hz, "
            f"{b['exchanged_median_err_hz']:.2f} Hz with whole flights exchanged, "
            f"p = {b['p']:.4f}\n"
        )
    if pooled:
        text += (
            f"First 10 still windows of {pooled['flights']} flights: {100 * pooled['rate']:.0f}% "
            f"right from video alone, 95% interval {100 * pooled['lo']:.0f} to "
            f"{100 * pooled['hi']:.0f}% ({pooled['left_out']} flights left out with fewer "
            "than 10)\n"
        )
    return text
