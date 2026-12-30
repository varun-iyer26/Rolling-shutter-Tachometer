"""Compare the stored estimates with the sensor references.

    python run_score.py                  # held-out flights
    python run_score.py --development    # development flights

The estimates and the first video time stamp of every flight come from the data folder, and the
references from the sensor files. The output is written to results/ in the data folder: one row per
0.5 s window (*_windows05.csv), per 1 s window (*_windows1.csv) and per flight (*_flights.csv), and
*_summary.json. The published copies in experiments/heldout/results are not touched.
"""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
from rstach_frozen.paths import (
    DEVELOPMENT_FLIGHTS,
    HELDOUT_FLIGHTS,
    RESULTS,
    SETTINGS,
    estimate_file,
    track_file,
)
from rstach_frozen.reference import Reference
from rstach_frozen.score import alias_distance, chance_rate, distance, reference_rows
from window_tables import guided, write_table

# Columns of the 0.5 s table. RSTach_A_window treats every window on its own instead of on a track.
HALF_SECOND_METHODS = (
    "RSTach_A",
    "RSTach_A_window",
    "RSTach_B",
    "rowband",
    "rowline",
    "frame_unfolded",
    "frame_raw",
    "constant",
)
BASELINES = HALF_SECOND_METHODS[3:]
STEADY_METHODS = ("RSTach_A", "RSTach_B", "rowband", "rowline", "frame_unfolded", "constant")
SPEED_BINS = ((0, 100), (100, 300), (300, 600), (600, 1000), (1000, 1e4))  # px/s
COMMAND_BINS = ((0, 200), (200, 250), (250, 300), (300, 350), (350, 600))  # Hz


def score_flight(flight, settings):
    """Tables of one flight.

    Returns
    -------
    half, one : lists of dict
        Rows for the 0.5 s and the 1 s windows. Prefixes of the columns: err_ is the distance to the
        nearest guided track, errtruth_ to the nearest accepted frequency, alias_ the same after any
        frame-rate alias is allowed, e_line_ to the strongest accelerometer line, e_peak_ to the
        nearest accelerometer peak. All are in Hz.
    """
    a = np.load(estimate_file("A", flight))
    path = estimate_file("B", flight)
    b = np.load(path) if path.exists() else None
    reference = Reference(flight, np.load(track_file(flight))["ts"][0])
    frame_rate = float(a["fps"])
    threshold = settings["call_threshold"]
    length = settings["nb"] / frame_rate  # s per block
    half = _half_second_rows(flight, a, b, reference, settings["m"] * length, threshold)
    one = _one_second_rows(flight, a, b, reference, settings["m_long"] * length, threshold)
    return half, one


def _half_second_rows(flight, a, b, reference, length, threshold):
    frame_rate = float(a["fps"])
    estimates = dict(
        RSTach_A=a["vit_f"],
        RSTach_A_window=a["win_f"],
        RSTach_B=b["vit_f"] if b is not None else np.full(len(a["t"]), np.nan),
        **{k: a[k] for k in BASELINES},
    )
    rows = []
    for i, x in enumerate(reference_rows(reference, a["t"], length)):
        row = dict(
            flight=flight,
            t=a["t"][i],
            air=int(x["air"]),
            steady=int(x["steady"]),
            speed_px_s=a["speed"][i],
            noise_px=a["noise_px"][i],
            cmd_mean=x["command"].mean(),
            cmd_sd=x["command_sd"],
            **{f"guided{j}": x["guided"][j] for j in range(4)},
            **{f"cmd{j}": x["command"][j] for j in range(4)},
            acc_line=x["line"],
            evidence=a["vit_E"][i],
            evidence_window=a["win_E"][i],
            called=int(a["vit_E"][i] > threshold),
            chirp=a["vit_r"][i],
            row_slope_cycles=a["vit_f"][i] * float(a["Tr"]),
        )
        for k in HALF_SECOND_METHODS:
            f = float(estimates[k][i])
            row[k] = f
            row["err_" + k] = distance(f, x["guided"])
            row["errtruth_" + k] = distance(f, x["truth"])
            row["alias_" + k] = alias_distance(f, x["truth"], frame_rate)
        row["errcmd_RSTach_A"] = distance(row["RSTach_A"], x["command"])
        rows.append(row)
    return rows


def _one_second_rows(flight, a, b, reference, length, threshold):
    frame_rate = float(a["fps"])
    estimates = dict(
        RSTach_A=a["long_f"],
        RSTach_B=b["long_f"] if b is not None else np.full(len(a["tl"]), np.nan),
        **{k: a["long_" + k] for k in BASELINES},
    )
    rows = []
    for i, x in enumerate(reference_rows(reference, a["tl"], length)):
        t = a["tl"][i]
        peaks = x["truth"][4:] if x["steady"] else np.array([np.nan])
        row = dict(
            flight=flight,
            t=t,
            air=int(x["air"]),
            steady=int(x["steady"]),
            speed_px_s=a["long_speed"][i],
            gyro_rms=reference.rotation_rate(t - length / 2, t + length / 2),
            cmd_mean=x["command"].mean(),
            acc_line=x["line"],
            acc_snr=x["line_height"],
            n_peaks=len(peaks),
            evidence=a["long_E"][i],
            called=int(a["long_E"][i] > threshold),
            peaks=" ".join(f"{p:.2f}" for p in peaks),
        )
        for k, values in estimates.items():
            f = float(values[i])
            row[k] = f
            row["e_line_" + k] = abs(f - x["line"])
            row["e_peak_" + k] = distance(f, peaks) if np.isfinite(peaks).any() else np.nan
            row["alias_" + k] = alias_distance(f, peaks, frame_rate)
        rows.append(row)
    return rows


def flight_summary(flight, steady, moving):
    """One row of the flight table from its steady 1 s windows and moving 0.5 s windows.

    Prefixes: med_ is a median error in Hz; hit<h>_ and mov<h>_ are the shares of steady and moving
    windows within h Hz; called_ counts called windows only. RSTach_B is missing for the flights on
    which mode B was not run, and these count as misses here.
    """
    row = dict(
        flight=flight,
        n_steady=len(steady),
        n_moving=len(moving),
        median_speed_moving=np.median([x["speed_px_s"] for x in moving]) if moving else np.nan,
        cmd_moving=np.median([x["cmd_mean"] for x in moving]) if moving else np.nan,
    )
    if steady:
        row.update(_steady_summary(steady))
    if moving:
        row.update(_moving_summary(moving))
    return row


def _steady_summary(rows):
    out = {}
    for k in STEADY_METHODS:
        for e in ("line", "peak"):
            error = np.array([x[f"e_{e}_{k}"] for x in rows])
            out[f"med_{e}_{k}"] = np.median(error)
            for h in (0.5, 1, 3):
                out[f"hit{h}_{e}_{k}"] = np.mean(error < h)
    line = np.array([x["acc_line"] for x in rows])
    out["med_line_own_mean"] = np.median(np.abs(line - line.mean()))
    called = [x for x in rows if x["called"]]
    out["long_called"] = len(called) / len(rows)
    out["r_RSTach_A"] = np.nan
    if len(called) >= 5:
        pairs = np.array([(x["acc_line"], x["RSTach_A"]) for x in called])
        out["r_RSTach_A"] = np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]
    out["long_called_hit3_peak"] = _share(x["e_peak_RSTach_A"] < 3 for x in called)
    out["alias3_RSTach_A"] = _share(x["alias_RSTach_A"] < 3 for x in rows)
    return out


def _moving_summary(rows):
    out = {}
    for k in HALF_SECOND_METHODS:
        for h in (5, 10):
            out[f"mov{h}_{k}"] = _share(x["err_" + k] < h for x in rows)
        out[f"alias5_{k}"] = _share(x["alias_" + k] < 5 for x in rows)
    answers, truths = [x["RSTach_A"] for x in rows], [guided(x) for x in rows]
    out["chance5"] = chance_rate(answers, truths)
    out["chance10"] = chance_rate(answers, truths, tolerance=10.0)
    called = [x for x in rows if x["called"]]
    out["called"] = len(called) / len(rows)
    for name, method in (("right", "RSTach_A"), ("const", "constant")):
        for h in (5, 10):
            out[f"called_{name}{h}"] = _share(x["err_" + method] < h for x in called)
    return out


def _share(hits):
    """Share of true values, or nan if there are none to count."""
    hits = list(hits)
    return np.mean(hits) if hits else np.nan


def sign_test(wins, n):
    """One-sided p value of at least `wins` successes in n fair trials."""
    return sum(comb(n, i) for i in range(wins, n + 1)) / 2**n if n else np.nan


def overall_summary(flights, half, one):
    """Outcomes over all flights, in the order of the evaluation plan.

    Parameters
    ----------
    flights : list of dict
        Result of `flight_summary` for every flight.
    half, one : lists of dict
        All 0.5 s and 1 s windows.
    """
    out = {}
    enough = [o for o in flights if o["n_steady"] >= 5]
    for e in ("line", "peak"):
        out[f"steady_ratio_{e}"] = _ratio_summary(
            [o[f"med_{e}_RSTach_A"] / o[f"med_{e}_constant"] for o in enough]
        )
    out["steady_tracking_ratio"] = _ratio_summary(
        [o["med_line_RSTach_A"] / o["med_line_own_mean"] for o in enough]
    )
    keys = ["long_called", "long_called_hit3_peak", "alias3_RSTach_A"]
    keys += [f"hit3_peak_{k}" for k in ("RSTach_A", "rowline", "rowband", "constant")]
    keys += [f"hit{h}_line_{k}" for h in (0.5, 1) for k in ("RSTach_A", "rowline", "constant")]
    out["steady_calls"] = {k: float(np.nanmean([o[k] for o in enough])) for k in keys}
    out["steady_r_median"] = float(np.nanmedian([o["r_RSTach_A"] for o in enough]))
    out["moving"] = _moving_overall([o for o in flights if o["n_moving"] >= 5])
    steady = [x for x in one if x["air"] and x["steady"]]
    out["steady_pooled"] = {k: _pooled_errors(steady, k) for k in STEADY_METHODS}
    moving = [x for x in half if x["air"] and not x["steady"]]
    out["moving_bins"] = {
        f"{name} {lo:g}-{hi:g}": _bin_summary(rows)
        for name, key, bins in (
            ("speed", "speed_px_s", SPEED_BINS),
            ("cmd", "cmd_mean", COMMAND_BINS),
        )
        for lo, hi in bins
        if (rows := [x for x in moving if lo <= x[key] < hi])
    }
    return out


def _ratio_summary(ratios):
    ratios = np.array(ratios)
    below = int((ratios < 1).sum())
    return dict(
        median=float(np.median(ratios)),
        below1=below,
        n=len(ratios),
        sign_p=sign_test(below, len(ratios)),
    )


def _moving_overall(flights):
    keys = [f"mov{h}_{k}" for k in HALF_SECOND_METHODS for h in (5, 10)]
    keys += [f"alias5_{k}" for k in HALF_SECOND_METHODS]
    keys += ["chance5", "chance10", "called", "called_right5", "called_right10"]
    keys += ["called_const5", "called_const10"]
    out = {k: float(np.nanmean([o[k] for o in flights])) for k in keys}
    for k in ("chance5", "mov5_constant", "mov5_rowline", "mov5_rowband"):
        difference = np.array([o["mov5_RSTach_A"] - o[k] for o in flights])
        wins, untied = int((difference > 0).sum()), int((difference != 0).sum())
        out[f"beats_{k}"] = [wins, untied, sign_test(wins, untied)]
    return out


def _pooled_errors(rows, method):
    out = dict(n=len(rows))
    for e in ("line", "peak"):
        error = np.array([x[f"e_{e}_{method}"] for x in rows])
        out[f"{e}_median"] = float(np.median(error))
        out[f"{e}_rms"] = float(np.sqrt((error**2).mean()))
        for h in (0.5, 1, 3):
            out[f"{e}_hit{h}"] = float((error < h).mean())
    return out


def _bin_summary(rows):
    return dict(
        n=len(rows),
        flights=len({x["flight"] for x in rows}),
        called=np.mean([x["called"] for x in rows]),
        chance5=chance_rate([x["RSTach_A"] for x in rows], [guided(x) for x in rows], 50),
        **{k: float(np.mean([x["err_" + k] < 5 for x in rows])) for k in HALF_SECOND_METHODS},
    )


def print_summary(summary):
    """Print the primary outcomes of the evaluation plan."""
    moving = summary["moving"]
    print("Steady 1 s windows, median over flights with at least 5 of them")
    for key, text in (
        ("steady_ratio_line", "error / error of the constant guess, strongest line"),
        ("steady_ratio_peak", "the same, nearest peak"),
        ("steady_tracking_ratio", "error / deviation from the flight's own mean"),
    ):
        r = summary[key]
        print(f"  {text:52s} {r['median']:.3f}, below 1 in {r['below1']} of {r['n']}")
    print("Moving 0.5 s windows within 5 Hz of a guided track, mean over flights")
    for k in ("RSTach_A", "constant", "frame_unfolded", "rowline", "rowband"):
        print(f"  {k:52s} {100 * moving['mov5_' + k]:.1f} %")
    print(f"  {'chance':52s} {100 * moving['chance5']:.1f} %")
    for k in ("chance5", "mov5_constant"):
        wins, untied, p = moving[f"beats_{k}"]
        print(f"  RSTach_A above {k}: {wins} of {untied} flights, p = {p:.2g}")
    print(f"  windows called: {100 * moving['called']:.1f} %")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--development", action="store_true", help="score the development flights")
    parser.add_argument("--output", type=Path, default=RESULTS, help="output folder")
    args = parser.parse_args()
    name = "dev" if args.development else "heldout"
    chosen = DEVELOPMENT_FLIGHTS if args.development else HELDOUT_FLIGHTS
    flights = sorted(f for f in chosen if estimate_file("A", f).exists())
    if not flights:
        parser.error("no estimates found; run run_heldout.py first")
    if len(flights) < len(chosen):
        print(f"Estimates found for {len(flights)} of {len(chosen)} flights only.")
    settings = json.loads(SETTINGS.read_text())
    half, one, summaries = [], [], []
    for flight in flights:
        rows_half, rows_one = score_flight(flight, settings)
        half += rows_half
        one += rows_one
        steady = [x for x in rows_one if x["air"] and x["steady"]]
        moving = [x for x in rows_half if x["air"] and not x["steady"]]
        summaries.append(flight_summary(flight, steady, moving))
        print(f"{flight}: {len(steady)} steady and {len(moving)} moving windows", flush=True)
    # Flights without steady windows lack those columns, so every row gets the union of all.
    columns = list(dict.fromkeys(k for row in summaries for k in row))
    table = [{k: row.get(k, float("nan")) for k in columns} for row in summaries]
    summary = overall_summary(summaries, half, one)

    args.output.mkdir(parents=True, exist_ok=True)
    write_table(half, args.output / f"{name}_windows05.csv")
    write_table(one, args.output / f"{name}_windows1.csv")
    write_table(table, args.output / f"{name}_flights.csv")
    text = json.dumps(summary, indent=1, default=float)
    (args.output / f"{name}_summary.json").write_text(text)
    print_summary(summary)
    print(f"Tables written to {args.output}")


if __name__ == "__main__":
    main()
