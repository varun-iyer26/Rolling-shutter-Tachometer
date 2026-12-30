"""Detection rates from the simulation records (section "Predicted Detection").

    python detection_rates.py [--raw DIR] [--out DIR] [FILTER ...]

Reads ``raw_*.jsonl`` as written by ``run_hover.py`` and ``run_clip.py`` and writes
``detection_all_cells.csv``. The rows whose first five columns contain every FILTER are printed, for
example ``main path 1.0 mountR``.

An estimate is *called* when its statistic exceeds the 95th percentile of the null (no vibration)
of the same configuration, window, and estimator. The threshold for one half of the trials comes
from the other half. A *hit* is a called estimate within 3 Hz of the nearest rotor.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from segments import N_SEGMENTS, SIMULATION_DATA
from trials import RAW_DIRECTORY

TABLE_DIRECTORY = SIMULATION_DATA / "tables"
TOLERANCE = 3.0  # Hz
MIN_NULL_TRIALS = 15
Z95 = 1.96

HEADER = [
    "config",
    "estimator",
    "window_s",
    "condition",
    "throttle",
    "n",
    "median_strongest_px4K",
    "called",
    "hit_nearest",
    "hit_lo",
    "hit_hi",
    "hit_boot_lo",
    "hit_boot_hi",
    "wrong_call",
    "median_err_nearest_hz",
    "median_err_strongest_hz",
    "within3_of_strongest",
    "hit_with_leave_flight_out_threshold",
]


def is_null(record):
    """True for trials without vibration."""
    return record["tag"].startswith("nznull") or record["tag"] == "null"


def is_hit(record):
    """True if the estimate is called and within the tolerance of the nearest rotor."""
    return bool(record["call"] and record["near"] <= TOLERANCE)


def _null_key(record):
    """Configuration, estimator, window, and noise level that share one null distribution."""
    tag = record["tag"]
    noise = tag.replace("nznull", "nz") if tag.startswith("nz") else ""
    return record["cfg"], record["est"], record["T"], noise


def _mark_calls(records, group, result):
    """Set record[result] by a threshold from null trials whose record[group] differs."""
    null = defaultdict(list)
    for r in records:
        if is_null(r):
            null[_null_key(r)].append((r["stat"], r[group]))
    thresholds = {}
    for r in records:
        key = (_null_key(r), r[group])
        if key not in thresholds:
            others = [stat for stat, g in null.get(key[0], []) if g != r[group]]
            enough = len(others) >= MIN_NULL_TRIALS
            thresholds[key] = np.percentile(others, 95) if enough else np.nan
        r[result] = r["stat"] > thresholds[key]


def load_records(directory):
    """Read all records and decide which estimates are called.

    Parameters
    ----------
    directory : Path
        Directory with ``raw_*.jsonl``.

    Returns
    -------
    list of dict
        Records with the additional keys ``fold`` (0 or 1, half of the trials), ``call``, and
        ``call_other_flights`` (threshold from the trials of other flight labels).
    """
    records = []
    for path in sorted(Path(directory).glob("raw_*.jsonl")):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            # Halves are made of whole passes through the segments, so both contain all segments.
            record["fold"] = (record["j"] // N_SEGMENTS) % 2
            records.append(record)
    if not records:
        sys.exit(f"error: no raw_*.jsonl in {directory}; run run_hover.py or run_clip.py first")
    _mark_calls(records, "fold", "call")
    _mark_calls(records, "fl", "call_other_flights")
    return records


def source_note(records):
    """Prefix for the notes of the result tables."""
    if any(r.get("synthetic") for r in records):
        return "SYNTHETIC FLIGHT SEGMENTS, not the results of the paper. "
    return ""


def wilson(k, n, z=Z95):
    """Share k / n with its Wilson interval (lower, upper); NaN if n is 0."""
    if n == 0:
        return (np.nan,) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return p, max(0, c - h), min(1, c + h)


def segment_bootstrap(records, value, n_samples=1000, seed=0):
    """95% interval of the mean of value(record), resampling whole flight segments."""
    by_segment = defaultdict(list)
    for r in records:
        by_segment[r["seg"]].append(value(r))
    groups = [np.array(v, float) for v in by_segment.values()]
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_samples):
        chosen = rng.integers(0, len(groups), len(groups))
        means.append(np.concatenate([groups[i] for i in chosen]).mean())
    return np.percentile(means, [2.5, 97.5])


def summary_row(cell, records, throttle):
    """One table row in the order of HEADER.

    Parameters
    ----------
    cell : tuple
        Configuration, estimator, window (s), condition tag.
    records : list of dict
    throttle : str
        ``"all"``, ``"still"``, or ``"free"``.

    Returns
    -------
    list
    """

    def rounded(x):
        return round(float(x), 3)

    n = len(records)
    null = is_null(records[0])
    called = [r for r in records if r["call"]]
    share, low, high = wilson(sum(map(is_hit, records)), n)
    boot = segment_bootstrap(records, is_hit) if n >= 30 else (np.nan, np.nan)
    near_strongest = sum(r["strong"] is not None and r["strong"] <= TOLERANCE for r in called)
    other = [r["call_other_flights"] and r["near"] <= TOLERANCE for r in records]
    return [
        *cell,
        throttle,
        n,
        "" if null else rounded(np.median([max(r["amp"]) for r in records])),
        rounded(len(called) / n),
        rounded(share),
        rounded(low),
        rounded(high),
        rounded(boot[0]),
        rounded(boot[1]),
        rounded(sum(r["near"] > TOLERANCE for r in called) / n),
        "" if cell[1] == "guided" else rounded(np.median([r["near"] for r in records])),
        "" if null else rounded(np.median([r["strong"] for r in records])),
        "" if null else rounded(near_strongest / n),
        rounded(np.mean(other)),
    ]


def write_table(path, header, rows, note):
    """Write a CSV file whose first line is a comment with the source of the numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as file:
        file.write(f"# {note}\n")
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def parse_directories(parser):
    """Add the options for the input and output directories and parse the command line."""
    parser.add_argument("--raw", type=Path, default=RAW_DIRECTORY, help="directory of records")
    parser.add_argument("--out", type=Path, default=TABLE_DIRECTORY, help="output directory")
    return parser.parse_args()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("filters", nargs="*", metavar="FILTER", help="cells of rows to print")
    args = parse_directories(parser)
    records = load_records(args.raw)
    cells = defaultdict(list)
    for r in records:
        cells[r["cfg"], r["est"], r["T"], r["tag"]].append(r)
    rows = []
    for cell in sorted(cells, key=str):
        rows.append(summary_row(cell, cells[cell], "all"))
        for kind, throttle in (("S", "still"), ("F", "free")):
            subset = [r for r in cells[cell] if r["kind"] == kind]
            if subset:
                rows.append(summary_row(cell, subset, throttle))
    write_table(
        args.out / "detection_all_cells.csv",
        HEADER,
        rows,
        source_note(records)
        + "SIMULATED. hit = called and within 3 Hz of the nearest rotor (path: median over "
        "blocks). For guided, hit = the line at the logged speed is called.",
    )
    for row in rows:
        if all(any(f == str(x) for x in row[:5]) for f in args.filters):
            print(*row)


if __name__ == "__main__":
    main()
