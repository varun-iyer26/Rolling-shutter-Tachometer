"""Reading and writing the per-window and per-flight result tables."""

import csv

import numpy as np
from rstach_frozen.paths import PUBLISHED

TEXT_COLUMNS = ("flight", "peaks")


def read_table(name, folder=PUBLISHED):
    """Rows of `<folder>/<name>.csv` as dicts, with numbers as float and empty cells as text."""
    with open(folder / f"{name}.csv", newline="") as f:
        return [
            {k: float(v) if k not in TEXT_COLUMNS and v != "" else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def write_table(rows, path):
    """Write dicts as CSV: four significant digits, and times with three decimals."""

    def text(key, value):
        if key == "t":
            return f"{value:.3f}"
        return f"{value:.4g}" if isinstance(value, (float, np.floating)) else value

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows({k: text(k, v) for k, v in row.items()} for row in rows)


def moving_windows(folder=PUBLISHED):
    """The 0.5 s windows of the held-out flights that are airborne and not steady."""
    rows = read_table("heldout_windows05", folder)
    return [r for r in rows if r["air"] and not r["steady"]]


def steady_windows(folder=PUBLISHED):
    """The 1 s windows of the held-out flights that are airborne and steady."""
    return [r for r in read_table("heldout_windows1", folder) if r["air"] and r["steady"]]


def guided(row):
    """Guided speeds of the four rotors in a window, Hz."""
    return np.array([row[f"guided{j}"] for j in range(4)])


def peaks(row):
    """Accelerometer peaks within 10 dB of the strongest in a steady 1 s window, Hz."""
    return np.array([float(p) for p in row["peaks"].split()])


def flight_number(flight):
    """Number of a flight, for example 16 for "flight-16p-trackRATM"."""
    return int(flight[7:9])


def fixed_exposure(flight):
    """True for the flights taken to have a fixed exposure of 2.5 ms, the even-numbered ones.

    The dataset paper supports this for 01p-12p and 13a-18a. For 13p-18p it is an assumption.
    """
    return flight_number(flight) % 2 == 0
