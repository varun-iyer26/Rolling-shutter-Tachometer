"""Folders and flight names.

Large files are not under version control. They are looked up in the folder named by the environment
variable RSTACH_DATA, by default `<repository>/data`:

    tii/csv/          sensor CSV files of the dataset (fetch_data.py)
    tracks/           feature tracks of the development flights (run_tracks.py)
    tracks_heldout/   feature tracks of the held-out flights (run_tracks.py)
    estimates/        video-only estimates (run_heldout.py)
    results/          tables written by the scoring and analysis scripts
"""

import os
from pathlib import Path

HELDOUT = Path(__file__).resolve().parents[1]
REPOSITORY = HELDOUT.parents[1]
PUBLISHED = HELDOUT / "results"
SETTINGS = HELDOUT / "settings.json"
COMMAND_MODEL = PUBLISHED / "command_model.json"

DATA = Path(os.environ.get("RSTACH_DATA", REPOSITORY / "data")).expanduser().resolve()
SENSOR_CSV = DATA / "tii" / "csv"
ESTIMATES = DATA / "estimates"
RESULTS = DATA / "results"


def _names(numbers, pilot, course):
    return [f"flight-{n:02d}{pilot}-{course}" for n in numbers]


# "a" flights were flown autonomously, "p" flights by a pilot.
DEVELOPMENT_FLIGHTS = _names(range(1, 7), "a", "ellipse") + _names(range(7, 13), "a", "lemniscate")
HELDOUT_FLIGHTS = (
    _names(range(1, 7), "p", "ellipse")
    + _names(range(7, 13), "p", "lemniscate")
    + _names(range(13, 19), "a", "trackRATM")
    + _names(range(13, 19), "p", "trackRATM")
)


def track_file(flight):
    """Path of the feature tracks of a flight."""
    folder = "tracks" if flight in DEVELOPMENT_FLIGHTS else "tracks_heldout"
    return DATA / folder / f"{flight}.npz"


def estimate_file(mode, flight):
    """Path of the estimates of a flight in mode "A" (fixed readout) or "B" (own readout)."""
    return ESTIMATES / f"est_{mode}_{flight}.npz"
