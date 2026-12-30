"""Download the video of each flight, track image features in it, and delete the video.

    python run_tracks.py                          # the 24 held-out flights
    python run_tracks.py flight-16p-trackRATM     # one flight

The first 48 s of a held-out video are used, and all of a development video. Flights that have
tracks already are skipped. No sensor file is read and nothing is scored here.
"""

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
from rstach_frozen.paths import DEVELOPMENT_FLIGHTS, HELDOUT_FLIGHTS, track_file
from rstach_frozen.tiidata import save_camera_zip
from rstach_frozen.track import track

HELDOUT_SECONDS = 48.0


def track_flight(flight, folder):
    """Download and track one flight. `folder` holds the video, about 0.5 to 1 GB, meanwhile."""
    video, begin = Path(folder) / f"{flight}.zip", time.time()
    try:
        save_camera_zip(flight, video)
        downloaded = time.time()
        tracks = track(video, seconds=None if flight in DEVELOPMENT_FLIGHTS else HELDOUT_SECONDS)
    finally:
        video.unlink(missing_ok=True)
    out = track_file(flight)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **tracks)
    download_time, track_time = downloaded - begin, time.time() - downloaded
    print(
        f"{flight}: download {download_time:.0f} s, tracking {track_time:.0f} s, "
        f"{len(tracks['ts'])} frames, {len(tracks['x'])} observations",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("flights", nargs="*", help="default: the held-out flights")
    parser.add_argument("--scratch", help="folder for the videos (default: the system's)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch) as folder:
        for flight in args.flights or HELDOUT_FLIGHTS:
            if not track_file(flight).exists():
                track_flight(flight, folder)


if __name__ == "__main__":
    main()
