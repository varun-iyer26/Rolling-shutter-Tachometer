"""Download the sensor files that the scoring needs from the TII Racing drone-racing dataset.

    python fetch_data.py                          # the 24 held-out flights
    python fetch_data.py flight-16p-trackRATM     # one flight
    python fetch_data.py --development            # the 12 development flights

Only the inertial, motor-command and battery CSV files are fetched, a few megabytes per flight. They
are written to tii/csv in the data folder (see rstach_frozen/paths.py). The videos are not needed
for scoring; run_tracks.py downloads them one at a time.
"""

import argparse

from rstach_frozen.paths import DEVELOPMENT_FLIGHTS, HELDOUT_FLIGHTS, SENSOR_CSV
from rstach_frozen.tiidata import save_sensor_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("flights", nargs="*", help="default: the held-out flights")
    parser.add_argument("--development", action="store_true", help="use the development flights")
    args = parser.parse_args()
    flights = args.flights or (DEVELOPMENT_FLIGHTS if args.development else HELDOUT_FLIGHTS)
    unknown = set(flights) - set(DEVELOPMENT_FLIGHTS + HELDOUT_FLIGHTS)
    if unknown:
        parser.error(f"unknown flight: {', '.join(sorted(unknown))}")
    saved = save_sensor_csv(flights, SENSOR_CSV)
    for path in saved:
        print(f"{path.name}  {path.stat().st_size / 1e6:.1f} MB")
    print(f"{len(saved)} new files in {SENSOR_CSV}")


if __name__ == "__main__":
    main()
