"""Tables of the mount and exposure gains used by the simulation; no data needed.

    python gain_tables.py [--out DIR]

``mount_gain.csv`` holds the ratio of camera to airframe angle for a one-degree-of-freedom mount,
and ``exposure_gain.csv`` holds sinc(f T_e) of Eq. (3), both at rotor speeds from 300 to 430 Hz.
"""

import argparse
from pathlib import Path

from aircraft import exposure_gain, mount_response
from detection_rates import TABLE_DIRECTORY, write_table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=TABLE_DIRECTORY, help="output directory")
    out = parser.parse_args().out
    write_table(
        out / "mount_gain.csv",
        ["hz_mount", "zeta", "gain_300", "gain_325", "gain_340"],
        [
            [mount, damping]
            + [
                round(float(abs(mount_response(f, mount, damping))), 4)
                for f in (300.0, 325.0, 340.0)
            ]
            for mount in (300, 250, 200, 150, 120, 100, 80, 60, 40, 30)
            for damping in (0.05, 0.1, 0.2)
        ],
        "DERIVED: single-degree-of-freedom base-excited mount",
    )
    write_table(
        out / "exposure_gain.csv",
        ["exposure_s", "gain_300", "gain_325", "gain_340", "gain_430"],
        [
            [f"1/{d}"]
            + [round(float(abs(exposure_gain(f, 1 / d))), 3) for f in (300, 325, 340, 430)]
            for d in (8000, 4000, 2000, 1600, 1000, 800, 500, 240, 200, 120, 100, 60, 50)
        ],
        "DERIVED: |sinc(f*Te)|",
    )
    print(f"tables written to {out}")


if __name__ == "__main__":
    main()
