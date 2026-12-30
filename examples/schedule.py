"""Random order for a series of test flights, as a CSV to fill in.

docs/flight_test.md describes a single flight. By default there are seven blocks of five flights,
with one ballast per block. Each block has two primary flights and one flight for each single change
of the settings.

Usage: python examples/schedule.py --seed 1 --fps 120 > schedule.csv
"""

import argparse
import random

COLUMNS = (
    "flight,block,condition,fps,shutter,motion,ballast_g,battery,"
    "volts_before,volts_after,video,log,start_time,notes"
)
BALLAST_G = [0, 10, 20, 30]


def schedule(seed, fps, blocks):
    """Rows (flight, block, condition, fps, shutter, motion, ballast in g) in flying order."""
    rng = random.Random(seed)
    ballast = (BALLAST_G * blocks)[:blocks]
    rng.shuffle(ballast)
    rows = []
    for block in range(1, blocks + 1):
        flights = [
            ("primary", fps, "1/2000", "hover"),
            ("primary", fps, "1/2000", "hover"),
            ("60 fps", 60, "1/2000", "hover"),
            ("slow shutter", fps, "1/500", "hover"),
            ("moving", fps, "1/2000", "slow box"),
        ]
        rng.shuffle(flights)
        for flight in flights:
            rows.append((len(rows) + 1, block, *flight, ballast[block - 1]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--fps",
        type=int,
        choices=(120, 100),
        required=True,
        help="the rate chosen from the first log",
    )
    parser.add_argument("--blocks", type=int, default=7, help="blocks of five flights")
    args = parser.parse_args()
    print(COLUMNS)
    empty_cells = "," * (COLUMNS.count(",") - 6)
    for row in schedule(args.seed, args.fps, args.blocks):
        print(",".join(map(str, row)) + empty_cells)


if __name__ == "__main__":
    main()
