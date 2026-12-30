"""Flight segments that drive the simulator: file format, loader, and synthetic generator.

The paper used 18 segments of private flight logs. They are not in the repository, and the
simulator cannot reproduce the published numbers without them. To run the code on made-up
segments:

    python segments.py                 # writes $RSTACH_DATA/simulation/segments.txt
    python segments.py --out FILE --seed 1

File format
-----------
One segment per line; empty lines and lines that start with ``#`` are ignored::

    KIND FLIGHT DURATION | rotor1 ; rotor2 ; rotor3 ; rotor4 ; roll ; pitch ; yaw

KIND
    ``S`` for a still throttle stick, ``F`` for free hover.
FLIGHT
    Label without spaces. The distinct flights take the rows of ``aircraft.GYRO_AMPLITUDE`` in
    order of first appearance, at most seven. A lower-case letter after a digit marks several
    segments of one flight, for example ``flight3a`` and ``flight3b``.
DURATION
    Seconds, for the reader only; the loader counts the samples.
rotor1 ... rotor4
    Rotor speed from the motor log in units of 0.5 Hz, integers separated by spaces, one sample
    every 62 ms, at least 17 samples (0.99 s). Rotors in Betaflight order.
roll, pitch, yaw
    Body rates in deg/s, integers at the same instants.

The file must hold 18 segments because the call thresholds are cross-fitted between halves of
18 trials each. A first line that starts with ``# SYNTHETIC`` marks made-up input, and the
result tables then say so.
"""

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from aircraft import ERPM_SCALE, GYRO_AMPLITUDE

DATA = Path(
    os.environ.get("RSTACH_DATA", Path(__file__).resolve().parents[2] / "data")
).expanduser()
SIMULATION_DATA = DATA / "simulation"
DEFAULT_FILE = SIMULATION_DATA / "segments.txt"

N_SEGMENTS = 18
SAMPLE_INTERVAL = 0.062  # s
MIN_SAMPLES = 17
SYNTHETIC_MARK = "# SYNTHETIC"


@dataclass
class Segment:
    """One flight segment.

    Attributes
    ----------
    kind : str
        ``"S"`` for a still throttle stick, ``"F"`` for free hover.
    flight : str
        Key of ``GYRO_AMPLITUDE``.
    label : str
        Flight with the letter that distinguishes segments, for example ``"flight3a"``.
    samples : ndarray, shape (7, n)
        Vibration frequency of rotors 1 to 4 (Hz), then roll, pitch, and yaw rate (deg/s).
    synthetic : bool
        True if the input file is marked as made up.
    """

    kind: str
    flight: str
    label: str
    samples: np.ndarray
    synthetic: bool = False

    @property
    def duration(self):
        """Length in s."""
        return (self.samples.shape[1] - 1) * SAMPLE_INTERVAL


def load_segments(path=DEFAULT_FILE):
    """Read a segment file in the format described in the module docstring.

    Parameters
    ----------
    path : str or Path, optional
        Segment file.

    Returns
    -------
    list of Segment
        The N_SEGMENTS segments in file order. Rotor speeds are multiplied by ERPM_SCALE.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If the content does not follow the format.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Segment file {path} not found. The segments used in the paper come from private "
            "flight logs and are not distributed. Run `python segments.py` to write synthetic "
            "segments (the results are then not those of the paper), or pass your own file with "
            "--segments. The format is described in segments.py."
        )
    text = path.read_text()
    synthetic = text.startswith(SYNTHETIC_MARK)
    flight_names = list(GYRO_AMPLITUDE)
    flights = {}
    segments = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        try:
            header, body = line.split("|")
            kind, label, _ = header.split()
            samples = np.array([list(map(int, row.split())) for row in body.split(";")], float)
        except ValueError as error:
            raise ValueError(f"{path}, line {number}: cannot be parsed ({error})") from error
        if kind not in ("S", "F") or samples.shape[0] != 7 or samples.shape[1] < MIN_SAMPLES:
            raise ValueError(
                f"{path}, line {number}: expected kind S or F and 7 rows of at least "
                f"{MIN_SAMPLES} samples, got kind {kind} and shape {samples.shape}"
            )
        log, suffix = re.fullmatch(r"(.*?)((?<=\d)[a-z])?", label).groups()
        if log not in flights:
            if len(flights) == len(flight_names):
                raise ValueError(f"{path}, line {number}: more than {len(flight_names)} flights")
            flights[log] = flight_names[len(flights)]
        samples[:4] *= 0.5 * ERPM_SCALE
        flight = flights[log]
        segments.append(Segment(kind, flight, flight + (suffix or ""), samples, synthetic))
    if len(segments) != N_SEGMENTS:
        raise ValueError(f"{path}: expected {N_SEGMENTS} segments, found {len(segments)}")
    return segments


def load_segments_or_exit(path):
    """`load_segments` for command-line use: print the error and exit."""
    try:
        segments = load_segments(path)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")
    if segments[0].synthetic:
        print(
            "warning: synthetic segments; the results are not those of the paper", file=sys.stderr
        )
    return segments


def _smooth_noise(rng, n, time_constant):
    """First-order random process with unit variance, sampled every SAMPLE_INTERVAL."""
    a = np.exp(-SAMPLE_INTERVAL / time_constant)
    x = np.empty(n)
    x[0] = rng.standard_normal()
    for i in range(1, n):
        x[i] = a * x[i - 1] + np.sqrt(1 - a * a) * rng.standard_normal()
    return x


def synthetic_segments(seed=0):
    """Text of a synthetic segment file.

    The mean speed is drawn from 300 to 400 Hz, rotor offsets have a standard deviation of 12 Hz,
    and speeds and body rates vary as first-order random processes. These are round numbers for
    testing, not a fit to the flight logs.

    Parameters
    ----------
    seed : int, optional
        Seed of the random generator.

    Returns
    -------
    str
    """
    rng = np.random.default_rng(seed)
    lines = [f"{SYNTHETIC_MARK}: random segments for testing (seed {seed}), not flight data"]
    for i in range(N_SEGMENTS):
        kind = "S" if i < 10 else "F"
        duration = rng.uniform(1.4, 4.0) if kind == "S" else 4.0
        n = int(round(duration / SAMPLE_INTERVAL)) + 1
        common, individual, rate = (3.0, 2.0, 6.0) if kind == "S" else (20.0, 6.0, 25.0)
        mean = rng.uniform(300, 400) + rng.normal(0, 12, 4)
        shared = common * _smooth_noise(rng, n, 0.6)
        rotors = [m + shared + individual * _smooth_noise(rng, n, 0.3) for m in mean]
        rates = [rate * _smooth_noise(rng, n, 0.4) for _ in range(3)]
        rows = [np.rint(2 * r / ERPM_SCALE) for r in rotors] + [np.rint(r) for r in rates]
        body = ";".join(" ".join(str(int(x)) for x in row) for row in rows)
        lines.append(f"{kind} flight{i % 7 + 1} {(n - 1) * SAMPLE_INTERVAL:.1f} | {body}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Write synthetic flight segments for testing.")
    parser.add_argument("--out", type=Path, default=DEFAULT_FILE, help="output file")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.out.exists() and not args.out.read_text().startswith(SYNTHETIC_MARK):
        sys.exit(f"error: {args.out} exists and is not marked as synthetic; not overwritten")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(synthetic_segments(args.seed))
    print(f"wrote {N_SEGMENTS} synthetic segments to {args.out}")


if __name__ == "__main__":
    main()
