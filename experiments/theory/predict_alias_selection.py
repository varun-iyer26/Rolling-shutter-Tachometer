"""Predict which alias the search selects from the measured slope alone (Eqs. 14 and 15).

    python predict_alias_selection.py [--out DIR]

Reads the records of ``alias_profiles.py``. For each window and assumed readout, the prediction
is the alias with the largest overlap with the measured slope S, for a quadratic removed from
every frame; no constant is fitted. Written to ``v6b.json``:

rows
    Columns: assumed readout (ms), windows out of 30 in which the search selected the true speed,
    the same count predicted by the nearest slope (rule behind Eq. (14)), the same count
    predicted by Eq. (15), share of windows in which Eq. (15) and the search agree on whether the
    true speed is selected.
agree
    Combinations of window and readout in which Eq. (15) names the selected alias, and their
    total.

The script also prints the interval of readouts that Eq. (15) allows at 200 Hz, 120 frames/s, and
S = 1.584.
"""

import json

import numpy as np
from core import chi, projected_overlap
from numerics import RESULTS, parse_results_dir, save_json

DEGREE = 2
TOLERANCE = 3  # Hz


def load_records():
    """Records of all flights in ``results/``, in the order of the flights."""
    records = []
    for path in sorted(RESULTS.glob("v6_??a.json")):
        records += json.loads(path.read_text())
    return records


def reproduced_energy(S, alias_slope, d):
    """Energy of a tone of slope S explained at `alias_slope`, up to a factor chi_d(S)."""
    return float(projected_overlap(S, alias_slope, d) ** 2 / chi(abs(alias_slope), d))


def allowed_interval(d):
    """Assumed readouts (ms) for which a 200 Hz tone of slope 1.584 beats its aliases."""
    S = 1.584
    readouts = np.arange(3, 14, 0.01) * 1e-3
    candidates = ((200, 1), (80, 1), (320, 1), (160, -1), (280, -1), (400, -1))
    energy = np.array(
        [[reproduced_energy(S, sign * f * T, d) for T in readouts] for f, sign in candidates]
    )
    allowed = readouts[energy.argmax(0) == 0] * 1e3
    return allowed.min(), allowed.max()


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    records = [r for r in load_records() if r["mask"] == "all"]
    rows = []
    agree = total = 0
    print("readout (ms) | search | nearest slope | Eq. (15) | agreement of Eq. (15)")
    for readout in records[0]["pick"]:
        selected = [abs(r["pick"][readout][0] - r["f"]) < TOLERANCE for r in records]
        nearest = []
        overlap = []
        for r in records:
            candidates = [(f * sign * float(readout) * 1e-3, f) for f, sign in r["al"]]
            by_slope = min(candidates, key=lambda c: abs(c[0] - r["S"]))[1]
            by_overlap = max(candidates, key=lambda c: reproduced_energy(r["S"], c[0], DEGREE))[1]
            nearest.append(abs(by_slope - r["f"]) < TOLERANCE)
            overlap.append(abs(by_overlap - r["f"]) < TOLERANCE)
            agree += abs(by_overlap - r["pick"][readout][0]) < TOLERANCE
            total += 1
        same = float(np.mean(np.array(selected) == np.array(overlap)))
        rows.append([float(readout), sum(selected), sum(nearest), sum(overlap), same])
        print(readout, *rows[-1][1:])
    print(f"alias named by Eq. (15) and selected by the search: {agree} of {total}")
    for d in (-1, DEGREE):
        print("degree %d: true speed selected from %.2f to %.2f ms" % (d, *allowed_interval(d)))
    save_json(out_dir / "v6b.json", dict(rows=rows, agree=[agree, total]), indent=None)


if __name__ == "__main__":
    main()
