"""Energy of the rotor line and of its aliases on recorded flights (section "Alias Selection").

    python alias_profiles.py [02a 04a 08a 10a]

For every hover window and image mask, the accelerometer places the rotor line, and the video
gives the energy of a tone at the line and at each alias from 60 to 400 Hz as a function of the
assumed readout time. One file ``v6_<flight>.json`` is written per flight. Each record holds:

fl, t0, mask       flight, window start (s), image mask
F, fa, f           frame rate, accelerometer line, video line (Hz)
n, sig             number of displacements, their noise (px)
S, Smax, Sprof     slope of largest energy (cycles per readout), that energy, and the energy for
                   S from -3 to 3 in steps of 0.05
al                 aliases as [frequency (Hz), sign], where -1 marks a mirror alias
prof               energy of each alias for assumed readouts from -12 to 12 ms in steps of 0.5 ms
pick               for each assumed readout (ms): selected alias (Hz), its energy, and the energy
                   at the video line
Lambda, keep       energy of the fitted line, and the part of it that each alias reproduces when
                   the line is refitted without noise

The files are the input of ``summarize_alias_profiles.py``, ``predict_alias_selection.py``, and
the alias figure of the paper.
"""

import argparse
from pathlib import Path

import numpy as np
from numerics import RESULTS, parabola_offset, save_json
from recorded_tracks import (
    FLIGHTS,
    accelerometer_line,
    load_flight,
    normal_equations,
    select_window,
    tone_energy,
)

HOVER_STARTS = {
    "02a": [1, 3, 5, 15, 17, 19, 21],
    "04a": [1, 3, 5, 7, 17, 19, 21, 23],
    "08a": [1, 3, 5, 7, 19, 21, 23],
    "10a": [1, 3, 5, 7, 19, 21, 23, 25],
}  # s
MASKS = {
    "all": None,
    "top": lambda P: P[:, 2] < 240,
    "bottom": lambda P: P[:, 2] >= 240,
    "left": lambda P: P[:, 1] < 320,
    "right": lambda P: P[:, 1] >= 320,
}
NOMINAL_READOUT = -7.5e-3  # s
READOUT_GRID = np.arange(-12.0, 12.01, 0.5) * 1e-3  # s
SLOPE_GRID = np.arange(-3, 3.01, 0.05)  # cycles per readout
ASSUMED_READOUTS = [
    *(-3e-3, -4e-3, -5e-3, -5.5e-3, -6e-3, -6.5e-3, -7e-3, -7.5e-3, -8e-3, -9e-3, -1e-2),
    *(-1.05e-2, -1.1e-2, -1.2e-2, 7.5e-3),
]  # s


class HoverWindow:
    """Displacements of one window whose readout time can be changed without a new selection."""

    def __init__(self, flight, start, mask):
        self.data = select_window(flight, float(start), T_r=0.0, mask=mask)
        if self.data is None:
            return
        # The outlier selection does not depend on the readout, so a second call with a readout
        # of 1 s returns the same rows, and the time difference is the row as a fraction of the
        # image height.
        shifted = select_window(flight, float(start), T_r=1.0, mask=mask)
        self.frame1, self.frame2 = self.data["t1"], self.data["t2"]
        self.row1 = shifted["t1"] - self.data["t1"]
        self.row2 = shifted["t2"] - self.data["t2"]

    def times(self, T_r):
        """Capture times (s) for a readout T_r (s), Eq. (1)."""
        return self.frame1 + T_r * self.row1, self.frame2 + T_r * self.row2

    def energy(self, T_r, f0, df=0.5, nf=1):
        """Energy over noise variance at the frequencies f0 + q df (Hz)."""
        return tone_energy(self.data, *self.times(T_r), f0, df, nf)

    def fitted_line(self, f):
        """Energy and noise-free displacements of the best tone at f (Hz), nominal readout."""
        t1, t2 = self.times(NOMINAL_READOUT)
        G, b = normal_equations(self.data, t1, t2, f, 0.5, 1)
        c = np.linalg.solve(G[0], b[0])
        cosine = np.cos(2 * np.pi * f * t2) - np.cos(2 * np.pi * f * t1)
        sine = np.sin(2 * np.pi * f * t2) - np.sin(2 * np.pi * f * t1)
        J = self.data["J"]
        moved = sum(
            J[:, k, :] * (c[2 * k] * cosine + c[2 * k + 1] * sine)[:, None] for k in range(3)
        )
        offsets = self.data["off"]
        for start, stop in zip(offsets[:-1], offsets[1:]):
            Q = self.data["Q"][start:stop]
            moved[start:stop] -= Q @ (Q.T @ moved[start:stop])
        return c @ b[0] / self.data["s2"], moved


def alias_list(f, F):
    """Aliases of f from 60 to 400 Hz that lie over 6 Hz from multiples of F, with signs."""
    aliases = []
    for k in range(-4, 6):
        for sign in (1, -1):
            alias = sign * f + k * F
            if 60 <= alias <= 400 and all(abs(alias - m * F) > 6 for m in range(1, 4)):
                aliases.append((alias, sign))
    return aliases


def analyze_window(flight, label, start, mask_name):
    """Record of one window and mask as described in the module docstring, or None."""
    line = accelerometer_line(flight, start)
    times = flight["frame_times"]
    F = 1 / np.median(np.diff(times[(times >= start) & (times < start + 2)]))
    window = HoverWindow(flight, start, MASKS[mask_name])
    if window.data is None:
        return None
    full_image = mask_name == "all"
    f = line - 2 + 0.05 * window.energy(NOMINAL_READOUT, line - 2.0, 0.05, 81).argmax()
    aliases = alias_list(f, F)

    profiles = {}
    if full_image:
        for alias, _ in aliases:
            profiles["%.2f" % alias] = [float(window.energy(T, alias)[0]) for T in READOUT_GRID]
    by_slope = np.array([window.energy(S / f, f)[0] for S in SLOPE_GRID])
    i = min(max(by_slope.argmax(), 1), len(SLOPE_GRID) - 2)
    slope = SLOPE_GRID[i] + parabola_offset(0.05, *by_slope[i - 1 : i + 2])

    picks = {}
    for T in ASSUMED_READOUTS if full_image else [NOMINAL_READOUT]:
        energy = [window.energy(T, alias)[0] for alias, _ in aliases]
        picks["%.1f" % (T * 1e3)] = [
            aliases[int(np.argmax(energy))][0],
            float(max(energy)),
            float(window.energy(T, f)[0]),
        ]

    Lambda, noise_free = window.fitted_line(f)
    t1, t2 = window.times(NOMINAL_READOUT)
    clean = dict(window.data, r=noise_free)
    reproduced = {
        "%.1f" % alias: float(tone_energy(clean, t1, t2, alias, 0.5, 1)[0]) for alias, _ in aliases
    }
    return dict(
        fl=label,
        t0=start,
        mask=mask_name,
        F=F,
        fa=float(line),
        f=float(f),
        n=len(t1),
        sig=float(window.data["s2"] ** 0.5),
        S=float(slope),
        Smax=float(by_slope.max()),
        Sprof=by_slope.tolist() if full_image else None,
        al=aliases,
        prof=profiles,
        pick=picks,
        Lambda=float(Lambda),
        keep=reproduced,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flights", nargs="*", metavar="flight", help="default: all four")
    parser.add_argument("--out", type=Path, default=RESULTS, help="directory for result files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    unknown = set(args.flights) - set(FLIGHTS)
    if unknown:
        parser.error(f"unknown flights {sorted(unknown)}; choose from {list(FLIGHTS)}")
    for label in args.flights or FLIGHTS:
        flight = load_flight(label)
        records = []
        for start in HOVER_STARTS[label]:
            for mask_name in MASKS:
                record = analyze_window(flight, label, start, mask_name)
                if record is not None:
                    records.append(record)
            print(f"{label}: window at {start} s done", flush=True)
        save_json(args.out / f"v6_{label}.json", records, indent=None)


if __name__ == "__main__":
    main()
