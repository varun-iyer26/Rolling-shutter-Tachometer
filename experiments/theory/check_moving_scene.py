"""Check Eqs. (10) and (11) near a multiple of the frame rate when the scene moves.

A row of 150 features is carried down the image for 1 s at 60 frames/s with a 13.6 ms readout.
Free rest positions and a quadratic in every frame are removed. The frequencies lie at or near
300 Hz, five times the frame rate. Written to ``v11.json``:

uniform
    Constant image speed; plotted in the paper. Columns: frequency (Hz), travel over image
    height, phase offset x from Eq. (10) (cycles), amplitude information left, 1 - sinc^2(x),
    variance inflation, V(x) of Eq. (11).
sway
    Sinusoidal image motion, three periods. Columns: amplitude over image height, amplitude
    information left, 1 - J0^2 of the phase amplitude.
mc
    Scatter of the estimated speed at exactly 300 Hz, 600 trials. Columns: travel over image
    height, x, simulated standard deviation (Hz), from the information matrix (Hz), Eq. (11)
    (Hz).
"""

import numpy as np
from core import chi, infl, rho_shift, speed_variance_bound
from numerics import parabola_offset, parse_results_dir, print_table, save_json
from scipy.special import j0

FRAME_RATE = 60.0  # frames/s
READOUT = 0.0136  # s
N_FRAMES = 60
N_TRACKS = 150
WINDOW = N_FRAMES / FRAME_RATE  # s
MULTIPLE = 300.0  # Hz

ETA = (np.arange(N_TRACKS) + 0.5) / N_TRACKS * 2 - 1
FRAMES = (np.arange(N_FRAMES) - (N_FRAMES - 1) / 2)[:, None]
POLY = np.linalg.qr(np.stack([ETA**i for i in range(3)], 1))[0]


def project(D):
    """Remove the mean of every track and a quadratic in the rest row from every frame."""
    D = D - D.mean(0)
    return D - (D @ POLY) @ POLY.T


def capture_times(shift):
    """Capture times (s) of the tracks displaced by `shift` image heights, shape (frames, 1)."""
    return FRAMES / FRAME_RATE + (ETA + 2 * shift) / 2 * READOUT


def information(f, shift, phase=0.0):
    """Information matrix of cosine amplitude, sine amplitude, and frequency at f (Hz)."""
    t = capture_times(shift)
    tone = np.exp(2j * np.pi * f * t + 1j * phase)
    columns = [
        project(tone.real),
        -project(tone.imag),
        project(np.real(2j * np.pi * t * tone)),
    ]
    return np.array([[np.sum(a * b) for b in columns] for a in columns])


def tone_energy(f):
    """Energy of a unit tone at f (Hz) after polynomial removal, far from a multiple of F."""
    return N_FRAMES * N_TRACKS / 2 * chi(f * READOUT, 2)


def uniform_motion():
    """Information left with constant image speed."""
    rows = []
    for f, travel in (
        (300, 0.05),
        (300, 0.1),
        (300, 0.15),
        (300, 0.25),
        (300, 0.4),
        (300.3, 0.1),
        (300.3, -0.07),
        (299.5, 0.1),
    ):
        G = information(f, FRAMES / N_FRAMES * travel)
        x = (f - 300) * WINDOW + f * READOUT * travel
        E = tone_energy(f)
        rows.append(
            [
                f,
                travel,
                x,
                np.trace(G[:2, :2]) / (2 * E),
                float(rho_shift(x)),
                np.linalg.inv(G)[2, 2] / speed_variance_bound(E, WINDOW),
                float(infl(max(abs(x), 1e-3))),
            ]
        )
    return rows


def swaying_motion():
    """Amplitude information left with sinusoidal image motion."""
    rows = []
    for amplitude in (0.02, 0.05, 0.1, 0.2):
        shift = amplitude * np.sin(2 * np.pi * 3 * (FRAMES + N_FRAMES / 2 - 0.5) / N_FRAMES)
        G = information(300, shift)
        phase_amplitude = 2 * np.pi * 300 * READOUT * amplitude
        rows.append(
            [
                amplitude,
                np.trace(G[:2, :2]) / (2 * tone_energy(300)),
                float(1 - j0(phase_amplitude) ** 2),
            ]
        )
    return rows


def speed_scatter(rng):
    """Scatter of the speed estimate at a multiple of the frame rate."""
    Lambda, phase, step = 3000, 0.7, 0.05
    rows = []
    for travel in (0.1, 0.25):
        shift = FRAMES / N_FRAMES * travel
        G = information(MULTIPLE, shift, phase)
        sigma = np.sqrt(tone_energy(300) / Lambda)
        grid = 300 + np.arange(-40, 41) * step
        t = capture_times(shift)
        tone = project(np.cos(2 * np.pi * 300 * t + phase))
        bases = []
        for f in grid:
            e = np.exp(2j * np.pi * f * t)
            columns = np.stack([project(e.real).ravel(), project(e.imag).ravel()], 1)
            bases.append(np.linalg.qr(columns)[0])
        bases = np.stack(bases)
        estimates = []
        for _ in range(600):
            z = (tone + sigma * project(rng.standard_normal(tone.shape))).ravel()
            energy = ((bases.transpose(0, 2, 1) @ z) ** 2).sum(1)
            i = energy.argmax().clip(1, 79)
            estimates.append(grid[i] + parabola_offset(step, *energy[i - 1 : i + 2]))
        x = 300 * READOUT * travel
        rows.append(
            [
                travel,
                x,
                float(np.std(estimates)),
                float(np.sqrt(np.linalg.inv(G)[2, 2]) * sigma),
                float(np.sqrt(speed_variance_bound(Lambda, WINDOW) * infl(x))),
            ]
        )
    return rows


def main():
    out_dir = parse_results_dir(__doc__.splitlines()[0])
    rng = np.random.default_rng(11)
    result = {
        "uniform": uniform_motion(),
        "sway": swaying_motion(),
        "mc": speed_scatter(rng),
    }
    print_table(
        "f travel x | amplitude information, 1 - sinc^2 | variance inflation, V(x)",
        result["uniform"],
    )
    print_table("sway amplitude | amplitude information, 1 - J0^2", result["sway"])
    print_table("at 300 Hz: travel x | sd simulated, information, Eq. (11)", result["mc"])
    save_json(out_dir / "v11.json", result)


if __name__ == "__main__":
    main()
