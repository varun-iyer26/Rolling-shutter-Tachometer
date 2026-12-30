"""Estimate the rotor speed of each flight from its feature tracks. No sensor file is opened.

    python run_heldout.py A                          # fixed readout time, the 24 held-out flights
    python run_heldout.py B                          # readout time from the flight's own video
    python run_heldout.py A flight-16p-trackRATM     # one flight

Mode A uses one readout time for all flights, the median of the video-only estimates of the
development flights. Mode B estimates it for every flight; the evaluation plan limits it to the
twelve race-track flights. The result is estimates/est_<mode>_<flight>.npz in the data folder.
Flights that have a result already are skipped.
"""

import argparse
import json
import time

import numpy as np
from rstach_frozen.baselines import Baselines
from rstach_frozen.blocks import compute_blocks
from rstach_frozen.core import Flight
from rstach_frozen.paths import ESTIMATES, HELDOUT_FLIGHTS, SETTINGS, estimate_file, track_file
from rstach_frozen.readout import estimate_readout
from rstach_frozen.track_freq import (
    FREQUENCIES,
    LUT,
    RATES,
    block_weights,
    evidence,
    refine,
    viterbi,
    window_evidence,
)

# Trial states of the 1 s windows, Hz and Hz/s.
LONG_FREQUENCIES = np.arange(62.0, 468.5, 1.0)
LONG_RATES = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])


def estimate(F, settings, with_baselines=True):
    """All estimates of one flight.

    Parameters
    ----------
    F : rstach_frozen.core.Flight
    settings : dict
        Contents of settings.json.
    with_baselines : bool
        Also run the baselines.

    Returns
    -------
    dict of arrays
        For the 0.5 s windows: t (center, s), win_f, win_r, win_E (frequency in Hz, its rate of
        change in Hz/s and the evidence, each window on its own), vit_f, vit_r, vit_E (the same on
        the speed track), speed (median image speed, px/s), noise_px, npt (displacements per frame
        pair) and Emax_f (largest evidence over the rates for every trial frequency). For the 1 s
        windows: tl, long_f, long_r, long_E, long_speed. Baselines: constant, rowband, rowline,
        frame_raw, frame_unfolded, and the same with the prefix long_, Hz. For the flight: fps, Tr
        (readout time, s), blk_t, blk_scale and blk_overdisp.
    """
    tau = settings["tau_urad"] * 1e-6
    blocks = compute_blocks(
        F,
        nb=settings["nb"],
        max_points=settings["maxpts"],
        dk=1 / settings["knots_per_s_slow"],
        dk_fast=1 / settings["knots_per_s_fast"],
        v_fast=settings["v_fast_px_s"],
        q=settings["q"],
    )
    weights, overdispersion = block_weights(blocks)
    out = half_second_windows(F, blocks, weights, settings, tau)
    out.update(one_second_windows(blocks, weights, settings["m_long"], tau))
    if with_baselines:
        baselines = Baselines(F, settings["constant_hz"])
        for prefix, centers, length in (
            ("", out["t"], settings["m"] * settings["nb"] * F.period),
            ("long_", out["tl"], settings["m_long"] * settings["nb"] * F.period),
        ):
            rows = [baselines.estimate(t - length / 2, t + length / 2) for t in centers]
            out.update({prefix + k: np.array([r[k] for r in rows]) for k in rows[0]})
    out.update(
        fps=1 / F.period,
        Tr=F.readout,
        blk_t=blocks["t"],
        blk_scale=blocks["scale"],
        blk_overdisp=overdispersion,
    )
    return out


def half_second_windows(F, blocks, weights, settings, tau):
    """Speed in overlapping windows, each on its own and on the most probable track."""
    m, hop = settings["m"], settings["hop"]
    times, first, E = window_evidence(blocks, weights, m, hop, tau)
    track_f, track_r, track_E = viterbi(E, hop=hop * settings["nb"] * F.period)
    i, k = np.divmod(E.reshape(len(E), -1).argmax(1), len(FREQUENCIES))

    def refined(frequencies, rates):
        rows = [
            refine(blocks, weights, b, b + m, t, f, r, tau)
            for b, t, f, r in zip(first, times, frequencies, rates)
        ]
        return np.array(rows).T

    alone, on_track = refined(FREQUENCIES[k], RATES[i]), refined(track_f, track_r)

    def mean_over_window(key):
        return np.array([blocks[key][b : b + m].mean() for b in first])

    return dict(
        t=times,
        win_f=alone[0],
        win_r=alone[1],
        win_E=E.max((1, 2)),
        vit_f=on_track[0],
        vit_r=on_track[1],
        vit_E=track_E,
        speed=mean_over_window("speed"),
        noise_px=mean_over_window("scale"),
        npt=mean_over_window("npt"),
        Emax_f=E.max(1).astype(np.float32),
    )


def one_second_windows(blocks, weights, m, tau):
    """Speed in windows of m blocks without overlap, for steady flight.

    The blocks are weighted by a Hann taper, as in the accelerometer reference.
    """
    t = blocks["t"]
    taper = np.sin(np.pi * (np.arange(m) + 0.5) / m) ** 2
    rows = []
    for b in np.arange(0, len(t) - m + 1, m):
        w = np.zeros(len(weights))
        w[b : b + m] = weights[b : b + m] * taper
        center = (t[b] + t[b + m - 1]) / 2
        E = evidence(
            blocks["A"],
            blocks["g"],
            w,
            t,
            b,
            b + m,
            center,
            LONG_FREQUENCIES,
            LONG_RATES,
            tau,
            LUT,
        )
        i, k = np.unravel_index(E.argmax(), E.shape)
        state = LONG_FREQUENCIES[k], LONG_RATES[i]
        best = refine(blocks, w, b, b + m, center, *state, tau, span=1.5, rate_span=10.0)
        rows.append((center, *best, blocks["speed"][b : b + m].mean()))
    return dict(zip(("tl", "long_f", "long_r", "long_E", "long_speed"), np.array(rows).T))


def run_flight(mode, flight, settings):
    """Estimate one flight and save the result."""
    begin = time.time()
    F = Flight(track_file(flight), flight, readout=settings["Tr_ms"] * 1e-3)
    extra = {}
    if mode == "B":
        F.readout, interval, (grid, cost, _) = estimate_readout(
            F, n_windows=settings["readout_windows"]
        )
        extra = dict(Tr_ci=interval, Tr_profile=cost, Tr_grid=grid)
    result = estimate(F, settings, with_baselines=mode == "A")
    np.savez_compressed(estimate_file(mode, flight), **result, **extra)
    print(
        f"{flight}, mode {mode}: readout {1e3 * F.readout:.2f} ms, {len(result['t'])} windows, "
        f"{time.time() - begin:.0f} s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("A", "B"))
    parser.add_argument("flights", nargs="*", help="default: the held-out flights of the mode")
    args = parser.parse_args()
    settings = json.loads(SETTINGS.read_text())
    ESTIMATES.mkdir(parents=True, exist_ok=True)
    default = [f for f in HELDOUT_FLIGHTS if args.mode == "A" or f.endswith("trackRATM")]
    for flight in args.flights or default:
        if not estimate_file(args.mode, flight).exists():
            run_flight(args.mode, flight, settings)


if __name__ == "__main__":
    main()
