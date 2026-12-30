"""Shared parts of the two trial runners: scoring of one estimate and resumable output."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from estimators import estimate_path
from segments import DEFAULT_FILE, SIMULATION_DATA, load_segments_or_exit

RAW_DIRECTORY = SIMULATION_DATA / "raw"


def path_errors(stats, start, stop, condition):
    """Run the path estimator and compare it with the true speeds.

    Parameters
    ----------
    stats : PairStatistics
    start, stop : int
        Range of frame pairs.
    condition : Condition

    Returns
    -------
    mean_frequency : float
        Mean of the path, Hz.
    statistic : float
        Score of the path per block.
    nearest : float
        Median over blocks of the distance to the nearest rotor, Hz.
    per_rotor : ndarray, shape (4,)
        Median over blocks of the distance to each rotor, Hz.
    """
    f, statistic, times = estimate_path(stats, start, stop, condition)
    clip = stats.clip
    errors = abs(np.stack([np.interp(times, clip.times, s) for s in clip.speed]) - f)
    nearest = float(np.median(errors.min(0)))
    return float(f.mean()), float(statistic), nearest, np.median(errors, axis=1)


def window_length(T, frame_rate, available, minimum_share):
    """Number of frame pairs in a window.

    Parameters
    ----------
    T : float
        Nominal window length, s.
    frame_rate : float
        Frames/s.
    available : int
        Number of pairs in the clip.
    minimum_share : float
        A clip that holds at least this share of the window is used in full.

    Returns
    -------
    int or None
        None if the clip is too short.
    """
    n = int(round(T * frame_rate))
    if available >= minimum_share * n:
        return min(n, available)
    return None


def run_trials(description, configurations, default_trials, trial):
    """Command line and output loop of a trial runner.

    Finished trials in an existing output file are kept, so an interrupted run can be resumed.

    Parameters
    ----------
    description : str
    configurations : iterable of str
        Accepted configuration names.
    default_trials : callable
        Maps a configuration name to its number of trials.
    trial : callable
        ``trial(segments, configuration, j)`` returns the list of records of trial j.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("configuration", choices=list(configurations))
    parser.add_argument("--segments", type=Path, default=DEFAULT_FILE, help="segment file")
    parser.add_argument("--out", type=Path, default=RAW_DIRECTORY, help="output directory")
    parser.add_argument("--trials", type=int, help="number of trials (default: as in the paper)")
    parser.add_argument("--part", type=int, default=0, help="index of this part, from 0")
    parser.add_argument("--parts", type=int, default=1, help="number of parts run in parallel")
    args = parser.parse_args()
    segments = load_segments_or_exit(args.segments)
    name = args.configuration
    n_trials = args.trials or default_trials(name)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"raw_{name}_{args.part}.jsonl"
    done = set()
    if path.exists():
        finished = [json.loads(line) for line in path.read_text().splitlines()]
        if any(r.get("synthetic", False) != segments[0].synthetic for r in finished):
            sys.exit(f"error: {path} mixes synthetic and recorded segments; use another --out")
        done = {r["j"] for r in finished}
    begin = time.time()
    with open(path, "a") as file:
        for j in range(args.part, n_trials, args.parts):
            if j in done:
                continue
            records = trial(segments, name, j)
            for record in records:
                if segments[0].synthetic:
                    record["synthetic"] = True
                file.write(json.dumps(record) + "\n")
            file.flush()
            print(f"{name}: trial {j} done after {time.time() - begin:.0f} s", flush=True)
