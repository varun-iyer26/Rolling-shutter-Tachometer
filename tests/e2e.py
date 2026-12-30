"""End-to-end check on rendered, encoded video with known answers. SIMULATED.

Usage: python tests/e2e.py work_folder

Renders the videos (once; they are kept in the work folder), runs the same commands as a user would,
and prints PASS or FAIL for each result. Needs ffmpeg with libx264 and libx265.
"""

import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import synth

from rstach import cli

READOUT = 7.5e-3  # s, of every rendered video
LED_HZ = 1000.0

# v5 is a hand-flown hover: its speeds wander by about 4 Hz within 1 s, and its log reads 0.8% low.
FLIGHTS = {
    "v1": dict(seed=1, duration=24.0),
    "v2": dict(seed=2, duration=24.0, amp_urad=0.0),
    "v3": dict(seed=3, duration=24.0),
    "v4": dict(seed=7, duration=24.0, amp_urad=0.0),
    "v5": dict(seed=9, duration=36.0, amp_urad=120.0, jitter=4.5, hover=325.0),
}
VIDEO_OPTIONS = {
    "v1": {},
    "v2": dict(codec="libx265"),
    "v3": dict(stabilized=True),
    "v4": dict(codec="libx265"),
    "v5": {},
}
V5_SCALE = 1.008


# ---- inputs


def render_once(path, render):
    if path.exists():
        return
    started = time.time()
    unfinished = f"{path}.part.mp4"
    render(unfinished)
    os.rename(unfinished, path)
    print(f"rendered {path} in {time.time() - started:.0f} s", flush=True)


def render_flashing_light(path, n=300, w=1280, h=720, exposure=1 / 4000):
    """A clip of a white wall lit by a light that flashes at LED_HZ."""
    options = ["-c:v", "libx264", "-preset", "veryfast", "-b:v", "14.4M"]
    writer = synth.ffmpeg_writer(path, w, h, "120000/1001", options)
    rng = np.random.default_rng(0)
    vignette = 1 - 0.3 * ((np.arange(w) / w - 0.5) ** 2)
    row_time = (np.arange(h) / h - 0.5) * READOUT
    within_exposure = np.linspace(0, exposure, 8)[:, None]
    for i in range(n):
        t = i / synth.FPS + row_time + within_exposure
        brightness = 40 + 150 * ((t * LED_HZ) % 1 < 0.5).mean(0)
        frame = brightness[:, None] * vignette + rng.normal(0, 2, (h, w))
        writer.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
    synth.close_writer(writer)


def make_inputs(work):
    """Write the logs and render the videos that do not exist yet."""
    flights = {name: synth.Flight(**options) for name, options in FLIGHTS.items()}
    shake = synth.Flight(5, duration=18.0, wobble=False, shake=True)
    shake.log(str(work / "CAL.csv"), erpm=False)
    for name in ("v1", "v2", "v3", "v4"):
        flights[name].log(str(work / f"L{name[1]}.csv"))
    flights["v1"].log(str(work / "L1_noerpm.csv"), erpm=False)
    flights["v5"].log(str(work / "L5.csv"), erpm_scale=V5_SCALE)

    render_once(work / "cal.mp4", shake.video)
    render_once(work / "led.mp4", render_flashing_light)
    for name, flight in flights.items():

        def render(path, flight=flight, options=VIDEO_OPTIONS[name]):
            flight.video(path, **options)

        render_once(work / f"{name}.mp4", render)


def make_case(work, name, videos, logs):
    """A flight folder with links to `videos` and copies of `logs`, a dict of new name: source."""
    folder = work / "cases" / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for video in videos:
        (folder / f"{video}.mp4").symlink_to(work / f"{video}.mp4")
    for new, source in logs.items():
        shutil.copy(work / f"{source}.csv", folder / f"{new}.csv")
        shutil.copy(work / "L1.header.txt", folder / f"{new}.header.txt")
    return folder


def summary(folder):
    """Rows of summary.csv by video name."""
    with open(folder / "rstach_results" / "summary.csv", newline="") as f:
        return {row["video"]: row for row in csv.DictReader(f)}


# ---- commands and checks


def calibrate(work):
    print(f"\n== calibration, truth {1e3 * READOUT:+.2f} ms", flush=True)
    shake, led = work / "shake.json", work / "calibration.json"
    for path in (shake, led):
        path.unlink(missing_ok=True)
    clip, log = str(work / "cal.mp4"), str(work / "CAL.csv")
    cli.main(["calibrate", "shake", clip, log, "-o", str(shake)])
    clip = str(work / "led.mp4")
    cli.main(["calibrate", "led", clip, "--hz", f"{LED_HZ:g}", "-o", str(led)])


def run_flights(work, options):
    """Five videos and five logs in one folder; returns (folder, checks)."""
    logs = {"LOG_E": "L5", "LOG_A": "L1", "LOG_B": "L2", "LOG_C": "L3", "LOG_D": "L4"}
    folder = make_case(work, "main", list(FLIGHTS), logs)
    started = time.time()
    cli.main(["run", str(folder), *options])
    seconds = sum(f["duration"] for f in FLIGHTS.values())
    print(f"five flights: {time.time() - started:.0f} s for {seconds:.0f} s of video", flush=True)
    with open(folder / "rstach_results" / "results.json") as f:
        for v in json.load(f)["videos"]:
            print(v["video"], {k: v.get(k) for k in ("track_seconds", "estimate_seconds")})
    return folder, check_flights(summary(folder))


def check_flights(rows):
    """List of (what, value, passed)."""
    checks = []
    for video, log in (("v1", "LOG_A"), ("v2", "LOG_B"), ("v4", "LOG_D"), ("v5", "LOG_E")):
        found = rows[video]["log"]
        checks.append((f"{video} matched to its own log", found, found == log))

    v1, v3, v5 = rows["v1"], rows["v3"], rows["v5"]
    rate, called, scored = (v5[k] for k in ("hit_rate", "called", "scored"))
    scales = v5["scale_min"], v5["scale_max"]
    checks += [
        (
            "wandering hover: verdict",
            (v5["verdict"], v5["reason"]),
            v5["verdict"] in ("GO", "REPEAT"),
        ),
        (
            "wandering hover: hit rate, called, scored",
            (rate, called, scored),
            float(rate or 0) >= 0.8 and int(called) >= 0.5 * int(scored),
        ),
        (
            f"wandering hover: eRPM scale, truth {V5_SCALE}",
            scales,
            all(abs(float(s) - V5_SCALE) < 0.003 for s in scales),
        ),
        (
            "steady hover: hit rate, called, scored",
            (v1["hit_rate"], v1["called"], v1["scored"]),
            float(v1["hit_rate"] or 0) >= 0.8,
        ),
    ]
    for video in ("v2", "v4"):
        called = rows[video]["called"]
        checks.append((f"{video}, no vibration, H.265: calls", called, int(called) <= 1))
    refused = "stabilized" in v3["reason"] or "no log matched" in v3["reason"]
    checks.append(
        (
            "stabilized: verdict",
            (v3["verdict"], v3["reason"]),
            v3["verdict"] == "INVALID" and refused,
        )
    )
    return checks


def run_refusals(work, cache, options):
    """Folders in which v1 must be refused; returns the checks. `cache` saves tracking again."""
    uncalibrated = ["--threads", "2"]
    cases = (
        ("wrong_log", {"LOG_B": "L2"}, options, "no log matched"),
        ("no_erpm", {"LOG_A": "L1_noerpm"}, options, "no rotor speed"),
        ("no_calibration", {"LOG_A": "L1"}, uncalibrated, "no readout calibration"),
    )
    checks = []
    for name, logs, case_options, reason in cases:
        folder = make_case(work, name, ["v1"], logs)
        shutil.copytree(cache, folder / "rstach_results" / "cache")
        cli.main(["run", str(folder), *case_options])
        row = summary(folder)["v1"]
        passed = row["verdict"] == "INVALID" and reason in row["reason"]
        checks.append((name, (row["verdict"], row["reason"]), passed))
    return checks


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    make_inputs(work)
    calibrate(work)
    options = ["--calibration", str(work / "calibration.json"), "--threads", "2"]
    folder, checks = run_flights(work, options)
    checks += run_refusals(work, folder / "rstach_results" / "cache", options)
    print("\n== summary")
    for what, value, passed in checks:
        print("PASS" if passed else "FAIL", what, value)
    return 0 if all(passed for *_, passed in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
