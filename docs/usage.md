# Usage

## Commands

| Command | What it does |
|---|---|
| `rstach check FOLDER` | reads video and log settings, prints hover speed per rotor, still seconds, and the suggested frame rate |
| `rstach calibrate shake VIDEO LOG` | measures readout time from a hand shake, propellers off |
| `rstach calibrate led VIDEO --hz 1000` | measures readout time from a flashing light |
| `rstach run FOLDER` | estimates rotor speed from every video and scores it against the matching log |

`rstach run --help` lists every setting. `rstach check` takes the same settings, so give both commands the same values. Defaults are in `src/rstach/config.py`.

## Input files

| File | Notes |
|---|---|
| `.MP4`, `.MOV` | original camera files; edited or shared copies lose the timing data |
| `.BBL`, `.BFL`, `.TXT` | raw Betaflight logs |
| `.csv` | output of `blackbox_decode`; it has no pole count, so add `--motor-poles 12` or a file `NAME.header.txt` with the line `motor_poles:12` |
| `NAME.wav`, `NAME.m4a` | optional sound recording for a sound baseline, with its start time in `NAME.audio.txt` |

Both calibration commands write `calibration.json`, with one entry per resolution and frame rate. `run` looks for it in the flight folder, in a `calibration` subfolder, and in a `calibration` folder beside it.

## Results

`run` writes to `FOLDER/rstach_results/`:

| File | Content |
|---|---|
| `SUMMARY.txt` | verdict and scores per flight |
| `summary.csv` | the same, one row per flight |
| `windows.csv` | every window: estimate, whether it was reported and why, logged speed of each rotor, errors |
| `estimates/` | video-only estimates and their SHA-256 hashes, written before the logged speed is read |
| `figures/` | speed against time, video-to-log match, controls |
| `results.json` | everything, with settings and versions |

## When a flight is INVALID

- The video mode has no readout calibration.
- No log matches the video: R² below 0.6, another alignment nearly as good, an offset known to worse than 20 ms, or a camera orientation that is not a rotation.
- Stabilization was on, according to the file or because the image follows too little of the gyro's fast rotation.
- The log has no motor speed, or the pole count is unknown. Estimates are still written.

Single windows are left unreported when the evidence for a line is below the threshold, when the speed is within 8 Hz of a multiple of the frame rate, or when it is within 3 Hz of a multiple of the video's compression pattern.

## What the estimator sees

It receives feature tracks, frame times, the lens model and the readout time. Gyro data and logged motor speed are used only to match the clocks, to check the scale of the logged speed, and to score. The alignment uses slow rotation and is never adjusted to improve a rotor line.

## Using a different estimator

```
rstach run FOLDER --method path/to/file.py:ClassName
```

The class needs `name`, `version` and `estimate(video, cfg, log)`, which returns a list of windows. `src/rstach/method.py` defines the interface and `src/rstach/glrt.py` is a short example.

## Tests

```
pytest                               # simulated tracks and logs, about 5 minutes
python tests/e2e.py /tmp/rstach_e2e  # renders and encodes video; needs ffmpeg and up to an hour
```
