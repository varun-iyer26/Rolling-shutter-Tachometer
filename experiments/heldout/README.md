# Held-out evaluation on the TII Racing dataset

RSTach was developed on 12 flights of a public drone-racing dataset and then scored once on the other 24. The method, settings and pass criteria were fixed first; see [EVALUATION_PLAN.md](EVALUATION_PLAN.md). On development data, before the plan was fixed, the criterion for tracking within a steady flight replaced an earlier one (a within-flight correlation above 0.5). The held-out flights gave 0.45, so the earlier one would have failed.

## Check the numbers in the paper

This needs only the files in this folder and takes about 2 s:

```
python reproduce_tables.py
```

It recomputes 88 values from `results/` and prints them beside the paper's. It also lists the few values that need data not published here.

## Data

The recordings come from the [TII Racing drone-racing dataset](https://github.com/tii-racing/drone-racing-dataset): M. Bosello et al., "Race Against the Machine: A Fully-Annotated, Open-Design Dataset of Autonomous and Piloted High-Speed Flight," *IEEE Robotics and Automation Letters*, 9(4), 2024, [doi:10.1109/LRA.2024.3371288](https://doi.org/10.1109/LRA.2024.3371288). The data are licensed under CC BY 4.0 and the dataset's own code under the MIT License. The files in `results/` are derived from the data.

The dataset has no measured rotor speed. The references are the accelerometer spectrum and a speed model driven by the motor commands, so a match does not give the error in rotor speed.

## Run the evaluation from the start

Downloads and intermediate files go to `data/` at the top of the repository, or to the folder in the environment variable `RSTACH_DATA`. The scripts need `curl`. Run them in this order from this folder. Each accepts flight names, for example `flight-16p-trackRATM`, to process less, except the scoring and analysis scripts.

| Command | Output in the data folder | Time |
|---|---|---|
| `python fetch_data.py` | `tii/csv/`: inertial, motor-command and battery files | 3 s per flight |
| `python run_tracks.py` | `tracks_heldout/`: feature tracks. Each video is downloaded, tracked and deleted | 40 s for flight 16p |
| `python run_heldout.py A` | `estimates/est_A_*.npz`: estimates with one readout time for all flights, and the baselines | 45 s for flight 16p |
| `python run_heldout.py B` | `estimates/est_B_*.npz`: estimates with the readout time from each flight's own video, 12 flights | 95 s for flight 16p |
| `python run_score.py` | `results/heldout_*`: tables by window and by flight, and the summary | 3 min |

The times were measured on 4 cores. Flight 16p has the fewest frames, so the others take longer; with several flights at once on the same computer, each took 2 to 6 minutes to download and track. The estimation is faster on a busy computer, and repeats the stored results to the last digit, with the environment variable `OPENBLAS_NUM_THREADS=1`. It reads no sensor file. The tracks of all 24 flights take 290 MB.

These scripts were written after the held-out result was known. They compute further tables from the published windows and change no estimate:

| Command | Output in the data folder | Time |
|---|---|---|
| `python analysis.py` | `results/heldout_analysis.json`: means over flights with bootstrap intervals, split by exposure and course | 4 s |
| `python posthoc_tables.py` | `results/posthoc_tables.json`: calls, commanded speed, strictness of the steady rule, readout times | 1 s |
| `python posthoc_accelerometer.py` | `results/posthoc_acc.json`: accelerometer power at the reported frequencies | 40 s |
| `python posthoc_examples.py` | `results/examples/`: spectra and speed tracks of four example windows | 20 s |

New results never overwrite the published ones. To compare them:

```
diff -r ../../data/results results
```

Files that exist on one side only are expected.

## Published results

| File in `results/` | Contents |
|---|---|
| `heldout_windows05.csv` | every 0.5 s window: references, estimates, errors |
| `heldout_windows1.csv` | every 1 s window, used for steady flight |
| `heldout_flights.csv`, `dev_flights.csv` | one row per flight, held-out and development |
| `heldout_summary.json`, `dev_summary.json` | outcomes of the evaluation plan |
| `heldout_analysis.json`, `posthoc_*.json`, `examples/` | analyses made after scoring |
| `command_model.json` | parameters of the commanded-speed model, fitted to development flights |
| `freeze.sha256` | hashes of the original code, settings and plan, taken before scoring |
| `heldout_estimates.sha256`, `heldout_csv.sha256` | hashes of the estimates before scoring and of the tables |

Two points about the summary files:

- `RSTach_B` was run on 12 flights only. In the rows for all 24 flights and in the bins by speed and command, the other flights count as misses, so those values must not be used. `heldout_analysis.json` has the comparison on the 12 flights.
- `heldout_summary.json` compares errors with 0.5 Hz before rounding. Errors of exactly 0.5 Hz then fall on either side by floating-point noise, which gives 106 hits for RSTach instead of 103. The paper uses the counts from the CSV files.

## Code

`rstach_frozen/` is the estimator that was fixed before scoring. The code has since been reformatted, renamed and documented, so its hashes differ from those in `freeze.sha256`. The results do not: for flight 16p, the tracks from a new download and the estimates in both modes are identical to the stored ones, and scoring the stored estimates of all flights gives byte-identical tables. Mode B can differ in the ninth digit or so with several OpenBLAS threads. The tool in `src/rstach` is a separate, later version.
