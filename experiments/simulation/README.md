# Simulated detection for the test aircraft

These scripts produced the section "Predicted Detection" of the paper: how often a 1 s window of hover video gives a rotor speed within 3 Hz, for given vibration amplitude, camera mount, frame rate, and readout time. The simulator makes feature displacements, not images. The estimator is a simplified version of the one in `src/rstach`: blocks of 0.25 s, a Viterbi search over frequency and rate of change, and motion removed from each frame pair. [SIMULATION_PLAN.md](SIMULATION_PLAN.md) lists the assumptions, the predictions made before the runs, and the limits.

## What depends on private data

The simulation is driven by 18 short segments of rotor speed and body rate from private flight logs. **The segments are not in this repository, so the simulated rates of the paper cannot be reproduced from it alone.** What is public:

- the resulting tables in [results/](results), which the figure script reads
- the vibration amplitudes measured by the gyroscope in seven flights (`GYRO_AMPLITUDE` in [aircraft.py](aircraft.py), flights numbered 1 to 7)
- the file format of the segments, described in [segments.py](segments.py), so that other logs can be used
- a generator of synthetic segments, to run and test the code

Results from synthetic segments are not those of the paper. The records and tables made from them are marked as synthetic.

## Run

```
pip install -e ".[dev]"
cd experiments/simulation
python -m pytest test_simulation.py    # 15 s, uses synthetic segments

python segments.py                     # write synthetic segments
python run_hover.py main --trials 36   # 2 min
python run_hover.py f120r8 --trials 36
python detection_rates.py main path 1.0 mountR
python predictions.py
```

With your own segment file, use `python run_hover.py main --segments FILE`. Input and output are in `$RSTACH_DATA/simulation` (default `<repository>/data/simulation`): `segments.txt`, `raw/`, and `tables/`. The published files in `results/` are never overwritten. An interrupted run continues where it stopped, so use a new `--out` folder after changing the segments. Use a multiple of 18 trials and at least 36, because the call thresholds for one half of the trials come from the other half.

| Script | Purpose | Time, one core |
|---|---|---|
| `run_hover.py` | test aircraft with 4K camera; 11 configurations | `main` 35 min, others 1 to 5 min |
| `run_clip.py` | geometry of an existing 1440 × 1080 clip; 5 configurations | 4 to 12 min each |
| `detection_rates.py` | detection rate of every condition | 20 s |
| `predictions.py` | detection curves, prediction per flight, sample size | 80 s |
| `gain_tables.py` | gains of mount and exposure; needs no records | 1 s |

The times of the two runners were measured with three processes in parallel on a 4-core cloud machine. `simulator.py` makes the displacements and `estimators.py` holds the estimators. The paper used the default number of trials, with seeds fixed by the trial number.

## Where the paper's numbers are

| Statement | File in `results/` | Row |
|---|---|---|
| 94% of windows detected with a rigid mount at 60 frames/s; 56% with one constant tone | `detection_all_cells.csv` | `main`, `path` or `tone`, 1.0, `mountR`, all |
| 100 Hz mount, still throttle: 94% at 120 frames/s, 49% at 60 frames/s | `first_flight_prediction.csv` | `f120r8` and `main`, `2nd-order`, still, 100 |
| the same without the gyroscope filter correction: 74% and 15% | `first_flight_prediction.csv` | `f120r8` and `main`, `none`, still, 100 |
| 14 flights with 10 windows each | `sample_size.csv` | 0.9, 10, 0.3 |
| simulation figure, panel a | `hit_vs_amplitude.csv` | `main` |
| simulation figure, panel b | `first_flight_prediction.csv` | still |

`amplitude_needed.csv`, `mount_gain.csv`, and `exposure_gain.csv` are not quoted in the paper. The first line of each file states its units and whether it is simulated or derived.

`guided` rows use the logged motor speed. They show whether the vibration is present in the video and are not a video-only result. The column `hit_with_leave_flight_out_threshold` leaves out trials with the same flight label. Several segments of one flight have different labels (`flight3a`, `flight3b`), so the threshold can still include other segments of that flight.
