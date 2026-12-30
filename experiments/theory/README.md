# Checks of the observability analysis

These scripts check the equations of Sec. III of the paper and the alias test on recorded flights in the section "Tests of the Analysis". [core.py](core.py) holds the closed forms, each with the number of the equation it implements. Every script compares closed forms with a least-squares fit, a simulation, or recorded tracks. The columns of its result file are described at the top of the script.

## Run

```
pip install -e ".[dev]"
cd experiments/theory
python -m pytest test_core.py          # formulas against integration and least squares, 2 s
python check_closed_forms.py           # writes results/closed_forms.json
python check_closed_forms.py --out DIR # leaves the stored results alone
```

`check_identities.py` also needs SymPy (`pip install sympy`). Random seeds are fixed, so repeated runs give the stored values, apart from last-digit differences between library versions.

## Scripts

| Script | Supports | Result file | Time |
|---|---|---|---|
| `check_closed_forms.py` | Eqs. (8), (11), (15); the separation of frame and row factors behind Eq. (9) | `closed_forms.json` | 1 s |
| `check_identities.py` | the same forms symbolically; exposure limit 0.37 of Eq. (18) | `identities.json` | 3 s |
| `check_alias_overlap.py` | Eq. (15); information figure, panel d | `v3.json` | 1 s |
| `check_moving_scene.py` | Eqs. (10), (11); information figure, panel b | `v11.json` | 3 s |
| `check_joint_ambiguity.py` | Proposition 1 and Eqs. (13), (14), (16) | `joint_ambiguity.json` | 2 s |
| `check_rotor_mixture.py` | Eq. (17); two rotors separate at a spacing of 1 to 1.5 over the window | `rotor_mixture.json` | 55 s |
| `check_speed_ramp.py` | longest window, 1.45/√\|r\| | `speed_ramp.json` | 13 s |
| `check_exposure_and_separation.py` | exposure limit of Eq. (18) with photon noise; speed difference of two close rotors | `exposure_separation.json` | 8 s |
| `check_measurement_model.py` | Eqs. (1) to (3): exposure gain, small-angle model, effect of camera translation | `measurement_model.json` | 65 s |
| `alias_profiles.py` | alias energies in 30 recorded hover windows; alias figure, panels a and b | `v6_<flight>.json` | 80 s per flight |
| `predict_alias_selection.py` | 431 of 450 selected aliases predicted by Eq. (15); alias figure, panel c | `v6b.json` | 3 s |
| `summarize_alias_profiles.py` | measured slope of 1.58 cycles, 381 of 450 for Eq. (14), white-noise expectation for halves of the image | `alias_summary.json` | 1 s |

Times are for one core of a 4-core cloud machine. `numerics.py` holds shared numerical helpers and `recorded_tracks.py` the constant-tone fit used on recorded flights. The files `v3.json`, `v11.json`, `v6_*.json`, and `v6b.json` are read by `experiments/figures/make_figures.py`.

## Recorded flights

`predict_alias_selection.py` and `summarize_alias_profiles.py` read the stored files in `results/` and need no data. `alias_profiles.py` recomputes those files from four autonomous flights (02a, 04a, 08a, 10a) of the [TII racing dataset](https://github.com/tii-racing/drone-racing-dataset). It looks for its input in the folder named by `RSTACH_DATA`, by default `<repository>/data`:

```
tii/csv/imu_flight-02a-ellipse.csv             from the dataset
tracks/frame_pairs/flight-02a-ellipse.npz      written by track_frame_pairs.py
```

`track_frame_pairs.py` makes the track file from the dataset's `camera_<flight>.zip` (about 200 MB per flight, 20 s). These tracks connect two consecutive frames only. They are not the longer tracks that the final estimator uses.

```
python track_frame_pairs.py camera_flight-02a-ellipse.zip
python alias_profiles.py 02a
```

## Limits

- The simulated checks use white noise. On recorded windows the bound for white noise is too optimistic: it expects 29 of 30 windows for the bottom half of the image and 26 for the top half, and the search among aliases found 25 and 9.
- The bound on a single tone does not describe the scatter under a speed ramp. At 4 Hz/s the simulated standard deviation is 1.2 to 2.4 times the bound for windows up to 0.8 s, and more for longer windows.
- For two rotors 0.35 cycles or less apart, the scatter is 2.6 times the bound or more when their phases agree.
- The recorded windows come from one airframe and belong to the development flights.
- The ablation counts of the paper come from a search over all frequencies, not from the search among aliases here, and are not reproduced by these scripts.
