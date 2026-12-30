# RSTach

[![tests](https://github.com/varun-iyer26/Rolling-shutter-Tachometer/actions/workflows/tests.yml/badge.svg)](https://github.com/varun-iyer26/Rolling-shutter-Tachometer/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

RSTach (rolling-shutter tachometer) estimates the rotor speed of a multirotor from its own onboard video. It needs no motor telemetry.

A slightly unbalanced propeller shakes the airframe, and the camera on it, once per revolution. That is a few hundred times per second on a small quadrotor, too fast for 30 to 120 frames per second. A rolling-shutter camera reads its rows one after another, so every row samples the vibration at a different time. RSTach tracks features, gives each one a time from its row, removes the motion of the aircraft, and searches for the frequency that explains what is left.

![Sampling once per frame compared with once per row group](docs/figures/principle.png)

## Status

This is research code for a student paper in preparation. The method has been tested on public racing-drone video. Flights with logged motor speed on the target aircraft (BETAFPV Pavo20 Pro II with a DJI O4 Pro camera) have not been made yet.

Results on 24 flights of the [TII Racing dataset](https://github.com/tii-racing/drone-racing-dataset) that were not used for development, with the method and pass criteria fixed beforehand:

| | RSTach | Constant guess | Chance |
|---|---|---|---|
| Steady flight, within 0.5 Hz of an accelerometer line (131 windows of 1 s) | 103 | 39 | 21 |
| Moving flight, within 5 Hz of a rotor reference (mean over flights) | 32% | 24% | 16% |

In steady flight a simpler method that uses only the row timing did as well (109 of 131). In moving flight RSTach was confident enough to report a speed in 40% of windows, and about half of those were within 5 Hz. The dataset has no measured rotor speed, so the references are the accelerometer spectrum and the motor commands.

![Accuracy on the 24 held-out flights](docs/figures/heldout.png)

## Install

Python 3.12 or later.

```
git clone https://github.com/varun-iyer26/Rolling-shutter-Tachometer.git
cd Rolling-shutter-Tachometer
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

`rstach` reads Betaflight logs with a built-in decoder. If `blackbox_decode` from [blackbox-tools](https://github.com/betaflight/blackbox-tools) is on your path, it is used instead.

## Use it on your own flights

Put the original video files and the Betaflight logs in one folder. File names do not matter, because each video is matched to a log by the slow rotation of the aircraft.

```
rstach check flights/first                                       # settings, hover speed, suggested frame rate
rstach calibrate shake calibration/SHAKE.MP4 calibration/SHAKE.BBL   # readout time of the camera, propellers off
rstach run flights/first                                         # estimate, then score against logged eRPM
```

The speed estimates are written and hashed before the logged motor speed is read. Results go to `flights/first/rstach_results/`; [docs/usage.md](docs/usage.md) describes the files and options, and [docs/flight_test.md](docs/flight_test.md) covers camera settings, calibration and the flight itself.

Three conditions matter most:

- Electronic stabilization must be off.
- The camera's readout time must be calibrated. A steady vibration fixes only the product of rotor speed and readout time, so the video alone cannot give both.
- The rotor speed must not sit near a multiple of the frame rate, where the signal looks like ordinary camera motion.

## Reproduce the paper

```
pip install -e ".[dev]"
python experiments/heldout/reproduce_tables.py     # held-out numbers, from the published result files
python experiments/figures/make_figures.py         # all figures
pytest
```

| Folder | Contents |
|---|---|
| `src/rstach` | the tool: tracking, estimator, log matching, scoring |
| `experiments/heldout` | evaluation on the public dataset, its plan, and per-window results |
| `experiments/theory` | closed forms and numerical checks of the derivations |
| `experiments/simulation` | predicted detection for the test aircraft |
| `experiments/figures` | scripts for the paper's figures |
| `examples/simulated_hover` | output for a rendered clip (no aircraft was flown) |

The flight logs used to set up the simulation are private and not included. [experiments/simulation](experiments/simulation) says which results depend on them.

## Limitations

- The estimate is the speed of some rotor. The method does not say which one.
- In fast motion many reported speeds are wrong.
- On one earlier stabilized clip from the target aircraft, the vibration of all four rotors was detectable when the logged speeds were supplied, but the video alone gave the right speed in only 8 of 44 reported windows.
- The camera and the flight controller keep different time. On that clip they differed by 0.3%, so the software fits both an offset and a drift.

## Citation

The paper has not been published. Until it is, please cite the software using [CITATION.cff](CITATION.cff).

The evaluation uses the dataset of Bosello et al., "Race Against the Machine: A Fully-Annotated, Open-Design Dataset of Autonomous and Piloted High-Speed Flight," *IEEE Robotics and Automation Letters*, 9(4), 2024, [doi:10.1109/LRA.2024.3371288](https://doi.org/10.1109/LRA.2024.3371288), licensed under CC BY 4.0.

## License

The code is released under the [MIT License](LICENSE). Files in `experiments/heldout/results` are derived from the TII Racing dataset (CC BY 4.0).
