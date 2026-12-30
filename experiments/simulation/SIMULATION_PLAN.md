# Simulation plan

This plan was written before the main simulation runs. The wording was edited for publication; settings, predictions, and limits are unchanged. Everything it describes is simulated.

Seen before writing: summaries of seven airborne flight logs, and five development clips (seeds 2, 3, 7, 10, 12) that were used to debug the code and to add the subtraction of each track's mean.

## Assumptions

- **Flight data.** 10 segments with a still throttle stick (peak-to-peak below 15 µs for 1–4 s) and 8 free-hover segments (4 s), rotor speeds and body rates decimated to 16 Hz. The once-per-revolution gyroscope amplitude is given per flight, rotor and axis. The vibration line is 1.009 times the logged speed.
- **Gyroscope and camera.** Second-order gyroscope filter at 258 Hz; focal length 1457 px at 3840 px width; readout 10.2 ms at 60 frames/s.
- **Scene and tracker.** Patches at 1.5–12 m depth; drift 0.25 m/s; tracker noise with a core of 0.053 px per pair, 2% Laplace tails, 0.3% gross errors, and 7% of the variance shared within image patches.
- **Mount.** Rubber mount with a damping ratio of 0.1.

## Method

- **Primary estimator:** `path` (0.25 s blocks with a linear change of speed, half overlap, Viterbi search over frequency and rate).
- **Comparisons:** a constant `tone`, a single `chirp`, and `guided`, which needs the motor log and is not a video-only estimate.
- **Search:** 204–516 Hz without a prior on speed. ±8 Hz around multiples of the frame rate are excluded.
- **Call:** the statistic is above the 95th percentile of the null without vibration for the same configuration, window and estimator. Thresholds are cross-fitted between even and odd trials (changed below).
- **Hit:** called, and the median distance over blocks to the nearest rotor is at most 3 Hz. Also reported: the error to the strongest rotor (largest amplitude at the camera), wrong calls, and false calls.
- **Trials:** 216 in the main configuration (12 per segment), 108 in the others (6 per segment; changed below). Seeds are 1000 + j. Intervals are Wilson intervals, and a bootstrap over segments for the main cells.

## Predictions

1. Rigid mount, 1 s, still throttle: hit rate above 90%.
2. 60 Hz mount: below 50%.
3. The constant tone is clearly worse than the path in free hover at every window of 1 s or more.
4. Longer windows do not help the tone.
5. Without the subtraction of track means, the 100 Hz mount fails.

## Amendment

Made during the main run, after partial main results had been seen.

- `run_clip.py` was added. It uses the geometry of an existing clip: 1440 × 1080, focal length 546 px (assumed), 11 ms readout, 240 points, 59.94 frames/s, and 119.88 frames/s with an assumed 8 ms readout. The uniform horizontal motion of the strongest rotor is fixed at 0.02–0.15 px. There are three noise cases (base, white 0.5 px, three times the parallax), 108 trials each, up to 2.08 s per clip, seeds 5000 + j. The other configurations of `run_hover.py` were cut from 108 to 72 trials to save time.
- `guided1` was added: log-guided demodulation with the logged speed taken as is (scale 1.000), to show the cost of the scale error of 0.8–1.0%.
- The halves for the thresholds are whole passes through the segments, (j // 18) mod 2. Even and odd trials would split the data by segment. Thresholds that leave out the flight of the trial are also reported.
- Dropped to save time: 100 frames/s with a 9.5 ms readout, and 120 frames/s with a 4 ms readout.

## Limits

- The 18 segments come from one aircraft and are reused with new scenes. Their speeds are smoothed by the decimation.
- The readout at 120 frames/s, the mount damping and the scene depth are assumed. Lens distortion is not modeled.
- The image motion follows from gyroscope amplitudes and was not measured in the image.
- The subtraction of track means was chosen on the five development clips.
