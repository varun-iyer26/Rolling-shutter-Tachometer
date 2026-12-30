# Held-out test: evaluation plan

This plan was fixed before any held-out flight was scored. The SHA-256 hash of the original file is listed as `PLAN.md` in `results/freeze.sha256`. This version has the same content with edited wording. No criterion, setting or number was changed.

## What had been seen before the plan was fixed

- Development flights 01a to 12a: everything.
- Held-out flights: the file listing, the metadata, and the frame and track counts printed by the tracker. The gyroscope spectrogram of flight 02p had also been plotted in earlier work. No held-out video result, reference line or score had been looked at.

## Held-out flights

There are 24 flights, and the flight is the unit of analysis.

- H1: autonomous flights 13a to 18a (race track "RATM").
- H2: piloted flights 01p to 12p (ellipse and lemniscate) and 13p to 18p (race track).

The airframe design is the same as in development. The dataset does not state whether it is the same physical drone.

The first 48 s of each flight's video are used. Every 0.5 s window with an estimate is reported. Windows on the ground (mean motor command below 0.12) are listed but not scored.

## Method

The settings are in `settings.json`.

1. Feature tracks are cut into blocks of 83 ms.
2. Each block gets a joint least-squares fit of a spline for the camera rotation (120 knots/s, or 240 when the block's median image speed exceeds 200 px/s), a polynomial per track for parallax, and one tone.
3. Blocks are added coherently over 0.5 s windows (hop 0.25 s) on a grid of 62 to 468 Hz and ±240 Hz/s, with a Gaussian amplitude prior of 30 µrad. The result is the log Bayes factor E.
4. The Viterbi algorithm gives the speed track. Windows of 1 s with a Hann taper give the line frequency.

**Mode A (primary):** one readout time for all flights, −7.25 ms, the median of the video-only estimates of the twelve development flights.

**Mode B (secondary):** the readout time is estimated again from each flight's own video, using slow camera motion only. To limit computing time, mode B runs on 13a to 18a and 13p to 18p only.

**Call rule:** a window is called when its Viterbi evidence exceeds 15. This is the smallest value at which 80 % of called moving development windows were within 10 Hz. At 15, 2 of 26 development windows with the motors off were called.

## References

The estimator never sees them. They are defined in `rstach_frozen/reference.py` and `rstach_frozen/score.py`.

- The accelerometer spectrum.
- A speed model driven by the motor commands (9 parameters, fitted to development flights only).
- The accelerometer ridge within ±20 Hz of the commanded speed.

The dataset has no channel with measured rotor speed.

A window is *steady* when every rotor command has a standard deviation below 4 Hz. All other airborne windows are *moving*.

## Outcomes

1. **Primary, steady 1 s windows.** This rule was set before any held-out result. The outcome is the median absolute error of RSTach (mode A) divided by that of the constant guess (199.53 Hz, the development mean), against (a) the strongest accelerometer line and (b) the nearest accelerometer peak within 10 dB, with the same freedom for both answers. It is aggregated as the median over flights of the per-flight ratio. Hits within 0.5 and 1 Hz are given beside it.
   - **Pass:** ratio (a) is below 0.5, and it is below 1 in more than half of the flights with at least 5 steady windows.
   - **Tracking within a flight:** the same median error divided by the median deviation of the line from the flight's own mean, which is the error of a constant that knows the flight's mean. **Pass:** the median over flights is below 1. The correlation over called windows is reported beside it. It is not the pass mark because one alias error dominates it.
2. **Primary, moving 0.5 s windows.** The outcome is the share of windows whose Viterbi frequency lies within 5 Hz of any guided rotor track, by flight.
   - **Pass:** the mean over flights exceeds the mean chance rate (the same answers assigned to random other moving windows of the flight) and the constant guess, each with a one-sided sign test over flights at p < 0.05.
3. **Secondary.**
   - The rules of 3 Hz and 10 Hz.
   - The share of called windows and the false-call rate.
   - Results by image speed and by mean commanded speed (below and above 300 Hz).
   - Accuracy up to an alias (distance modulo the frame rate and its mirror), separate from absolute accuracy.
   - The row slope S = f Tr.
   - Independent windows instead of the Viterbi track.
   - Mode B.
   - All baselines: constant, spectrum of the row-band rotation, spectrum of the row-line displacement, and spectrum at the frame rate, both raw and moved to the alias nearest 199.53 Hz.
4. **Expected results, stated in advance.** Above about 300 Hz the flights with 2.5 ms exposure should fail, because |sinc(f Te)| falls to 0.30 at 300 Hz and to 0 at 400 Hz. In steady hover the row-line baseline was as accurate as RSTach on the development flights, so no advantage is expected there. The advantage is expected in moving windows.

Each flight is scored once. Any change to the code after the plan was fixed is listed below as an amendment, with the reason.

## Amendments

None.
