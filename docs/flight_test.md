# Flight test guide

How to record a flight that RSTach can judge, for a Betaflight aircraft whose speed controllers report motor speed (bidirectional DShot). The settings were worked out for a BETAFPV Pavo20 Pro II with a DJI O4 Pro camera. No flight has been made with this procedure yet.

Use undamaged propellers only, follow your local rules, and fly inside a net or an indoor space with nobody in it.

## Flight controller

```
set blackbox_mode = NORMAL
set blackbox_sample_rate = 1/2
set blackbox_disable_rpm = OFF
set blackbox_disable_gyro = OFF
set blackbox_disable_gyrounfilt = OFF
set dshot_bidir = ON
```

- The log rate should be about 2 kHz. The sample rate is a fraction of the PID loop rate, so use 1/2 for a 4 kHz loop and 1/4 for an 8 kHz loop. Below 1.1 kHz the scale of the logged speed cannot be checked and the flight is marked INVALID.
- Count the magnets on a motor bell and set `motor_poles` to that number. The firmware default is 14; a motor with 12 would make every logged speed wrong by 14/12.
- `gyro_hardware_lpf` on NORMAL weakens gyro lines above about 250 Hz. The logged motor speed is unaffected, so the setting can stay as it is.
- Erase the flash before every flight. A full chip stops the log without a warning.

## Camera

| Setting | Value |
|---|---|
| Stabilization | off, also in the goggles |
| Field of view | the widest unprocessed mode |
| Resolution, frame rate | 3840x2160 at 120 frames/s, or 100 (see below) |
| Shutter | manual, 1/2000 s; never slower than 1/1000 s |
| ISO | manual, as low as the light allows |
| Sharpening, noise reduction | lowest |

A longer exposure blurs the vibration. At 320 Hz the camera keeps 96% of the motion at 1/2000 s, 84% at 1/1000 s and 45% at 1/500 s.

Rotor speeds near a multiple of the frame rate cannot be read. Hover for 30 s, copy the log, and run `rstach check` on it. The command prints the speed of each rotor and picks 120 or 100 frames/s so that at least two rotors are clear of the blind bands.

## Readout calibration, propellers removed

Do this once for every resolution and frame rate. RSTach refuses to score a video mode that has no calibration. Take all propellers off before connecting a battery.

Hand shake. Set `blackbox_mode = ALWAYS` so that the log starts at power-up. Stand at least 3 m from a textured scene, start the video, hold the aircraft still for 3 s, twist it by 5 to 10 degrees two or three times per second for 30 s about all three axes, and hold still for 3 s. Set the mode back to NORMAL afterwards.

```
rstach calibrate shake SHAKE.MP4 SHAKE.BBL
```

Flashing light. Flash an LED at 1000 Hz behind white paper (1025 Hz for 100 frames/s), fill the view with it, and record 5 s at 1/4000 s.

```
rstach calibrate led LED.MP4 --hz 1000
```

The two results should agree within 1 ms, each with a standard error of 0.5 ms or less. If they disagree, find the cause. Choosing the value that gives better rotor speeds would invalidate the test.

## Scene

Use bright, even light and a scene with texture from the top of the frame to the bottom, such as brick, gravel or printed posters, 3 to 6 m away. Avoid sky, blank walls, moving objects and flickering lamps.

## The flight, about 110 s

1. Start the video, then arm and take off to 1 to 1.5 m, at least 1 m from every surface.
2. Wobble for 5 s: three slow rolls and three slow yaws of about 10 degrees. The slow rotation aligns the video with the log and measures the drift between the two clocks.
3. Hover for 60 s. Hold the throttle stick still for 1 to 4 s at a time, correct the height with one small movement, and hold again. The flight needs 20 still seconds.
4. Yaw slowly, 10 s left and 10 s right, at about 45 degrees per second.
5. Hover for 20 s with a still stick.
6. Wobble for 5 s, land, disarm, stop the video.

Then run `rstach check` for the number of still seconds and `rstach run` for the result.

## Pass marks

The marks are fixed in `src/rstach/config.py`. They use the first 20 still windows in time order.

| Mark | Requirement | If missed |
|---|---|---|
| Still windows | 20 windows of 1 s with a speed spread of 5 Hz or less | INVALID |
| Scale of logged speed | 1.000 to 1.015 for every rotor, from the log's own gyro | INVALID |
| Log-guided line | beats the log shifted in time in 15 of 20 windows | NO-GO |
| Video alone | within 3 Hz of a rotor in 10 of 20 windows | 5 to 9: CHANGE; fewer: NO-GO |

GO also needs both controls, the log shifted in time and the windows shuffled, at p of 0.05 or less. If rotor speed hardly changed, the controls cannot tell a rotor from a constant line, and the verdict is REPEAT. Fly again with a little ballast strapped tightly at the center of gravity, within the maker's take-off weight. Rotor speed should rise with the square root of the mass, while a frame resonance or a lamp stays where it is.
