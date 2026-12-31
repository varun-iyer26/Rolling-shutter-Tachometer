"""Default settings. Each one is also an option of `rstach run` and `rstach check`.

Choose them before looking at a flight's score. Changing one afterwards is a new analysis.
"""

DEFAULT = dict(
    # --- feature tracking
    features=400,  # points followed at a time
    max_width=0,  # shrink wider frames to this width, px (0: never)
    max_seconds=0,  # stop after this much video (0: never)
    threads=0,  # worker threads (0: chosen from the number of cores)
    # --- estimator, video only
    window_s=1.0,  # length of an output window
    fmin=200.0,  # search range, Hz
    fmax=468.0,
    grid=0.4,  # frequency step times window length
    exclude_hz=8.0,  # no call this close to a multiple of the frame rate
    # A rotor within `guard` x frame rate of a multiple of the frame rate counts as hard to see.
    # This is used only for advice and warnings. examples/blind_band.py computes what is left at
    # that distance.
    guard=0.125,
    # The settings from pattern_hz to min_lead, and `grid`, belong to the constant-tone search.
    pattern_hz=2.5,  # half-width around compression lines, times window length
    chirps=(0.0,),  # rates of change to try, Hz/s
    n_null=3,  # scrambled copies of each window
    false_alarm=0.01,  # chance of a false call per window
    min_ratio=1.3,  # smallest ratio of threshold to mean scrambled peak
    min_lead=1.1,  # smallest ratio of best peak to runner-up
    seed=1,
    path_min_evidence=5.0,  # log evidence needed for a call
    # --- matching a video to a log
    sync_min_overlap=15.0,  # s
    sync_min_r2=0.6,
    sync_min_margin=0.15,  # R2 above the next best offset
    sync_max_se_ms=20.0,
    # --- readout calibration
    readout_max_se_ms=0.5,
    # --- scoring
    motor_poles=0,  # number of magnets (0: read it from the log header)
    tolerance_hz=3.0,  # a call this close to a rotor is a hit
    min_rotor_hz=100.0,  # airborne: every rotor faster than this
    shift_min_s=5.0,  # time-shift control: smallest shift
    n_shift=500,
    n_shuffle=1000,
    steady=0.5,  # share of the line's power that a constant tone must keep
    still_hz=5.0,  # still window: median rotor speed spread at or below this
    # --- go/no-go marks of the first flight (docs/flight_test.md): counts out of the first 20 still
    # windows. The scale mark is 1.000-1.015, with 0.002 allowed below for the error of the fit.
    go_windows=20,
    go_scale_lo=0.998,
    go_scale_hi=1.015,
    go_guided=15,
    go_blind=10,
    go_change=5,
    go_max_p=0.05,
    n_guided=60,
    # --- baselines
    skip_baselines=0,
    blades=3,  # blades per propeller, for the sound baseline
    # --- checks of the camera settings
    want_fps=95.0,
    max_shutter_s=1 / 950,
    hover_hz=320.0,  # only for the printed blur figure
)
