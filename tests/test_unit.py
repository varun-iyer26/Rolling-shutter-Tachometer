"""Unit tests on SIMULATED data. No video is rendered, so they run in a few minutes."""

import copy
import csv
import json
import shutil
import wave

import helpers
import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation
from synth import FPS, Flight

from rstach import (
    baselines,
    check,
    cli,
    egomotion,
    erpm,
    glrt,
    logs,
    method,
    mp4meta,
    path,
    readout,
    score,
    sync,
    verdict,
    videofile,
)
from rstach.camera import Camera
from rstach.config import DEFAULT
from rstach.data import Window
from rstach.errors import StopRun

CFG = dict(DEFAULT)


def quiet(*args):
    """A `log` function that prints nothing."""


def write_log(flight, folder, name="log", **options):
    """Write a flight's log to `folder` and read it back as `logs.decode_one` gives it."""
    csv_path = str(folder / f"{name}.csv")
    flight.log(csv_path, **options)
    return logs.decode_one(csv_path, str(folder / "work"))[0]


def true_speeds(flight, window):
    """Rotor speeds [n, 4], Hz, inside a window."""
    return flight.speeds[(flight.t >= window.t0) & (flight.t < window.t1)]


@pytest.fixture(scope="module")
def flight():
    return Flight(11, duration=24.0)


@pytest.fixture(scope="module")
def video(flight):
    return helpers.tracks(flight)


@pytest.fixture(scope="module")
def log(flight, tmp_path_factory):
    return write_log(flight, tmp_path_factory.mktemp("log"))


@pytest.fixture(scope="module")
def motion(log):
    return logs.motion(log)


@pytest.fixture(scope="module")
def rates(video):
    return egomotion.rates(video)


@pytest.fixture(scope="module")
def constant_tone_windows(video):
    return glrt.BlindGLRT().estimate(video, CFG, log=quiet)


# ---- camera and metadata


def test_camera_round_trip_and_jacobian():
    camera = Camera(3840, 2160)
    x, y = np.random.default_rng(0).uniform(100, 2000, (2, 50))
    rays = camera.rays(x, y)
    assert np.allclose(camera.project(rays), np.stack([x, y], -1), atol=1e-4)
    rotation = np.array([2e-4, -1e-4, 3e-4])
    moved = camera.project(rays + np.cross(rays, rotation)) - np.stack([x, y], -1)
    predicted = np.einsum("nab,b->na", camera.jac(x, y), rotation)
    assert np.allclose(predicted, moved, atol=2e-3)


def test_dji_metadata(tmp_path):
    p = str(tmp_path / "a.mp4")
    helpers.write_dji_mp4(p)
    meta = mp4meta.read(p)
    assert (meta["width"], meta["height"]) == (3840, 2160)
    assert meta["fps"] == pytest.approx(120, abs=1e-6)
    dji = meta["dji"]
    assert dji["eis"] == "OFF"
    assert dji["readout_s"] == pytest.approx(7.5e-3, abs=1e-9)
    assert dji["exposure_s"] == pytest.approx(1 / 2000, abs=1e-9)
    assert dji["focal_px"] == pytest.approx(1457, abs=1e-3)
    assert dji["iso_max"] == 200
    assert dji["measured_fps"] == pytest.approx(120, abs=0.1)
    helpers.write_dji_mp4(p, eis=1)
    problems, _, _ = videofile.judge(mp4meta.read(p), CFG)
    assert problems == ["stabilization is RockSteady"]


# ---- logs


def test_log_units_and_poles(flight, log, motion):
    assert motion["unfiltered"] and motion["has_erpm"]
    assert motion["rate"] == pytest.approx(2000, abs=1)
    n_poles, source = logs.poles(log, CFG)
    assert (n_poles, source) == (12, "log header")
    t, speeds = logs.truth(log, n_poles)
    true = np.interp(t, flight.t * (1 + 40e-6) - flight.t[0], flight.speeds[:, 2])
    assert np.abs(true - speeds[:, 2]).max() < 0.4
    assert np.allclose(logs.truth(log, 14)[1], speeds * 12 / 14)


@pytest.mark.parametrize("decoder", ["builtin", "blackbox_decode"])
def test_blackbox_decoding(tmp_path, monkeypatch, decoder):
    if decoder == "blackbox_decode" and not shutil.which("blackbox_decode"):
        pytest.skip("blackbox_decode is not installed")
    if decoder == "builtin":
        monkeypatch.setattr(logs.shutil, "which", lambda name: None)
    flight = Flight(3, duration=3.0, pre=1.0, post=1.0)
    names, values = flight.log(str(tmp_path / "x.csv"))
    (tmp_path / "x.csv").unlink()
    bbl_path = str(tmp_path / "LOG.BBL")
    helpers.write_bbl(bbl_path, names, values, dict(motor_poles=12, looptime=125))
    found = logs.decode_one(bbl_path, str(tmp_path / "work"))
    assert len(found) == 1 and found[0]["header"]["motor_poles"] == "12"
    columns, _ = logs._columns(found[0]["csv"], ["time", "gyroUnfilt[1]", "eRPM[3]"])
    n = len(columns["time"])
    assert n > 0.97 * len(values)
    assert np.array_equal(columns["time"], values[:n, 1])
    assert np.array_equal(columns["eRPM[3]"], values[:n, -1])
    gyro = values[:n, names.index("gyroUnfilt[1]")]
    assert np.array_equal(columns["gyroUnfilt[1]"], gyro)


# ---- matching a video to a log


def test_sync_finds_the_right_offset(rates, motion):
    t, rate, _ = rates
    match = sync.match(t, rate, motion, CFG)
    assert match["ok"], match["why"]
    assert match["offset"] == pytest.approx(4.0, abs=5e-3)
    assert match["offset_se"] < 5e-3 and match["r2"] > 0.9


def test_sync_refuses_the_wrong_log(rates, tmp_path):
    t, rate, _ = rates
    for seed in (21, 22, 23):
        other = write_log(Flight(seed, duration=24.0), tmp_path, str(seed))
        match = sync.match(t, rate, logs.motion(other), CFG)
        assert not match["ok"] and match["why"]


def two_clocks(drift, seed=0, duration=100.0, fps=60.0, offset=1.9):
    """The same rotation seen by a camera and a gyro whose clocks run at different speeds.

    Returns the video times, the camera's rates, a stand-in for `logs.motion` and the true log
    times.
    """
    rng = np.random.default_rng(seed)
    t_log = np.arange(0, duration + 12, 1e-3)
    band = butter(2, [0.1, 4], "band", fs=1000, output="sos")
    gyro = sosfiltfilt(band, rng.normal(0, 1, (len(t_log), 3)), axis=0)
    gyro *= np.radians(25) / gyro.std(0)
    t_video = (np.arange(int(duration * fps)) + 0.5) / fps
    true = t_video * (1 + drift) + offset
    mount = Rotation.from_euler("xyz", [95, 5, 85], degrees=True).as_matrix()
    rate = np.stack([np.interp(true, t_log, gyro[:, k]) for k in range(3)], 1) @ mount.T
    rate = rate + rng.normal(0, np.radians(4), (len(t_video), 3))
    return t_video, rate, dict(t=t_log, gyro=np.degrees(gyro)), true


@pytest.mark.parametrize("drift", [0.0, -3e-3, 3e-3, 5e-3])
def test_sync_follows_clock_drift(drift):
    t, rate, motion, true = two_clocks(drift)
    match = sync.match(t, rate, motion, CFG)
    assert match["ok"], match["why"]
    assert match["drift"] == pytest.approx(drift, abs=1e-4)
    assert np.abs(sync.video_to_log(match, t) - true).max() < 6e-3


def test_sync_refuses_impossible_drift_and_other_flight():
    t, rate, motion, _ = two_clocks(1.2e-2)
    assert not sync.match(t, rate, motion, CFG)["ok"]
    other_motion = two_clocks(0.0, seed=9)[2]
    assert not sync.match(t, rate, other_motion, CFG)["ok"]


# ---- constant-tone estimator


def test_glrt_finds_a_steady_tone(flight, constant_tone_windows):
    errors = []
    for window in constant_tone_windows:
        strongest = true_speeds(flight, window)[:, 2]
        if strongest.std() < 1:
            errors.append(abs(window.f - strongest.mean()))
    assert len(errors) >= 12
    assert np.mean(np.array(errors) < 3) >= 0.9 and np.median(errors) < 0.5


def test_glrt_is_silent_without_vibration(flight):
    still = helpers.tracks(flight, vibration=False, seed=5)
    windows = glrt.BlindGLRT().estimate(still, CFG, log=quiet)
    assert sum(w.called for w in windows) <= 1


def test_glrt_skips_the_blind_bands():
    f = glrt.frequencies(CFG, 120.0, 0.4)
    assert not ((abs(f - 240) < 6) | (abs(f - 360) < 6)).any()
    assert (abs(f - 320) < 0.3).any()


def test_compression_lines_are_not_called(flight):
    """An error that repeats every 4 frames makes false lines at multiples of fps / 4."""
    video = helpers.tracks(flight, vibration=False, seed=6, duration=10.0)
    frame = video.T[:, 0] % 4
    push = (frame == 0) * 1.0 - (frame == 1)
    video.T[:, 3:5] += 0.06 * push[:, None] * np.sin(6 * np.pi * video.T[:, 2:3] / video.h)
    unaware = glrt.BlindGLRT().estimate(video, CFG, log=quiet)
    video.frame_pattern = 4
    aware = glrt.BlindGLRT().estimate(video, CFG, log=quiet)
    assert sum(w.called for w in unaware) >= 5
    assert sum(w.called for w in aware) <= 1
    line = video.fps / 4
    distance = [abs((w.f + line / 2) % line - line / 2) for w in unaware]
    assert np.median(distance) < 1.5


# ---- default estimator


@pytest.fixture(scope="module")
def wandering():
    """(flight, video, estimator, windows) with speeds that wander by about 5 Hz within a second.

    This is what hand-flown hover with a still throttle stick looks like in real logs.
    """
    flight = Flight(12, duration=16.0, jitter=4.5, amp_urad=60.0)
    video = helpers.tracks(flight, n=250)
    estimator = path.PathTracker()
    return flight, video, estimator, estimator.estimate(video, CFG)


def nearest_errors(flight, windows):
    """Distance, Hz, of each estimate to the nearest rotor's mean speed."""
    return np.array([np.abs(w.f - true_speeds(flight, w).mean(0)).min() for w in windows])


def test_path_follows_wandering_speed(wandering):
    flight, _, _, windows = wandering
    called = np.array([w.called for w in windows])
    assert called.mean() > 0.8
    assert (nearest_errors(flight, windows)[called] < 3).mean() > 0.8


def test_path_beats_constant_tone(wandering):
    flight, video, _, windows = wandering
    constant = baselines.constant_tone(video, CFG)
    path_hits = (nearest_errors(flight, windows) < 3).sum()
    assert path_hits > (nearest_errors(flight, constant) < 3).sum()


@pytest.mark.parametrize("seed", [41, 42, 43])
def test_path_is_silent_without_vibration(seed):
    flight = Flight(seed, duration=16.0, jitter=4.5)
    video = helpers.tracks(flight, n=250, vibration=False, seed=seed)
    windows = path.PathTracker().estimate(video, CFG)
    assert not any(w.called for w in windows)


@pytest.mark.parametrize("error_hz,found", [(0.0, True), (37.0, False)])
def test_line_at_the_logged_speed(wandering, error_hz, found):
    """The logged speed finds its line in the video; a log that is wrong by 37 Hz does not."""
    flight, video, estimator, windows = wandering
    rows = [dict(scored=True) for _ in windows]
    reference = flight.t[::4], flight.speeds[::4] + error_hz
    same_clock = dict(offset=0.0, drift=0.0)
    score.guided(estimator, video, windows, rows, same_clock, reference, CFG)
    share = np.mean([r["guided_beats"] for r in rows])
    assert share >= 0.75 if found else share <= 0.35


def test_estimator_keeps_little_near_the_frame_rate():
    import blind_band  # from examples/

    _, share, _, _ = blind_band.information_share(FPS, 7.5e-3, blocks=6)

    def at(f):
        return np.interp(f, blind_band.FREQUENCIES, share)

    assert at(360) < 0.01 and at(352) < 0.03
    assert 0.04 < at(345) < 0.2  # the edge of the guard band, an eighth of the frame rate
    assert at(300) > 0.8 and at(300) > 5 * at(255)


def test_rotation_spline_explains_the_loss_at_low_frame_rates():
    import blind_band  # from examples/

    _, share, formula, with_spline = blind_band.information_share(60000 / 1001, 8e-3, blocks=12)
    assert np.abs(share - formula).max() > 0.25
    assert np.abs(share - with_spline).max() < 0.15


# ---- scale of the logged speed, and the choice of frame rate


@pytest.mark.parametrize("true", [1.0, 1.009])
def test_erpm_scale(tmp_path, true):
    flight = Flight(13, duration=16.0, jitter=4.5, amp_urad=100.0)
    log = write_log(flight, tmp_path, erpm_scale=true)
    fit = erpm.fit(logs.motion(log), *logs.truth(log, 12))
    assert fit["ok"], fit
    assert fit["scale"][2] == pytest.approx(true, abs=0.001)  # the strongest rotor
    assert np.median(fit["scale"]) == pytest.approx(true, abs=0.003)
    assert fit["explained"] >= fit["explained_raw"]


def test_erpm_scale_refuses_noise(tmp_path):
    log = write_log(Flight(14, duration=16.0, amp_urad=0.0), tmp_path)
    assert not erpm.fit(logs.motion(log), *logs.truth(log, 12))["ok"]


@pytest.mark.parametrize(
    "speeds,want",
    [
        ((300, 310, 330, 340), 120),
        ((350, 362, 368, 335), 100),  # three rotors in the weak band 345-375 Hz
        ((350, 335, 330, 365), 120),  # two clear rotors are enough
        ((470, 480, 487, 500), None),  # above the search range
    ],
)
def test_frame_rate_choice(speeds, want):
    assert check.choose_frame_rate(speeds, CFG)[0] == want


@pytest.mark.parametrize("rate", [120.0, 100.0, 60.0])
@pytest.mark.parametrize("change", [{}, dict(guard=0.2), dict(fmin=230.0, fmax=400.0)])
def test_printed_ranges_match_the_rule(rate, change):
    cfg = CFG | change
    f = np.arange(100.05, 600.0, 0.1)
    inside = np.zeros(len(f), bool)
    for low, high in check.clear_ranges(rate, cfg):
        inside |= (f > low) & (f < high)
    assert (inside == check.clear_of_weak_bands(f, rate, cfg)).all()


def test_check_prints_the_settings_in_use(tmp_path, capsys):
    write_log(Flight(15, duration=16.0, amp_urad=100.0, hover=350.0), tmp_path)
    assert cli.main(["check", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "at or below 5 Hz" in text and "at 120 fps (200-225, 255-345, 375-465 Hz)" in text
    assert cli.main(["check", str(tmp_path), "--still-hz", "8", "--guard", "0.2"]) == 0
    text = capsys.readouterr().out
    assert "at or below 8 Hz" in text and "at 120 fps (200-216, 264-336, 384-456 Hz)" in text


def test_hover_speeds(tmp_path):
    flight = Flight(15, duration=16.0, amp_urad=100.0, hover=350.0)
    log = write_log(flight, tmp_path, erpm_scale=1.009)
    speeds, n_still, scale = check.hover_speeds(logs.motion(log), logs.truth(log, 12), CFG)
    assert n_still >= 10 and scale["ok"]
    true = 350 + np.array([-13.0, -4.0, 9.0, 16.0])
    assert np.abs(np.sort(speeds) - true).max() < 15


# ---- readout calibration


@pytest.mark.parametrize("true", [7.5e-3, -5e-3])
def test_shake_calibration(tmp_path, true):
    flight = Flight(31, duration=18.0, wobble=False, shake=True)
    motion = logs.motion(write_log(flight, tmp_path, erpm=False))
    t, rate, row_slope = egomotion.rates(helpers.tracks(flight, readout=true))
    match = sync.match(t, rate, motion, CFG)
    assert match["ok"], match["why"]
    result = readout.shake(t, rate, row_slope, motion, match)
    assert result["readout"] == pytest.approx(true, abs=0.4e-3) and result["se"] < 0.4e-3


LED_FPS = 119.88


def led_profiles(readout_s, light_hz, fps=LED_FPS, n=200, h=1080):
    """Row brightness [n, h] of a clip of a flashing light."""
    t = np.arange(n)[:, None] / fps + (np.arange(h) / h - 0.5) * readout_s
    shading = 100 + 20 * np.linspace(-1, 1, h) ** 2
    light = 1 + 0.5 * np.sign(np.sin(2 * np.pi * light_hz * t + 1))
    return shading * light + np.random.default_rng(0).normal(0, 2, (n, h))


@pytest.mark.parametrize("true", [7.5e-3, -7.5e-3, 3e-3])
def test_led_calibration(true):
    result = readout.led(led_profiles(true, 1000.0), LED_FPS, 1000.0)
    assert result["sign_known"]
    assert result["readout"] == pytest.approx(true, abs=0.1e-3)


def test_led_at_a_multiple_of_the_frame_rate_has_no_direction():
    assert not readout.led(led_profiles(7.5e-3, 960.0), LED_FPS, 960.0)["sign_known"]
    suggested = readout.suggest(100.0)
    profiles = led_profiles(7.5e-3, suggested, fps=100.0)
    assert readout.led(profiles, 100.0, suggested)["sign_known"]


def test_led_refuses_a_wrong_frequency_and_a_blank_clip():
    assert not readout.led(led_profiles(7.5e-3, 1030.0), LED_FPS, 1000.0)["sign_known"]
    blank = np.random.default_rng(0).normal(100, 1, (200, 1080))
    assert readout.led(blank, LED_FPS, 1000.0) is None


def test_choice_of_readout_time():
    mode = "1280x720@120"
    in_flight = dict(readout=7e-3, se=0.2e-3)
    value, _, warnings = readout.choose({}, mode, None, 7.5e-3, in_flight)
    assert value is None and "calibrat" in warnings[0]
    calibration = {mode: dict(readout_ms=-7.5, se_ms=0.1, method="led")}
    assert readout.choose(calibration, mode, None, 7.5e-3, None)[0] == -7.5e-3
    other_mode = "1280x720@100"  # needs its own calibration
    assert readout.choose(calibration, other_mode, None, None, None)[0] is None
    assert "differs" in readout.choose(calibration, mode, None, 10e-3, None)[2][0]
    assert "disagrees" in readout.choose(calibration, mode, None, None, in_flight)[2][0]


# ---- scoring


SAME_CLOCK = dict(offset=0.0, drift=0.0)
GOOD_SCALE = dict(ok=True, scale=np.full(4, 1.008), why="")


def simulated_reference(speed_change):
    """(motion, reference): 80 s of rotor speeds that step every 4 s by about `speed_change` Hz."""
    t = np.arange(0, 80, 1e-3)
    steps = np.random.default_rng(1).normal(0, 1, len(t) // 4000 + 1).repeat(4000)[: len(t)]
    steps = np.convolve(steps, np.ones(200) / 200, "same")
    speeds = 320 + np.array([-15.0, 0, 10, 25]) + speed_change * steps[:, None]
    motion = dict(t=t, gyro=np.zeros((len(t), 3)), unfiltered=False, rate=1000.0)
    return motion, (t, speeds)


def simulated_estimates(reference, kind):
    """Sixty called windows, close to the second rotor ('right') or anywhere ('random')."""
    rng = np.random.default_rng(2)
    t, speeds = reference
    windows = []
    for a in np.arange(5.0, 65.0):
        mean = speeds[(t >= a) & (t < a + 1), 1].mean()
        f = mean + rng.normal(0, 0.3) if kind == "right" else rng.uniform(150, 800)
        windows.append(Window(a, a + 1, f=f, called=True, stat=9.0, threshold=1.0))
    return windows


def verdict_for(windows, rows, summary, n_guided=20, scale=GOOD_SCALE):
    """Verdict if the first `n_guided` still windows show the logged line."""
    for row in rows:
        row["guided_beats"] = False
    for row in [r for r in rows if r.get("still")][:n_guided]:
        row["guided_beats"] = True
    marks = verdict.marks(windows, rows, scale, CFG)
    return verdict.verdict(summary | dict(scale=scale, marks=marks), [], CFG)[0]


@pytest.mark.parametrize(
    "speed_change,kind,want",
    [(12.0, "right", "GO"), (12.0, "random", "NO-GO"), (0.05, "right", "REPEAT")],
)
def test_verdicts(speed_change, kind, want, video):
    motion, reference = simulated_reference(speed_change)
    windows = simulated_estimates(reference, kind)
    rows, summary = score.score(windows, video, motion, SAME_CLOCK, reference, CFG)
    assert verdict_for(windows, rows, summary) == want, summary


def test_problems_make_a_flight_invalid():
    assert verdict.verdict({}, ["no log"], CFG) == ("INVALID", "no log")


def test_verdict_needs_every_mark(video):
    motion, reference = simulated_reference(12.0)
    windows = simulated_estimates(reference, "right")
    rows, summary = score.score(windows, video, motion, SAME_CLOCK, reference, CFG)
    # mark 3: too little of the logged line reaches the picture
    assert verdict_for(windows, rows, summary, n_guided=14) == "NO-GO"
    # mark 2: wrong number of motor poles, or no fit
    wrong_poles = dict(GOOD_SCALE, scale=np.full(4, 14 / 12))
    assert verdict_for(windows, rows, summary, scale=wrong_poles) == "INVALID"
    no_fit = dict(ok=False, why="x")
    assert verdict_for(windows, rows, summary, scale=no_fit) == "INVALID"
    # mark 4: seven of the first twenty still windows found
    for window in windows:
        window.called = False
    for window in [w for w, r in zip(windows, rows) if r["still"]][:7]:
        window.called = True
    assert verdict_for(windows, rows, summary) == "CHANGE"


def test_unsteady_rotors_are_marked(video):
    motion, (t, speeds) = simulated_reference(1.0)
    wobble = 28 * np.sqrt(2) * np.sin(2 * np.pi * 3 * t)  # 28 Hz standard deviation
    reference = t, speeds + wobble[:, None]
    windows = simulated_estimates(reference, "right")
    rows, summary = score.score(windows, video, motion, SAME_CLOCK, reference, CFG)
    assert not any(r["still"] for r in rows)
    assert verdict_for(windows, rows, summary) == "INVALID"


def test_pooled_rate():
    nine, eight = [True] * 9 + [False], [True] * 8 + [False] * 2
    too_short = [True] * 4
    result = score.pooled([nine] * 7 + [eight] * 7 + [too_short], CFG)
    assert (result["flights"], result["left_out"]) == (14, 1)
    assert result["rate"] == pytest.approx(0.85)
    assert result["lo"] < 0.85 < result["hi"]
    assert score.pooled([[True] * 10] * 3, CFG) is None


def test_between_flights():
    rng = np.random.default_rng(0)
    flights = []
    for hover in [300, 309, 317, 325] * 2:
        estimates = hover + rng.normal(0, 0.5, 40)
        rotors = hover + np.array([0.0, 12, -14, 25]) + rng.normal(0, 0.5, (40, 1))
        flights.append((estimates, rotors))
    assert score.between_flights(flights, CFG)["p"] < 0.01
    fixed_line = [(np.full(40, 310.0), rotors) for _, rotors in flights]
    assert score.between_flights(fixed_line, CFG)["p"] > 0.3
    assert score.between_flights(flights[:3], CFG) is None


# ---- baselines and plug-in


def test_audio_baseline(tmp_path):
    rate, speed, blades = 44100, 317.3, 3
    t = np.arange(rate * 4) / rate
    x = sum(np.sin(2 * np.pi * speed * blades * h * t) / h for h in (1, 2, 3))
    x = x + np.random.default_rng(0).normal(0, 1, len(t))
    with wave.open(str(tmp_path / "v.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((x / abs(x).max() * 3e4).astype("<i2").tobytes())
    sound, starts_at = baselines.find_audio(str(tmp_path / "v.mp4"))
    assert starts_at == 0
    spans = [(0, 1), (1, 2), (5, 6)]  # the last is after the end
    windows = baselines.audio(*baselines.read_audio(sound), spans, CFG)
    assert abs(windows[0].f - speed) < 1 and abs(windows[1].f - speed) < 1
    assert np.isnan(windows[2].f)


def test_band_baseline_finds_a_strong_tone():
    flight = Flight(11, duration=6.0, amp_urad=600.0)
    windows = baselines.BandSpectrum().estimate(helpers.tracks(flight), CFG)
    hits = [abs(w.f - true_speeds(flight, w)[:, 2].mean()) < 3 for w in windows]
    assert np.mean(hits) >= 0.5


PLUGIN = """
from rstach.data import Window


class Mine:
    name, version = "mine", "1"

    def estimate(self, video, cfg, log=print):
        return [Window(float(a), a + 1.0, f=300.0, why="none") for a in range(23)]
"""


def test_plugin(tmp_path):
    p = tmp_path / "mine.py"
    p.write_text(PLUGIN)
    estimator = method.load(f"{p}:Mine")
    assert estimator.name == "mine" and len(estimator.source_sha256) == 64
    for unknown in (f"{p}:Nope", f"{tmp_path}/missing.py:Mine", "nope"):
        with pytest.raises(StopRun):
            method.load(unknown)


def test_missing_calibration_clip_stops_with_a_message(tmp_path, capsys):
    clip = str(tmp_path / "missing.mp4")
    assert cli.main(["calibrate", "led", clip, "--hz", "1000"]) == 2
    assert "no such file" in capsys.readouterr().err


@pytest.mark.parametrize("duration", [0.1, 0.4, 0.9])
def test_clip_shorter_than_a_window_gives_no_estimate(flight, duration):
    video = helpers.tracks(flight, duration=duration)
    estimator = method.load("path")
    assert estimator.estimate(video, dict(DEFAULT)) == []


# ---- the whole run, with simulated tracks in place of tracking

FAST = ["--n-shift", "200", "--n-guided", "20", "--skip-baselines", "1"]


@pytest.fixture
def folder(tmp_path, monkeypatch, flight, video, rates):
    """A folder with one video and its log."""
    d = tmp_path / "flights"
    d.mkdir()
    helpers.write_dji_mp4(str(d / "v.mp4"), n=video.n_frames)
    flight.log(str(d / "LOG.csv"))

    def prepare(video_path, cfg, cache, focal=None):
        V = copy.copy(video)
        V.lens, V.readout = "test", 0.0
        tracks = dict(T=V.T, n_frames=V.n_frames, secs=1.0, cached=True, luma=np.full(9, 120.0))
        return mp4meta.read(video_path), V, rates, tracks

    monkeypatch.setattr(videofile, "prepare", prepare)
    return d


def calibrate(folder):
    entry = dict(readout_ms=7.5, se_ms=0.1, method="led")
    (folder / "calibration.json").write_text(json.dumps({"3840x2160@120": entry}))


def summary_row(folder, results="rstach_results"):
    with open(folder / results / "summary.csv", newline="") as f:
        return next(csv.DictReader(f))


def test_run_refuses_without_calibration(folder):
    assert cli.main(["run", str(folder)] + FAST) == 0
    row = summary_row(folder)
    assert row["verdict"] == "INVALID" and "no readout calibration" in row["reason"]
    assert not (folder / "rstach_results/estimates/v.csv").exists()


def test_erpm_changes_the_score_and_not_the_estimates(folder):
    calibrate(folder)
    cli.main(["run", str(folder)] + FAST)
    before = summary_row(folder)
    estimates = (folder / "rstach_results/estimates/v.csv").read_bytes()
    assert before["log"] == "LOG"
    assert float(before["hit_rate"]) > 0.8 and float(before["p_shift_err"]) < 0.05

    header, *lines = (folder / "LOG.csv").read_text().splitlines()
    changed = [",".join(line.split(",")[:-4] + [" 9999"] * 4) for line in lines]
    (folder / "LOG.csv").write_text("\n".join([header, *changed]) + "\n")
    cli.main(["run", str(folder), "-o", str(folder / "rstach_results2")] + FAST)
    after = summary_row(folder, "rstach_results2")
    assert (folder / "rstach_results2/estimates/v.csv").read_bytes() == estimates
    assert before["readout_ms"] == after["readout_ms"] == "7.5"
    assert float(after["hit_rate"] or 0) < 0.2


def test_estimates_are_written_before_erpm_is_read(folder, monkeypatch):
    calibrate(folder)
    hashes = folder / "rstach_results/estimates/SHA256SUMS"
    written, truth = [], logs.truth

    def spy(log, n_poles):
        written.append(hashes.exists())
        return truth(log, n_poles)

    monkeypatch.setattr(logs, "truth", spy)
    cli.main(["run", str(folder)] + FAST)
    assert written and all(written)


def test_stabilized_file_is_invalid(folder, video):
    calibrate(folder)
    helpers.write_dji_mp4(str(folder / "v.mp4"), n=video.n_frames, eis=1)
    cli.main(["run", str(folder)] + FAST)
    row = summary_row(folder)
    assert row["verdict"] == "INVALID" and "RockSteady" in row["reason"]
    assert "stabilization was on" in row["warnings"] and not row["hit_rate"]


def test_flight_with_no_calls_is_reported(folder, tmp_path):
    """A flight in which nothing is called must end in a verdict, not in an error."""
    calibrate(folder)
    p = tmp_path / "silent.py"
    p.write_text(PLUGIN)
    assert cli.main(["run", str(folder), "--method", f"{p}:Mine"]) == 0
    row = summary_row(folder)
    assert row["verdict"] in ("NO-GO", "INVALID") and row["mark4_blind"] == "0"


def test_weak_band_warning_changes_no_estimate(folder):
    """Logged speeds near a multiple of the frame rate give a warning and nothing else."""
    calibrate(folder)
    warnings, results = [], []
    for guard in ("0.125", "0.45"):  # the wide guard puts every rotor in a weak band
        assert cli.main(["run", str(folder), "--guard", guard] + FAST) == 0
        row = summary_row(folder)
        estimates = (folder / "rstach_results/estimates/v.csv").read_bytes()
        warnings.append(row["warnings"])
        results.append((estimates, row["verdict"], row["hit_rate"]))
    assert "weak bands" not in warnings[0] and "weak bands" in warnings[1]
    assert results[0] == results[1]
