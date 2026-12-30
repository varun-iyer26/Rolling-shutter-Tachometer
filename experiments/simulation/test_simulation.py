"""Tests of the simulator on synthetic flight segments; no flight data are needed."""

import json

import detection_rates
import numpy as np
import pytest
import run_hover
from estimators import (
    estimate_path,
    estimate_tone,
    guided_statistics,
    make_condition,
    pair_statistics,
)
from segments import N_SEGMENTS, load_segments, synthetic_segments
from simulator import flow_jacobian, simulate


@pytest.fixture(scope="module")
def segments(tmp_path_factory):
    path = tmp_path_factory.mktemp("segments") / "segments.txt"
    path.write_text(synthetic_segments(seed=0))
    return load_segments(path)


@pytest.fixture(scope="module")
def stats(segments):
    clip = simulate(segments[0], np.random.default_rng(0), duration=1.1, n_features=120)
    return pair_statistics(clip)


def test_missing_segment_file_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="private flight logs.*segments.py"):
        load_segments(tmp_path / "none.txt")


def test_malformed_segment_is_reported_with_its_line(tmp_path):
    path = tmp_path / "segments.txt"
    path.write_text("# comment\nS flight1 1.0 | 600 600 ; 600 600\n")
    with pytest.raises(ValueError, match="line 2"):
        load_segments(path)


def test_synthetic_segments_are_marked_and_complete(segments):
    assert len(segments) == N_SEGMENTS
    assert all(s.synthetic for s in segments)
    assert {s.kind for s in segments} == {"S", "F"}
    assert all(200 < s.samples[:4].min() and s.samples[:4].max() < 520 for s in segments)


def test_flight_labels_follow_the_order_of_appearance(tmp_path):
    row = " ".join(["660"] * 20)
    body = ";".join([row] * 7)
    labels = ["x1", "y2", "x1a"] + ["y2b"] * (N_SEGMENTS - 3)
    path = tmp_path / "segments.txt"
    path.write_text("\n".join(f"S {label} 1.2 | {body}" for label in labels))
    loaded = load_segments(path)
    assert [s.flight for s in loaded[:4]] == ["flight1", "flight2", "flight1", "flight2"]
    assert [s.label for s in loaded[:4]] == ["flight1", "flight2", "flight1a", "flight2b"]


def test_flow_jacobian_matches_projection():
    x, y, focal, angle = 0.3, -0.2, 1000.0, 1e-6
    J = flow_jacobian(np.array([x]), np.array([y]), focal)[0]
    point = np.array([x, y, 1.0])
    for axis in range(3):
        turned = point - np.cross(angle * np.eye(3)[axis], point)
        moved = focal * (turned[:2] / turned[2] - point[:2]) / angle
        assert moved == pytest.approx(J[:, axis], rel=1e-4)


def test_strong_vibration_is_found(stats):
    P = len(stats.clip.pair_times)
    condition = make_condition(stats, 0, P, scale=3.0)
    null = make_condition(stats, 0, P, vibration=False)
    f, score, times = estimate_path(stats, 0, P, condition)
    truth = np.stack([np.interp(times, stats.clip.times, s) for s in stats.clip.speed])
    assert np.median(abs(truth - f).min(0)) < 3
    assert score > 2 * estimate_path(stats, 0, P, null)[1]
    guided = guided_statistics(stats, 0, P, condition).max()
    assert guided > 2 * guided_statistics(stats, 0, P, null).max()


def test_condition_equals_direct_sum_of_channels(stats):
    """The weights reproduce the residual of explicitly added channels."""
    condition = make_condition(stats, 0, 5, mount_hz=150.0)
    total = sum(condition.weights @ g @ condition.weights for g in stats.gram[:5])
    assert condition.residual == pytest.approx(total)
    assert np.all(condition.amplitude > 0)


def test_tone_estimate_stays_outside_the_guard_bands(stats):
    P = len(stats.clip.pair_times)
    f, _ = estimate_tone(stats, 0, P, make_condition(stats, 0, P, vibration=False))
    assert abs((f + 30) % 60 - 30) >= 8


def test_records_lead_to_calls(segments, tmp_path):
    """Threshold and hit rule on made-up statistics."""
    base = dict(cfg="main", est="path", T=1.0, kind="S", strong=0.0, amp=[0.1])
    records = []
    for j in range(2 * N_SEGMENTS):
        common = dict(base, j=j, seg=j % N_SEGMENTS, fl=segments[j % N_SEGMENTS].label)
        records.append(dict(common, tag="null", stat=j / 100, near=50.0))
        records.append(dict(common, tag="mountR", stat=10.0, near=1.0 if j % 2 else 9.0))
    (tmp_path / "raw_main_0.jsonl").write_text("\n".join(map(json.dumps, records)))
    loaded = detection_rates.load_records(tmp_path)
    detected = [r for r in loaded if r["tag"] == "mountR"]
    assert all(r["call"] for r in detected)
    assert sum(map(detection_rates.is_hit, detected)) == N_SEGMENTS


def test_trial_is_repeatable(segments):
    first = run_hover.trial(segments, "n100", 0)
    assert first == run_hover.trial(segments, "n100", 0)
    assert {r["tag"] for r in first} >= {"null", "mountR", "mount100", "amp0.1"}
