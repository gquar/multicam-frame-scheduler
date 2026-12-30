import json
from dataclasses import replace

import pytest
import replay
from drive import (
    ARGOVERSE_CAMERAS,
    NUSCENES_CAMERAS,
    SHRUNK_MOTION_MS,
    Drive,
    TurnSignal,
    load_argoverse,
    load_nuscenes,
)
from policies import NewestFrameFirst
from simulation import Camera, RecordedCamera, simulate

START_US = 1_500_000_000_000_000


def write_dataset(folder):
    """A tiny dataset in the nuScenes format: two scenes, six cameras and a lidar."""
    sensors = [*NUSCENES_CAMERAS, "LIDAR_TOP"]
    tables = {
        "scene": [{"token": "s1", "name": "scene-1"}, {"token": "s2", "name": "scene-2"}],
        "sample": [{"token": "a", "scene_token": "s1"}, {"token": "b", "scene_token": "s2"}],
        "sensor": [{"token": f"sensor-{name}", "channel": name} for name in sensors],
        "calibrated_sensor": [
            {"token": f"cal-{name}", "sensor_token": f"sensor-{name}"} for name in sensors
        ],
        "sample_data": [],
    }

    def add(name, sample, ms):
        tables["sample_data"].append(
            {
                "calibrated_sensor_token": f"cal-{name}",
                "sample_token": sample,
                "timestamp": START_US + ms * 1000,
            }
        )

    for i, name in enumerate(NUSCENES_CAMERAS):
        for ms in (300, 100, 0):  # not in order, as in the real tables
            add(name, "a", ms + i)
        add(name, "b", 9000)  # another scene
    add("LIDAR_TOP", "a", -50)  # earlier than any camera
    for name, rows in tables.items():
        (folder / f"{name}.json").write_text(json.dumps(rows))

    messages = [
        {"utime": START_US + ms * 1000, "left_signal": left, "right_signal": 0}
        for ms, left in ((-10, 0), (50, 1), (150, 0), (250, 1))
    ]
    (folder / "scene-1_vehicle_monitor.json").write_text(json.dumps(messages))


def test_loads_only_this_scenes_camera_frames_and_signals(tmp_path):
    write_dataset(tmp_path)
    drive = load_nuscenes(tmp_path, tmp_path, "scene-1")
    assert drive.frames_ms == [[i, 100 + i, 300 + i] for i in range(6)]
    assert drive.left.lit_ms == [50, 250]
    assert drive.right.lit_ms == []
    assert drive.duration_ms == 305
    with pytest.raises(ValueError, match="scene-9"):
        load_nuscenes(tmp_path, tmp_path, "scene-9")


def test_a_blinking_signal_stays_on_until_two_dark_seconds():
    signal = TurnSignal([1000, 2500])
    expected = {999: False, 1000: True, 1700: True, 2500: True, 4500: True, 4501: False}
    assert {now: signal.is_on(now) for now in expected} == expected
    assert not TurnSignal([]).is_on(1000)


def test_a_signal_does_not_look_ahead():
    # Dark for 3 s between readings: it goes off at 2,000 and on again at 3,000.
    signal = TurnSignal([0, 3000])
    assert [signal.is_on(now) for now in (2000, 2500, 2999, 3000)] == [True, False, False, True]


def test_a_signal_matters_to_every_camera_on_its_side():
    drive = Drive(
        NUSCENES_CAMERAS, [[0.0]] * 6, 100, left=TurnSignal([0]), right=TurnSignal([5000])
    )
    on = [
        {n for n, s in zip(NUSCENES_CAMERAS, drive.situations(now), strict=True) if s.signal_on}
        for now in (100, 3000, 5000)
    ]
    assert on == [
        {"CAM_FRONT_LEFT", "CAM_BACK_LEFT"},
        set(),
        {"CAM_FRONT_RIGHT", "CAM_BACK_RIGHT"},
    ]
    ahead = [s.in_travel_direction for s in drive.situations(100)]
    assert ahead == [True, False, False, False, False, False]

    drive = Drive(ARGOVERSE_CAMERAS, [[0.0]] * 7, 50, right=TurnSignal([0]))
    on = {n for n, s in zip(ARGOVERSE_CAMERAS, drive.situations(0), strict=True) if s.signal_on}
    assert on == {"ring_front_right", "ring_side_right", "ring_rear_right"}


def write_log(folder, frames=3):
    """A tiny Argoverse 2 log: a frame every 50 ms, each camera 5 ms after the last."""
    for i, name in enumerate([*ARGOVERSE_CAMERAS, "stereo_front_left"]):
        images = folder / "sensors" / "cameras" / name
        images.mkdir(parents=True)
        for frame in range(frames):
            time_ns = 315_966_265_000_000_000 + (frame * 50 + i * 5) * 1_000_000
            (images / f"{time_ns}.jpg").touch()


def test_loads_argoverse_times_from_the_image_names(tmp_path):
    write_log(tmp_path)
    drive = load_argoverse(tmp_path)
    assert drive.frames_ms == [[i * 5, 50 + i * 5, 100 + i * 5] for i in range(7)]
    assert not any(s.signal_on for s in drive.situations(50))
    with pytest.raises(ValueError, match="ring_front_center"):
        load_argoverse(tmp_path / "missing")


def test_plans_with_the_median_and_reserves_for_the_slowest():
    motion = 0.5
    planned, reserve = replay.plan([10, 14, 12], cameras=6, motion_ms=motion)
    assert planned == pytest.approx(12 + 2 * motion)
    assert planned + reserve == pytest.approx(14 + 6 * motion)


def test_measured_times_are_the_ones_reported():
    times = sorted(replay.load_times())
    assert len(times) == 1200
    assert (times[0], times[-1]) == (12.248, 13.957)  # as in decision 5

    full_size = sorted(replay.load_times(replay.FULL_SIZE_TIMES))
    assert len(full_size) == 2234
    assert (round(full_size[1117], 2), round(full_size[-1], 2)) == (13.82, 16.96)


def test_motion_time_depends_on_the_picture_size(tmp_path):
    write_log(tmp_path, frames=100)
    drive = load_argoverse(tmp_path)
    assert drive.motion_ms == SHRUNK_MOTION_MS
    heavier = replace(drive, motion_ms=2.0)
    usual, slow = (
        len(replay.replay(each, [12.6], limit_ms=150)["newest first"].results)
        for each in (drive, heavier)
    )
    assert slow < usual


def test_urgency_helps_the_front_camera_only_when_overloaded(tmp_path):
    write_log(tmp_path, frames=100)
    drive = load_argoverse(tmp_path)
    reports = replay.replay(drive, [12.6], limit_ms=150)
    rates = {
        name: [report.results_per_second(c, 0, drive.duration_ms) for c in range(7)]
        for name, report in reports.items()
    }
    assert rates["urgent first"][0] > 1.5 * rates["newest first"][0]
    others = rates["urgent first"][1:]  # equally urgent, so none is favored
    assert max(others) < 1.1 * min(others)
    assert all(r.missed_limits(c, 150) == 0 for r in reports.values() for c in range(7))

    # at a third of the load, both policies have time for every frame
    light = replace(drive, frames_ms=[times[::3] for times in drive.frames_ms])
    for report in replay.replay(light, [12.6], limit_ms=150).values():
        assert report.skipped == 0


def test_a_signal_helps_its_side_without_a_shorter_limit(tmp_path):
    write_log(tmp_path, frames=100)
    drive = replace(load_argoverse(tmp_path), left=replay.pretend_signal(0, 5))
    report = replay.replay(drive, [12.6], limit_ms=150)["urgent first"]
    front, *sides = [report.results_per_second(c, 0, drive.duration_ms) for c in range(7)]
    assert min(sides[0::2]) > 1.3 * max(sides[1::2])  # left cameras against right
    assert front > max(sides)
    assert all(report.missed_limits(c, 150) == 0 for c in range(7))


def test_a_pretend_signal_is_reported_as_made_up(tmp_path, monkeypatch, capsys):
    write_log(tmp_path, frames=100)
    monkeypatch.setattr(
        "sys.argv", ["r", "argoverse", str(tmp_path), "--pretend-left-signal", "1", "2"]
        + ["--signal-limit", "100"],
    )
    replay.main()
    printed = capsys.readouterr().out
    assert "The turn signal is made up." in printed
    assert "shorter limit while signaling" in printed


def test_recorded_times_give_the_same_run_as_an_even_camera():
    even = simulate([Camera(10, offset_ms=5)], NewestFrameFirst([100]), 25, duration_ms=100)
    times = [5.0 + 10 * i for i in range(10)]
    recorded = simulate([RecordedCamera(times)], NewestFrameFirst([100]), 25, duration_ms=100)
    assert recorded == even


def test_a_recording_can_end_before_the_run_does():
    report = simulate([RecordedCamera([0, 10])], NewestFrameFirst([100]), 5, duration_ms=100)
    assert [r.finished_ms for r in report.results] == [5, 15]
    assert report.produced == 2


def test_replay_runs_every_policy_on_the_same_frames(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path)
    folder = str(tmp_path)
    scene = ["--scene", "scene-1", "--signal-limit", "150"]
    monkeypatch.setattr("sys.argv", ["r", "nuscenes", folder, folder, *scene])
    replay.main()
    printed = capsys.readouterr().out
    assert "18 frames in 0.3 s" in printed
    drive = load_nuscenes(tmp_path, tmp_path, "scene-1")
    reports = replay.replay(drive, [12.6], limit_ms=200, signal_limit_ms=150)
    assert len(reports) == 3
    for name, report in reports.items():
        assert name in printed
        assert report.produced == 18


def test_one_silent_camera_does_not_stop_urgency_for_the_rest(tmp_path):
    write_log(tmp_path, frames=100)
    drive = load_argoverse(tmp_path)
    broken = drive.silence("ring_rear_right", 1000, 1e9)
    report = replay.replay(broken, [12.6], limit_ms=150)["urgent first"]
    assert report.results_per_second(0, 1500, 4500) == pytest.approx(20, abs=0.5)
    assert all(report.missed_limits(c, 150) == 0 for c in range(6))


def test_a_camera_that_returns_is_served_within_two_turns(tmp_path):
    write_log(tmp_path, frames=100)
    drive = load_argoverse(tmp_path).silence("ring_rear_right", 1000, 3000)
    report = replay.replay(drive, [12.6], limit_ms=150)["urgent first"]
    back_ms = next(t for t in drive.frames_ms[6] if t >= 3000)
    first = next(r for r in report.results if r.frame.camera == 6 and r.finished_ms > back_ms)
    # One turn may already be running. It is the most overdue, so it goes next.
    assert first.finished_ms - back_ms < 2 * (12.6 + 7 * drive.motion_ms)


def test_the_replay_reports_a_silent_camera(tmp_path, monkeypatch, capsys):
    write_log(tmp_path, frames=100)
    assert replay.find_alerts(load_argoverse(tmp_path)) == []
    command = ["r", "argoverse", str(tmp_path), "--silence"]
    monkeypatch.setattr("sys.argv", [*command, "ring_front_left", "1", "2"])
    replay.main()
    # Its last frame is at 0.955 s, so the alert is 3.5 frames of 50 ms later.
    assert "ring_front_left is silent, raised at 1.13 s until 2.00 s." in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", [*command, "no_such_camera", "1", "2"])
    with pytest.raises(SystemExit):
        replay.main()
