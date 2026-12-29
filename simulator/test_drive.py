import json

import pytest
import replay
from drive import CAMERAS, Drive, TurnSignal, load_drive
from policies import NewestFrameFirst
from simulation import Camera, RecordedCamera, simulate

START_US = 1_500_000_000_000_000


def write_dataset(folder):
    """A tiny dataset in the nuScenes format: two scenes, six cameras and a lidar."""
    sensors = [*CAMERAS, "LIDAR_TOP"]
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

    for i, name in enumerate(CAMERAS):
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
    drive = load_drive(tmp_path, tmp_path, "scene-1")
    assert drive.frames_ms == [[i, 100 + i, 300 + i] for i in range(6)]
    assert drive.left.lit_ms == [50, 250]
    assert drive.right.lit_ms == []
    assert drive.duration_ms == 305
    with pytest.raises(ValueError, match="scene-9"):
        load_drive(tmp_path, tmp_path, "scene-9")


def test_a_blinking_signal_stays_on_until_two_dark_seconds():
    signal = TurnSignal([1000, 2500])
    expected = {999: False, 1000: True, 1700: True, 2500: True, 4500: True, 4501: False}
    assert {now: signal.is_on(now) for now in expected} == expected
    assert not TurnSignal([]).is_on(1000)


def test_a_signal_does_not_look_ahead():
    # Dark for 3 s between readings: it goes off at 2,000 and on again at 3,000.
    signal = TurnSignal([0, 3000])
    assert [signal.is_on(now) for now in (2000, 2500, 2999, 3000)] == [True, False, False, True]


def test_a_signal_matters_to_both_cameras_on_its_side():
    drive = Drive([[0.0]] * 6, left=TurnSignal([0]), right=TurnSignal([5000]))
    on = [
        {name for name, s in zip(CAMERAS, drive.situations(now), strict=True) if s.signal_on}
        for now in (100, 3000, 5000)
    ]
    assert on == [
        {"CAM_FRONT_LEFT", "CAM_BACK_LEFT"},
        set(),
        {"CAM_FRONT_RIGHT", "CAM_BACK_RIGHT"},
    ]
    ahead = [s.in_travel_direction for s in drive.situations(100)]
    assert ahead == [True, False, False, False, False, False]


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
    monkeypatch.setattr("sys.argv", ["r", str(tmp_path), str(tmp_path), "--scene", "scene-1"])
    replay.main()
    printed = capsys.readouterr().out
    assert "18 frames in 0.3 s" in printed
    reports = replay.replay(load_drive(tmp_path, tmp_path, "scene-1"), seed=1)
    for name, report in reports.items():
        assert name in printed
        assert report.produced == 18
