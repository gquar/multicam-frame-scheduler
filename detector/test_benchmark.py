import csv

import benchmark
import pytest
import torch
from benchmark import choose, percentile, pick_images, time_detectors
from detectors import Detections
from PIL import Image


class FakeDetector:
    """Finds a fixed number of objects and remembers each call."""

    def __init__(self, name, calls, objects=2):
        self.name, self.calls, self.objects = name, calls, objects

    def detect(self, frame):
        assert frame.shape == (720, 1280, 3)
        self.calls.append(self.name)
        n = self.objects
        return Detections(torch.zeros(n, 4), torch.ones(n), ["car"] * n)


@pytest.fixture
def folder(tmp_path):
    for camera in ("back", "front"):
        (tmp_path / camera).mkdir()
        for i in range(5):
            Image.new("RGB", (160, 90)).save(tmp_path / camera / f"{i}.jpg")
    return tmp_path


def test_percentile_worked_out_by_hand():
    values = [30, 10, 20, 40]
    assert [percentile(values, p) for p in (25, 50, 51, 99, 100)] == [10, 20, 30, 40, 40]
    assert percentile(list(range(1, 601)), 99) == 594  # six slower ones remain


def test_images_are_spread_over_every_camera(folder):
    picked = [(p.parent.name, p.name) for p in pick_images(folder, 4)]
    assert picked == [("back", "0.jpg"), ("back", "2.jpg"), ("front", "0.jpg"), ("front", "2.jpg")]
    assert len(pick_images(folder, 99)) == 10
    with pytest.raises(FileNotFoundError):
        pick_images(folder / "missing", 4)


def test_detectors_take_turns_after_their_warmups(folder):
    calls = []
    detectors = {name: FakeDetector(name, calls) for name in "ab"}
    waits = []
    timings = time_detectors(
        detectors, pick_images(folder, 2), lambda: waits.append(len(calls)), warmups=3
    )
    assert calls == list("aaabbb" + "abab")
    assert waits == [6, 7, 7, 8, 8, 9, 9, 10]  # just before and after each timed call
    assert [t.model for t in timings] == list("abab")
    assert all(t.objects == 2 and t.ms > 0 for t in timings)


def test_chooses_the_most_accurate_model_within_both_limits():
    accuracy = {"small": 20, "good": 40, "slow": 50, "spiky": 60}
    times = {
        "small": [5.0] * 100,
        "good": [20.0] * 99 + [90.0],  # one very slow frame in 100 is allowed
        "slow": [20.1] * 100,
        "spiky": [10.0] * 98 + [40.1] * 2,
    }
    assert choose(times, accuracy) == "good"
    assert choose({"slow": times["slow"]}, accuracy) is None


def test_the_whole_program_runs_and_saves_every_time(folder, tmp_path, monkeypatch, capsys):
    calls = []
    fakes = {
        name: benchmark.CANDIDATES[name].__class__(map_, lambda device: FakeDetector("x", calls))
        for name, map_ in (("ssdlite320", 21.3), ("yolox-m", 46.9))
    }
    monkeypatch.setattr(benchmark, "CANDIDATES", fakes)
    out = tmp_path / "times.csv"
    monkeypatch.setattr("sys.argv", ["b", str(folder), "--frames", "3", "--csv", str(out)])
    benchmark.main()
    assert "p99 <= 40 ms: yolox-m" in capsys.readouterr().out
    with out.open() as file:
        assert len(list(csv.DictReader(file))) == 6
