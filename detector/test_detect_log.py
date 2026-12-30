import pytest
import torch
from detect_log import COLUMNS, count_boxes, detect_all, find_pictures
from detectors import Detections
from PIL import Image


class FindsRed:
    """Stands in for the model: finds one object in a red picture and none otherwise."""

    def detect(self, frame):
        found = 1 if frame[0, 0, 0] > 200 else 0
        boxes = torch.tensor([[1.0, 2.0, 3.0, 4.25]] * found).reshape(-1, 4)
        return Detections(boxes, torch.tensor([0.9] * found), ["car"] * found)


def test_saves_every_picture_even_with_nothing_in_it(tmp_path):
    for camera, time, color in (
        ("ring_front_center", 100, "red"),
        ("ring_front_center", 50, "blue"),
        ("stereo_front_left", 50, "red"),
    ):
        folder = tmp_path / "sensors" / "cameras" / camera
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 6), color).save(folder / f"{time}.jpg")

    pictures = find_pictures(tmp_path)
    assert [path.stem for path in pictures] == ["100", "50"]  # not the stereo camera
    rows, times_ms = detect_all(FindsRed(), pictures, wait=lambda: None)
    first, second = (f"{ms:.3f}" for ms in times_ms)
    assert rows == [
        ["ring_front_center", "100", first, "car", "0.900", "1.0", "2.0", "3.0", "4.2"],
        ["ring_front_center", "50", second, "", "", "", "", "", ""],
    ]
    assert count_boxes(rows) == 1  # the blue picture has none
    assert all(len(row) == len(COLUMNS) for row in rows)


def test_an_empty_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_pictures(tmp_path)
