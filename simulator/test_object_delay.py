import csv

import numpy as np
import object_delay
import pyarrow as pa
import pyarrow.feather as feather
import pytest
from drive import ARGOVERSE_CAMERAS, load_argoverse
from labels import Camera, Labels, Pose, View
from object_delay import find_truth, follow, load_boxes, load_detect_times, match, overlap
from scheduler import Frame
from simulation import Report, Result

START_NS = 315_966_265_000_000_000
STILL = {"qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "tx_m": 0.0, "ty_m": 0.0, "tz_m": 0.0}
# Turns a camera's directions (right, down, forward) into the car's (forward, left, up).
FORWARD = {**STILL, "qw": 0.5, "qx": -0.5, "qy": 0.5, "qz": -0.5}

CAMERA = Camera(
    Pose.from_row(FORWARD),
    focal=np.array([1000.0, 1000]),
    center=np.array([500.0, 400]),
    size=np.array([1000.0, 800]),
)


def cube(x, y=0.0, z=0.0, side=2.0):
    """The corners of a cube, measured from the car."""
    half = side / 2
    signs = [(a, b, c) for a in (-half, half) for b in (-half, half) for c in (-half, half)]
    return np.array([x, y, z]) + np.array(signs)


def test_draws_a_cube_ahead_of_the_car():
    # The near face is 9 m away and reaches 1 m to each side: 1000 * 1 / 9 = 111 pixels.
    box = CAMERA.draw(cube(10))
    assert box == pytest.approx([500 - 111.1, 400 - 111.1, 500 + 111.1, 400 + 111.1], abs=0.1)
    # Left of the car is left in the picture, and up is up.
    left, top, right, bottom = CAMERA.draw(cube(10, y=2, z=1))
    assert right < 500 and bottom <= 400


def test_does_not_draw_what_is_behind_tiny_or_mostly_outside():
    assert CAMERA.draw(cube(-10)) is None
    assert CAMERA.draw(cube(200)) is None  # 10 pixels wide
    # Reaches from 1000 * 6.6 / 9 = 733 to 1000 * 4.6 / 11 = 418 pixels left of the
    # middle, and the picture ends at 500: 82 of 315 pixels, or 26%, are inside.
    assert CAMERA.draw(cube(10, y=5.6)) is None
    assert CAMERA.draw(cube(10, y=5.4)) is not None  # 32%
    box = CAMERA.draw(cube(1, y=1.5))  # partly beside the lens, so cut off
    assert box is not None and box.min() >= 0 and box[2] <= 1000


def write_log(folder, frames=60, leader=False):
    """The car drives forward at 10 m/s past a parked car 30 m ahead.

    leader adds another car that drives at the same speed, always 20 m ahead.

    Every camera faces forward. Labels every 100 ms, pictures every 50 ms.
    """
    for name in ARGOVERSE_CAMERAS:
        images = folder / "sensors" / "cameras" / name
        images.mkdir(parents=True)
        for i in range(frames):
            (images / f"{START_NS + i * 50_000_000}.jpg").touch()

    def write(name, rows):
        path = folder / f"{name}.feather"
        path.parent.mkdir(exist_ok=True)
        feather.write_feather(pa.Table.from_pylist(rows), path)

    times = [START_NS + i * 50_000_000 for i in range(-2, frames + 2)]
    meters = [10 * (time - START_NS) / 1e9 for time in times]
    write(
        "city_SE3_egovehicle",
        [{"timestamp_ns": t, **STILL, "tx_m": x} for t, x in zip(times, meters)],
    )
    parked = {"track_uuid": "parked", "category": "REGULAR_VEHICLE", **STILL}
    size = {"length_m": 2.0, "width_m": 2.0, "height_m": 2.0, "num_interior_pts": 9}
    write(
        "annotations",
        [
            row
            for t, x in list(zip(times, meters))[::2]
            for row in (
                {"timestamp_ns": t, **parked, **size, "tx_m": 30 - x},
                {"timestamp_ns": t, **parked, **size, "track_uuid": "far", "tx_m": 90 - x},
                {"timestamp_ns": t, **parked, **size, "track_uuid": "sign", "category": "SIGN"},
                {"timestamp_ns": t, **parked, **size, "track_uuid": "leader", "tx_m": 20.0},
            )
            if leader or row["track_uuid"] != "leader"
        ],
    )
    mounts = [{"sensor_name": name, **FORWARD} for name in ARGOVERSE_CAMERAS]
    write("calibration/egovehicle_SE3_sensor", mounts)
    lens = {"fx_px": 1000.0, "fy_px": 1000.0, "cx_px": 500.0, "cy_px": 400.0}
    lens |= {"width_px": 1000, "height_px": 800}
    write("calibration/intrinsics", [{"sensor_name": n, **lens} for n in ARGOVERSE_CAMERAS])


def test_labels_are_moved_to_the_moment_of_the_picture(tmp_path):
    write_log(tmp_path)
    labels = Labels(tmp_path)
    for i in (0, 1):  # with a label at the same moment, and halfway between two
        (view,) = labels.views("ring_front_center", START_NS + i * 50_000_000)
        assert (view.object, view.kind) == ("parked", "vehicle")
        assert view.distance_m == pytest.approx(30 - 0.5 * i)
        assert view.box[2] == pytest.approx(500 + 1000 / (29 - 0.5 * i))


def test_a_moving_object_is_moved_too(tmp_path):
    write_log(tmp_path, leader=True)
    for i in (0, 1):
        views = Labels(tmp_path).views("ring_front_center", START_NS + i * 50_000_000)
        distances = {view.object: view.distance_m for view in views}
        assert distances["leader"] == pytest.approx(20)


def view(name, box, kind="vehicle"):
    return View(name, kind, 10.0, np.array(box, dtype=float))


def test_overlap_by_hand():
    a = np.array([0.0, 0, 10, 10])
    assert overlap(a, a) == 1
    assert overlap(a, np.array([5.0, 0, 15, 10])) == pytest.approx(50 / 150)
    assert overlap(a, np.array([10.0, 0, 20, 10])) == 0


def test_each_box_counts_for_one_object_of_the_right_type():
    views = [view("a", [0, 0, 10, 10]), view("b", [1, 0, 11, 10]), view("c", [50, 0, 60, 10])]
    car = ("car", np.array([1.0, 0, 11, 10]))
    assert match(views, [car]) == {"b"}  # the better overlap wins
    assert match(views, [car, ("truck", np.array([0.0, 0, 10, 10]))]) == {"a", "b"}
    assert match(views, [("person", np.array([50.0, 0, 60, 10]))]) == set()
    assert match([view("d", [0, 0, 10, 10], "cyclist")], [("person", views[0].box)]) == {"d"}
    # A quarter overlap is not enough.
    assert match(views[:1], [("car", np.array([6.0, 0, 16, 10]))]) == set()


def report_of(*frames):
    """A report with these (camera, captured, finished) results."""
    results = [Result(Frame(c, captured), captured, finished) for c, captured, finished in frames]
    return Report(results, 0, 0, 0, camera_count=2, duration_ms=1000)


def test_follows_an_object_by_hand():
    sightings = [(0, 100.0), (0, 200.0), (1, 300.0)]
    # The picture at 100 was skipped, and the one at 150 doesn't show it.
    seen = follow(sightings, report_of((1, 150, 160), (0, 200, 220)))
    assert seen.first_ms == 120
    # Its age grows from 0 to 120, drops to 20, then grows to 100 by the end.
    assert seen.age_ms == pytest.approx((120 * 60 + 80 * 60) / 200)
    assert seen.in_view_ms == 200

    never = follow(sightings, report_of((1, 150, 160)))
    assert never.first_ms is None
    assert never.age_ms == pytest.approx(100)


def write_boxes(folder, log, first=0):
    """The detector finds the parked car from picture number first, in the front camera."""
    labels = Labels(log)
    path = folder / "boxes.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        sides = ["left", "top", "right", "bottom"]
        writer.writerow(["camera", "timestamp_ns", "detect_ms", "name", "score", *sides])
        for camera in ARGOVERSE_CAMERAS:
            for i in range(60):
                time_ns = START_NS + i * 50_000_000
                views = labels.views(camera, time_ns)
                if camera == "ring_front_center" and i >= first and views:
                    writer.writerow([camera, time_ns, 12.5, "car", 0.9, *views[0].box])
                else:
                    writer.writerow([camera, time_ns, 12.5, *[""] * 6])
    return path


def test_the_detector_must_have_run_on_every_picture(tmp_path):
    write_log(tmp_path)
    boxes = load_boxes(write_boxes(tmp_path, tmp_path))
    drive = load_argoverse(tmp_path)
    truth = find_truth(tmp_path, drive, boxes)
    assert truth.kinds == {"parked": "vehicle"}
    assert {camera for camera, _ in truth.sightings("parked")} == {0}
    del boxes["ring_side_left", START_NS]
    with pytest.raises(ValueError, match="ring_side_left"):
        find_truth(tmp_path, drive, boxes)


def test_counts_each_picture_once_in_the_detection_times(tmp_path):
    path = tmp_path / "boxes.csv"
    path.write_text(
        "camera,timestamp_ns,detect_ms,name,score,left,top,right,bottom\n"
        "ring_front_center,1,12.5,car,0.9,0,0,1,1\n"
        "ring_front_center,1,12.5,bus,0.8,0,0,1,1\n"
        "ring_front_center,2,14.0,,,,,,\n"
        "ring_side_left,1,13.0,,,,,,\n"
    )
    assert load_detect_times(path) == [12.5, 14.0, 13.0]


def test_prints_every_policy(tmp_path, monkeypatch, capsys):
    write_log(tmp_path)
    path = write_boxes(tmp_path, tmp_path, first=10)
    monkeypatch.setattr("sys.argv", ["o", str(tmp_path), str(path), "--runs", "2"])
    object_delay.main()
    printed = capsys.readouterr().out
    assert "1 labeled objects came into view." in printed
    assert "1 of the others appear after the recording starts." in printed
    assert "a median of 12.50 ms" in printed
    assert "every picture, instantly" in printed
    assert "newest first" in printed and "urgent first" in printed
