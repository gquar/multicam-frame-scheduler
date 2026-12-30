"""Works out where the labeled objects of an Argoverse 2 log appear in each picture.

Labels are 3D boxes around objects, 10 times per second, measured from the car.
Pictures are taken at other moments, 20 times per second, while the car and the
objects move. So for each picture, this moves each box to where it was at that
moment and draws it as the camera would see it.

A Pose is a rotation and a position. pose.apply turns points measured from one
thing (a camera, say) into points measured from another (the car).
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

MAX_DISTANCE_M = 50.0
MIN_SIDE_PX = 20.0  # smaller boxes would mostly test the detector's eyesight
# An object counts as in view if this share of its box is inside the picture. A box
# right beside the lens is drawn enormous, so filling enough of the picture will do.
MIN_IN_VIEW = 0.3
MIN_OF_PICTURE = 0.1
NEAR_M = 0.1  # anything closer to the camera's lens, or behind it, can't be drawn

KINDS = {
    "REGULAR_VEHICLE": "vehicle",
    "LARGE_VEHICLE": "vehicle",
    "BOX_TRUCK": "vehicle",
    "TRUCK": "vehicle",
    "TRUCK_CAB": "vehicle",
    "BUS": "vehicle",
    "SCHOOL_BUS": "vehicle",
    "ARTICULATED_BUS": "vehicle",
    "PEDESTRIAN": "pedestrian",
    "OFFICIAL_SIGNALER": "pedestrian",
    "WHEELCHAIR": "pedestrian",
    "BICYCLIST": "cyclist",
    "MOTORCYCLIST": "cyclist",
}

# The corners of a box of size 1, and the pairs of corners joined by an edge.
CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
EDGES = [(a, b) for a in range(8) for b in range(a) if np.abs(CORNERS[a] - CORNERS[b]).sum() == 1]


@dataclass(frozen=True)
class Pose:
    rotation: np.ndarray  # 3 by 3
    position: np.ndarray

    @staticmethod
    def from_row(row: dict) -> Pose:
        w, x, y, z = (row[name] for name in ("qw", "qx", "qy", "qz"))
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        return Pose(rotation, np.array([row["tx_m"], row["ty_m"], row["tz_m"]]))

    def apply(self, points: np.ndarray) -> np.ndarray:
        return points @ self.rotation.T + self.position

    def undo(self, points: np.ndarray) -> np.ndarray:
        return (points - self.position) @ self.rotation


@dataclass(frozen=True)
class Camera:
    pose: Pose  # measured from the car
    focal: np.ndarray  # x, y
    center: np.ndarray  # x, y
    size: np.ndarray  # width, height

    def draw(self, corners: np.ndarray) -> np.ndarray | None:
        """The rectangle around a 3D box in the picture: left, top, right, bottom.

        corners are measured from the car. Returns None if too little of the box is
        in the picture.
        """
        points = self.pose.undo(corners)  # x right, y down, z forward
        visible = [point for point in points if point[2] >= NEAR_M]
        for a, b in EDGES:  # cut the edges that pass behind the camera
            if (points[a][2] < NEAR_M) != (points[b][2] < NEAR_M):
                share = (NEAR_M - points[a][2]) / (points[b][2] - points[a][2])
                visible.append(points[a] + share * (points[b] - points[a]))
        if not visible:
            return None
        visible = np.array(visible)
        pixels = visible[:, :2] / visible[:, 2:] * self.focal + self.center
        low, high = pixels.min(axis=0), pixels.max(axis=0)
        low_in, high_in = np.clip(low, 0, self.size), np.clip(high, 0, self.size)
        sides = high_in - low_in
        enough = min(MIN_IN_VIEW * (high - low).prod(), MIN_OF_PICTURE * self.size.prod())
        if sides.min() < MIN_SIDE_PX or sides.prod() < enough:
            return None
        return np.concatenate([low_in, high_in])


@dataclass(frozen=True)
class Label:
    """One object at one moment."""

    time_ns: int
    pose: Pose  # measured from the city, so a parked car stays put
    size: np.ndarray  # length, width, height
    seen_by_lidar: bool  # if not, something is probably in the way


@dataclass(frozen=True)
class View:
    """One object in one picture."""

    object: str
    kind: str
    distance_m: float
    box: np.ndarray


class Labels:
    def __init__(self, log: Path) -> None:
        def rows(name: str) -> list[dict]:
            return feather.read_table(log / f"{name}.feather").to_pylist()

        self._car = {row["timestamp_ns"]: Pose.from_row(row) for row in rows("city_SE3_egovehicle")}
        mounts = {
            row["sensor_name"]: Pose.from_row(row)
            for row in rows("calibration/egovehicle_SE3_sensor")
        }
        self._cameras = {
            row["sensor_name"]: Camera(
                mounts[row["sensor_name"]],
                np.array([row["fx_px"], row["fy_px"]]),
                np.array([row["cx_px"], row["cy_px"]]),
                np.array([row["width_px"], row["height_px"]], dtype=float),
            )
            for row in rows("calibration/intrinsics")
        }
        self.kinds: dict[str, str] = {}  # by object
        self._labels: dict[str, list[Label]] = defaultdict(list)
        for row in sorted(rows("annotations"), key=lambda row: row["timestamp_ns"]):
            if row["category"] not in KINDS:
                continue
            car, pose = self._car[row["timestamp_ns"]], Pose.from_row(row)
            self.kinds[row["track_uuid"]] = KINDS[row["category"]]
            self._labels[row["track_uuid"]].append(
                Label(
                    row["timestamp_ns"],
                    Pose(car.rotation @ pose.rotation, car.apply(pose.position)),
                    np.array([row["length_m"], row["width_m"], row["height_m"]]),
                    row["num_interior_pts"] > 0,
                )
            )

    def views(self, camera: str, time_ns: int) -> list[View]:
        """The labeled objects in the picture this camera took at this time."""
        car = self._car[time_ns]
        found = []
        for name, labels in self._labels.items():
            after = bisect_right(labels, time_ns, key=lambda label: label.time_ns)
            if after == 0 or after == len(labels):
                continue  # not labeled yet, or not any more
            a, b = labels[after - 1], labels[after]
            share = (time_ns - a.time_ns) / (b.time_ns - a.time_ns)
            nearest = b if share > 0.5 else a
            if not nearest.seen_by_lidar:
                continue
            position = a.pose.position + share * (b.pose.position - a.pose.position)
            distance = float(np.linalg.norm(car.undo(position)[:2]))
            if distance > MAX_DISTANCE_M:
                continue
            corners = Pose(nearest.pose.rotation, position).apply(CORNERS * nearest.size)
            box = self._cameras[camera].draw(car.undo(corners))
            if box is not None:
                found.append(View(name, self.kinds[name], distance, box))
        return found
