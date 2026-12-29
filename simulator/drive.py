"""Reads one recorded drive from the nuScenes dataset: frame times and turn signals.

Needs the camera data and the CAN bus expansion. The dataset is not included; see
https://www.nuscenes.org/nuscenes. No images are opened here, only their times.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

from scheduler import Situation

CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
]

# The recorded signal follows the blinking bulb, so it drops to 0 between blinks.
# Treat a signal as on until it has been dark for this long.
SIGNAL_HOLD_MS = 2000.0


@dataclass(frozen=True)
class TurnSignal:
    """One side's turn signal."""

    lit_ms: list[float]  # when the bulb was seen lit, in increasing order

    def is_on(self, now_ms: float) -> bool:
        """Uses only readings up to now, as a scheduler in a car would have to."""
        seen = bisect_right(self.lit_ms, now_ms)
        return seen > 0 and now_ms - self.lit_ms[seen - 1] <= SIGNAL_HOLD_MS


@dataclass(frozen=True)
class Drive:
    """A recorded drive. Times are in milliseconds from its first camera frame."""

    frames_ms: list[list[float]]  # one list per camera, in the order of CAMERAS
    left: TurnSignal
    right: TurnSignal

    @property
    def duration_ms(self) -> float:
        return max(times[-1] for times in self.frames_ms)

    def situations(self, now_ms: float) -> list[Situation]:
        """Every drive so far goes forward. A signal matters to both cameras on its side."""
        left, right = self.left.is_on(now_ms), self.right.is_on(now_ms)
        return [
            Situation(
                in_travel_direction=name == "CAM_FRONT",
                signal_on=(left and name.endswith("LEFT")) or (right and name.endswith("RIGHT")),
            )
            for name in CAMERAS
        ]


def load_drive(tables: Path, can_bus: Path, scene_name: str) -> Drive:
    """Load one scene.

    tables is the folder with scene.json, and can_bus the one with the CAN files.
    """

    def table(name: str) -> list[dict]:
        return json.loads((tables / f"{name}.json").read_text())

    scene = next((each for each in table("scene") if each["name"] == scene_name), None)
    if scene is None:
        raise ValueError(f"no scene called {scene_name} in {tables}")

    # An image points to its sample (and so its scene), and to its camera's name
    # through the calibration and sensor tables.
    samples = {s["token"] for s in table("sample") if s["scene_token"] == scene["token"]}
    channels = {sensor["token"]: sensor["channel"] for sensor in table("sensor")}
    cameras = {c["token"]: channels[c["sensor_token"]] for c in table("calibrated_sensor")}
    times_us: dict[str, list[int]] = {name: [] for name in CAMERAS}
    for image in table("sample_data"):
        camera = cameras[image["calibrated_sensor_token"]]
        if camera in times_us and image["sample_token"] in samples:
            times_us[camera].append(image["timestamp"])

    start_us = min(min(times) for times in times_us.values())

    def since_start(times: list[int]) -> list[float]:
        return [(time - start_us) / 1000 for time in sorted(times)]

    messages = json.loads((can_bus / f"{scene_name}_vehicle_monitor.json").read_text())

    def signal(name: str) -> TurnSignal:
        return TurnSignal(since_start([m["utime"] for m in messages if m[name]]))

    return Drive(
        frames_ms=[since_start(times_us[name]) for name in CAMERAS],
        left=signal("left_signal"),
        right=signal("right_signal"),
    )
