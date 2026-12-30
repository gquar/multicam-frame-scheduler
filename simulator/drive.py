"""Reads recorded drives: when each camera took a frame, and the turn signals.

- nuScenes: 6 cameras at about 12 frames per second, with turn signals. Needs the
  camera data and the CAN bus expansion: https://www.nuscenes.org/nuscenes
- Argoverse 2 (sensor dataset): 7 cameras at 20 frames per second, without turn
  signals: https://www.argoverse.org/av2.html

The datasets are not included. No images are opened here, only their times.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass, replace
from pathlib import Path

from compare import MOTION_MS
from scheduler import Situation

# The camera facing forward comes first in each list.
NUSCENES_CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
]
ARGOVERSE_CAMERAS = [
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_side_left",
    "ring_side_right",
    "ring_rear_left",
    "ring_rear_right",
]

# Argoverse pictures are about 2048x1550, so motion is estimated on ones shrunk to
# half that. This is the slowest round's median, including the shrinking.
SHRUNK_MOTION_MS = 0.482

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

    cameras: list[str]  # the one facing forward comes first
    frames_ms: list[list[float]]  # one list per camera, in the same order
    period_ms: float  # the usual time between a camera's frames
    left: TurnSignal = TurnSignal([])
    right: TurnSignal = TurnSignal([])
    motion_ms: float = MOTION_MS  # to estimate motion in one frame

    @property
    def duration_ms(self) -> float:
        return max(times[-1] for times in self.frames_ms)

    def silence(self, camera: str, start_ms: float, end_ms: float) -> Drive:
        """The same drive, but this camera sends nothing from start to end."""
        silent = self.cameras.index(camera)
        frames_ms = list(self.frames_ms)
        frames_ms[silent] = [t for t in frames_ms[silent] if not start_ms <= t < end_ms]
        return replace(self, frames_ms=frames_ms)

    def situations(self, now_ms: float) -> list[Situation]:
        """Every drive so far goes forward. A signal matters to every camera on its side."""
        left, right = self.left.is_on(now_ms), self.right.is_on(now_ms)
        return [
            Situation(
                in_travel_direction=index == 0,
                signal_on=(left and name.lower().endswith("left"))
                or (right and name.lower().endswith("right")),
            )
            for index, name in enumerate(self.cameras)
        ]


def load_nuscenes(tables: Path, can_bus: Path, scene_name: str) -> Drive:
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
    times_us: dict[str, list[int]] = {name: [] for name in NUSCENES_CAMERAS}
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
        cameras=NUSCENES_CAMERAS,
        period_ms=1000 / 12,
        frames_ms=[since_start(times_us[name]) for name in NUSCENES_CAMERAS],
        left=signal("left_signal"),
        right=signal("right_signal"),
    )


def load_argoverse(log: Path) -> Drive:
    """Load one log. Each image is named after its capture time in nanoseconds."""
    times_ns = []
    for name in ARGOVERSE_CAMERAS:
        images = (log / "sensors" / "cameras" / name).glob("*.jpg")
        times_ns.append(sorted(int(image.stem) for image in images))
        if not times_ns[-1]:
            raise ValueError(f"no images from {name} in {log}")

    start_ns = min(times[0] for times in times_ns)
    return Drive(
        cameras=ARGOVERSE_CAMERAS,
        period_ms=1000 / 20,
        frames_ms=[[(time - start_ns) / 1e6 for time in times] for times in times_ns],
        motion_ms=SHRUNK_MOTION_MS,
    )
