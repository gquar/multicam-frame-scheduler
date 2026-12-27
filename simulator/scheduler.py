"""Decides which camera's frame the GPU should process next.

All times are in milliseconds on the simulator's clock.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    """One picture from one camera. Only the facts about it, not the pixels."""

    camera: int
    captured_ms: float


@dataclass
class CameraState:
    """What the scheduler remembers about one camera."""

    limit_ms: float  # longest allowed time between results
    last_result_ms: float = 0.0
    newest: Frame | None = None  # a newer frame replaces this one


def choose_camera(cameras: list[CameraState], now_ms: float) -> int | None:
    """Return the index of the camera closest to its limit, or furthest past it.

    Cameras with no waiting frame are skipped. Returns None if none has a frame.
    If two are equally close, the lower index wins, so runs are repeatable.
    """
    best = None
    best_time_left = float("inf")

    for index, camera in enumerate(cameras):
        if camera.newest is None:
            continue
        deadline_ms = camera.last_result_ms + camera.limit_ms
        time_left = deadline_ms - now_ms  # negative if already late
        if time_left < best_time_left:
            best = index
            best_time_left = time_left

    return best
