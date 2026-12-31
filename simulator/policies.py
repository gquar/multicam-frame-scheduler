"""The scheduling policies the simulator compares.

Each policy has the same three methods, so the simulator can run any of them:
- add_frame: a camera produced a frame
- next_frame: the GPU is free; return the frame to process, or None
- frame_finished: the GPU finished a frame
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import replace

from motion import motion_urgency
from scheduler import (
    CameraState,
    Frame,
    Situation,
    choose_camera,
    choose_camera_with_urgency,
)


class SimpleQueue:
    """The baseline: process every frame, in the order it arrived."""

    def __init__(self) -> None:
        self._waiting: deque[Frame] = deque()
        self.skipped = 0  # always 0; nothing is ever dropped

    def add_frame(self, frame: Frame) -> None:
        self._waiting.append(frame)

    def next_frame(self, now_ms: float) -> Frame | None:
        return self._waiting.popleft() if self._waiting else None

    def frame_finished(self, frame: Frame, now_ms: float) -> None:
        pass

    def waiting_count(self) -> int:
        return len(self._waiting)


class NewestFrameFirst:
    """Keep only each camera's newest frame; serve the camera closest to its limit."""

    def __init__(self, limits_ms: list[float]) -> None:
        self._cameras = [CameraState(limit_ms=limit) for limit in limits_ms]
        self.skipped = 0

    def add_frame(self, frame: Frame) -> None:
        camera = self._cameras[frame.camera]
        if camera.newest is not None:
            self.skipped += 1  # the older frame is replaced without being used
        camera.newest = frame

    def next_frame(self, now_ms: float) -> Frame | None:
        index = self._choose(now_ms)
        if index is None:
            return None
        frame = self._cameras[index].newest
        self._cameras[index].newest = None  # so it can't be processed twice
        return frame

    def _choose(self, now_ms: float) -> int | None:
        return choose_camera(self._cameras, now_ms)

    def frame_finished(self, frame: Frame, now_ms: float) -> None:
        self._cameras[frame.camera].last_result_ms = now_ms

    def waiting_count(self) -> int:
        return sum(camera.newest is not None for camera in self._cameras)


class UrgentFirst(NewestFrameFirst):
    """Like NewestFrameFirst, but gives spare time to the most urgent camera.

    When checking for spare time, it assumes that each frame takes planned_gpu_ms
    and that one of them takes reserve_ms longer. Higher values protect the limits
    better but leave less spare time.

    signal_limit_ms is a shorter limit for a camera while its turn signal is on.

    situations has one entry per camera, or is a function that returns them for a
    given time, for drives where the situation changes.

    moved, if given, returns how much of a frame's picture moved. The GPU works that
    out during the turn after the frame arrives, so it counts from the next choice.
    """

    def __init__(
        self,
        limits_ms: list[float],
        situations: list[Situation] | Callable[[float], list[Situation]],
        planned_gpu_ms: float,
        reserve_ms: float = 0.0,
        signal_limit_ms: float | None = None,
        moved: Callable[[Frame], float] | None = None,
    ) -> None:
        super().__init__(limits_ms)
        self._moved = moved
        self._moved_shares = [1.0] * len(limits_ms)  # not known to be still yet
        self._new_frames: list[Frame] = []
        for camera in self._cameras:
            camera.signal_limit_ms = signal_limit_ms
        self._situations = situations
        self._planned_gpu_ms = planned_gpu_ms
        self._reserve_ms = reserve_ms

    def add_frame(self, frame: Frame) -> None:
        super().add_frame(frame)
        self._new_frames.append(frame)

    def next_frame(self, now_ms: float) -> Frame | None:
        chosen = super().next_frame(now_ms)
        if chosen is not None:
            if self._moved is not None:
                for frame in self._new_frames:
                    self._moved_shares[frame.camera] = self._moved(frame)
            self._new_frames.clear()
        return chosen

    def _choose(self, now_ms: float) -> int | None:
        situations = self._situations(now_ms) if callable(self._situations) else self._situations
        if self._moved is not None:
            urgencies = motion_urgency(self._moved_shares)
            situations = [
                replace(situation, motion=motion)
                for situation, motion in zip(situations, urgencies, strict=True)
            ]
        for camera, situation in zip(self._cameras, situations, strict=True):
            camera.situation = situation
        return choose_camera_with_urgency(
            self._cameras, now_ms, self._planned_gpu_ms, self._reserve_ms
        )
