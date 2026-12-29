"""Decides which camera's frame the GPU should process next.

All times are in milliseconds on the simulator's clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Frame:
    """One picture from one camera. Only the facts about it, not the pixels."""

    camera: int
    captured_ms: float


@dataclass(frozen=True)
class Situation:
    """Why a camera might matter more than the others right now."""

    in_travel_direction: bool = False
    signal_on: bool = False  # the turn signal on this camera's side
    motion: float = 0.0  # share of the picture that is moving, from 0 to 1


@dataclass
class CameraState:
    """What the scheduler remembers about one camera."""

    limit_ms: float  # longest allowed time between results
    last_result_ms: float = 0.0
    newest: Frame | None = None  # a newer frame replaces this one
    situation: Situation = field(default_factory=Situation)
    signal_limit_ms: float | None = None  # replaces limit_ms while signaling, if shorter

    @property
    def deadline_ms(self) -> float:
        """When this camera's next result is due."""
        limit_ms = self.limit_ms
        if self.situation.signal_on and self.signal_limit_ms is not None:
            limit_ms = min(limit_ms, self.signal_limit_ms)
        return self.last_result_ms + limit_ms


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
        time_left = camera.deadline_ms - now_ms  # negative if already late
        if time_left < best_time_left:
            best = index
            best_time_left = time_left

    return best


def urgency(situation: Situation) -> tuple[bool, bool, float]:
    """Rank a camera: direction of travel first, then turn signal, then motion.

    Python compares tuples from left to right, so motion only decides between
    cameras that are equal on the first two.
    """
    return (situation.in_travel_direction, situation.signal_on, situation.motion)


def choose_most_urgent(cameras: list[CameraState]) -> int | None:
    """Return the most urgent camera that has a waiting frame, or None.

    If several are equally urgent, the one closest to its limit wins, so they share
    the spare time. If that is equal too, the lower index wins.
    """
    waiting = [i for i, camera in enumerate(cameras) if camera.newest is not None]

    def rank(index: int) -> tuple[tuple[bool, bool, float], float]:
        camera = cameras[index]
        return urgency(camera.situation), -camera.deadline_ms  # an earlier deadline is larger

    return max(waiting, key=rank, default=None)


def has_spare_time(
    cameras: list[CameraState],
    first: int,
    now_ms: float,
    gpu_ms: float,
    reserve_ms: float = 0.0,
) -> bool:
    """Could every other camera still meet its limit if `first` ran now?

    Assumes the others then run one at a time, closest to its limit first.
    Cameras with no waiting frame count too, since their next frame needs a turn.
    reserve_ms is extra time held back once, in case one frame is very slow.
    """
    deadlines = sorted(
        camera.deadline_ms for index, camera in enumerate(cameras) if index != first
    )
    finish_ms = now_ms + reserve_ms + gpu_ms  # when `first` is done, at worst
    for deadline_ms in deadlines:
        finish_ms += gpu_ms
        if finish_ms > deadline_ms:
            return False
    return True


def choose_camera_with_urgency(
    cameras: list[CameraState], now_ms: float, gpu_ms: float, reserve_ms: float = 0.0
) -> int | None:
    """Pick the most urgent camera if there is time to spare, else use the limits."""
    urgent = choose_most_urgent(cameras)
    if urgent is not None and has_spare_time(cameras, urgent, now_ms, gpu_ms, reserve_ms):
        return urgent
    return choose_camera(cameras, now_ms)
