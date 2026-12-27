"""Simulates cameras sharing one GPU, to compare scheduling policies.

Nothing here uses a real GPU or real video. The clock jumps from one event to the
next, and each frame takes a fixed, made-up time to process.
"""

from __future__ import annotations

from dataclasses import dataclass

from policies import NewestFrameFirst, SimpleQueue
from scheduler import Frame


@dataclass(frozen=True)
class Camera:
    """A camera that produces a frame every period_ms, starting at offset_ms."""

    period_ms: float
    offset_ms: float = 0.0


@dataclass(frozen=True)
class Result:
    """One processed frame."""

    frame: Frame
    started_ms: float
    finished_ms: float

    @property
    def age_ms(self) -> float:
        """How old the picture was when its result was ready."""
        return self.finished_ms - self.frame.captured_ms


@dataclass(frozen=True)
class Report:
    """Everything that happened in one run."""

    results: list[Result]
    produced: int
    skipped: int
    unfinished: int  # still waiting or being processed when time ran out
    camera_count: int
    duration_ms: float

    def longest_gap_ms(self, camera: int) -> float:
        """The longest this camera went between results.

        The start and end of the run count too, so a camera that never got a
        result has a gap as long as the whole run.
        """
        times = [r.finished_ms for r in self.results if r.frame.camera == camera]
        times = [0.0, *times, self.duration_ms]
        return max(later - earlier for earlier, later in zip(times, times[1:]))


def simulate(
    cameras: list[Camera],
    policy: SimpleQueue | NewestFrameFirst,
    gpu_ms: float,
    duration_ms: float,
) -> Report:
    """Run the cameras through one policy for duration_ms of simulated time."""
    frames_made = [0] * len(cameras)
    results: list[Result] = []
    processing: Frame | None = None  # None means the GPU is free
    started_ms = 0.0

    def next_capture_ms(index: int) -> float:
        camera = cameras[index]
        return camera.offset_ms + frames_made[index] * camera.period_ms

    while True:
        # jump to the earliest upcoming event
        events = [next_capture_ms(i) for i in range(len(cameras))]
        if processing is not None:
            events.append(started_ms + gpu_ms)
        now = min(events, default=float("inf"))
        if now > duration_ms:
            break

        # handle everything that happens now, before choosing what to run next
        if processing is not None and started_ms + gpu_ms <= now:
            results.append(Result(processing, started_ms, now))
            policy.frame_finished(processing, now)
            processing = None
        for index in range(len(cameras)):
            if next_capture_ms(index) <= now:
                policy.add_frame(Frame(camera=index, captured_ms=now))
                frames_made[index] += 1

        if processing is None:
            processing = policy.next_frame(now)
            started_ms = now

    return Report(
        results=results,
        produced=sum(frames_made),
        skipped=policy.skipped,
        unfinished=policy.waiting_count() + (processing is not None),
        camera_count=len(cameras),
        duration_ms=duration_ms,
    )
