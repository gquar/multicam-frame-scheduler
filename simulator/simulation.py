"""Simulates cameras sharing one GPU, to compare scheduling policies.

Nothing here uses a real GPU or real video. The clock jumps from one event to the
next. The time to process a frame can be fixed, made up, or drawn from times that
were measured on a GPU.
Frames can arrive evenly or at times recorded from a real drive (see drive.py).
"""

from __future__ import annotations

import random
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass

from policies import NewestFrameFirst, SimpleQueue
from scheduler import Frame, SilenceAlarm


@dataclass(frozen=True)
class Camera:
    """A camera that produces a frame every period_ms, starting at offset_ms."""

    period_ms: float
    offset_ms: float = 0.0

    def capture_ms(self, index: int) -> float:
        """When frame number index (from 0) is captured."""
        return self.offset_ms + index * self.period_ms


@dataclass(frozen=True)
class RecordedCamera:
    """A camera that produces its frames at recorded times, in increasing order."""

    times_ms: list[float]

    def capture_ms(self, index: int) -> float:
        """When frame number index is captured, or infinity after the last one."""
        return self.times_ms[index] if index < len(self.times_ms) else float("inf")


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

    def _times_ms(self, camera: int) -> list[tuple[float, float]]:
        """When each of this camera's processed pictures was taken and finished."""
        mine = [r for r in self.results if r.frame.camera == camera]
        return [(r.frame.captured_ms, r.finished_ms) for r in mine]

    def gaps_ms(self, camera: int) -> list[float]:
        """How long this camera went between results, each time.

        The start and end of the run count too, so a camera that never got a
        result has one gap as long as the whole run.
        """
        times = [r.finished_ms for r in self.results if r.frame.camera == camera]
        times = [0.0, *times, self.duration_ms]
        return [later - earlier for earlier, later in zip(times, times[1:])]

    def longest_gap_ms(self, camera: int) -> float:
        return max(self.gaps_ms(camera))

    def results_per_second(self, camera: int, start_ms: float, end_ms: float) -> float:
        """How often this camera got a result during part of the run."""
        count = sum(
            r.frame.camera == camera and start_ms <= r.finished_ms < end_ms for r in self.results
        )
        return count / (end_ms - start_ms) * 1000

    def missed_limits(self, camera: int, limit_ms: float) -> int:
        """How many times this camera went longer than its limit."""
        rounding = 1e-6  # so that a result exactly on time is not a miss
        return sum(gap > limit_ms + rounding for gap in self.gaps_ms(camera))

    def avoidable_misses_ms(
        self, camera: int, limit_ms: float, captures_ms: list[float]
    ) -> list[float]:
        """How late each result was that a faster GPU could have delivered on time.

        captures_ms has the time of every picture this camera took. A miss can't be
        avoided if the camera itself took no new picture for longer than the limit.
        """
        rounding = 1e-6
        late = []
        used = 0  # how many pictures were taken up to the last one processed
        capture_ms = finish_ms = 0.0
        for next_capture_ms, next_finish_ms in [
            *self._times_ms(camera),
            (self.duration_ms, self.duration_ms),
        ]:
            in_time = used < len(captures_ms) and captures_ms[used] - capture_ms <= limit_ms
            late_ms = next_finish_ms - finish_ms - limit_ms
            if in_time and late_ms > rounding:
                late.append(late_ms)
            used = bisect_right(captures_ms, next_capture_ms)
            capture_ms, finish_ms = next_capture_ms, next_finish_ms
        return late

    def reaction_ms(self, camera: int) -> tuple[float, float]:
        """The average and worst time to notice something new in front of a camera.

        Something appears at a random moment of the run. It is noticed when the
        first processed picture taken after that moment has its result. Anything
        not noticed by the end counts as noticed then, so a camera that is never
        served can't look good.
        """
        done = self._times_ms(camera)
        total = worst = previous_ms = 0.0
        for capture_ms, finish_ms in [*done, (self.duration_ms, self.duration_ms)]:
            # From the previous picture to this one, the wait falls steadily.
            longest, shortest = finish_ms - previous_ms, finish_ms - capture_ms
            total += (capture_ms - previous_ms) * (longest + shortest) / 2
            worst = max(worst, longest)
            previous_ms = capture_ms
        return total / self.duration_ms, worst


def varying_gpu_ms(seed: int) -> Callable[[], float]:
    """Made-up GPU times: usually 20 ms, 5% take 30 ms and 1% take 80 ms.

    The same seed always gives the same times, so policies can be compared on
    equal terms.
    """
    rng = random.Random(seed)
    return lambda: rng.choices([20.0, 30.0, 80.0], weights=[94, 5, 1])[0]


def measured_gpu_ms(times_ms: list[float], seed: int) -> Callable[[], float]:
    """GPU times drawn at random from measured ones. The same seed gives the same times."""
    rng = random.Random(seed)
    return lambda: rng.choice(times_ms)


def simulate(
    cameras: list[Camera] | list[RecordedCamera],
    policy: SimpleQueue | NewestFrameFirst,
    gpu_ms: float | Callable[[], float],
    duration_ms: float,
    motion_ms: float = 0.0,
    alarm: SilenceAlarm | None = None,
) -> Report:
    """Run the cameras through one policy for duration_ms of simulated time.

    gpu_ms is the time to process a frame, or a function that returns the time
    for the next one.

    motion_ms is the time to estimate motion in one frame. Every frame needs it,
    even one that is skipped later. The GPU does it for all the frames that have
    arrived since its last turn, just before it processes the chosen frame.

    alarm, if given, records the cameras that go silent. It doesn't change the schedule.
    """
    frames_made = [0] * len(cameras)
    results: list[Result] = []
    processing: Frame | None = None  # None means the GPU is free
    started_ms = 0.0
    finishes_ms = 0.0
    need_motion = 0  # frames that arrived since the GPU last started

    def next_capture_ms(index: int) -> float:
        return cameras[index].capture_ms(frames_made[index])

    while True:
        # jump to the earliest upcoming event
        events = [next_capture_ms(i) for i in range(len(cameras))]
        if processing is not None:
            events.append(finishes_ms)
        if alarm is not None:
            events.append(alarm.next_check_ms())
        now = min(events, default=float("inf"))
        if now > duration_ms:
            break

        # handle everything that happens now, before choosing what to run next
        if processing is not None and finishes_ms <= now:
            results.append(Result(processing, started_ms, now))
            policy.frame_finished(processing, now)
            processing = None
        for index in range(len(cameras)):
            if next_capture_ms(index) <= now:
                policy.add_frame(Frame(camera=index, captured_ms=now))
                frames_made[index] += 1
                need_motion += 1
                if alarm is not None:
                    alarm.frame_arrived(index, now)
        if alarm is not None:
            alarm.check(now)

        if processing is None:
            processing = policy.next_frame(now)
            if processing is not None:
                started_ms = now
                detect_ms = gpu_ms() if callable(gpu_ms) else gpu_ms
                finishes_ms = now + need_motion * motion_ms + detect_ms
                need_motion = 0

    return Report(
        results=results,
        produced=sum(frames_made),
        skipped=policy.skipped,
        unfinished=policy.waiting_count() + (processing is not None),
        camera_count=len(cameras),
        duration_ms=duration_ms,
    )
