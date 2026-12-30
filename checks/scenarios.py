"""Puts the scheduler through normal and faulty situations, and fails if it does badly.

    python checks/scenarios.py            # prints every measure; exits with 1 on a failure
    python checks/scenarios.py --update   # accepts the current measures as the new baseline

Each measure is checked twice: against a fixed limit, which says what is acceptable,
and against the baseline, which catches a change that is worse but still acceptable.
Everything is simulated with fixed random seeds, so the same code always gives the same
answer. Frame times are made up; detection times were measured on a GPU.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "simulator"))

from drive import ARGOVERSE_CAMERAS, SHRUNK_MOTION_MS, Drive
from policies import UrgentFirst
from replay import FULL_SIZE_TIMES, load_times, plan
from scheduler import SilenceAlarm
from simulation import RecordedCamera, Report, simulate

BASELINE = Path(__file__).with_name("baseline.json")
WORSE = 0.05  # how much worse than the baseline is still fine

LIMIT_MS = 150.0
SECONDS = 20
FRONT = 0
SILENT = 6  # the rear-right camera
FAULT_START_MS, FAULT_END_MS = 5000.0, 9000.0


@dataclass(frozen=True)
class Measure:
    name: str
    value: float
    limit: float
    at_least: bool = False  # by default, value must be at most limit

    def passes(self) -> bool:
        return self.value >= self.limit if self.at_least else self.value <= self.limit

    def regressed(self, baseline: float) -> bool:
        if self.at_least:
            return self.value < baseline * (1 - WORSE)
        return self.value > baseline * (1 + WORSE)


def make_drive(uneven_ms: float = 0.0) -> Drive:
    """Seven cameras at 20 frames per second that don't fire together."""
    rng = random.Random(1)
    return Drive(
        cameras=ARGOVERSE_CAMERAS,
        frames_ms=[
            [frame * 50 + 5 * camera + rng.uniform(0, uneven_ms) for frame in range(SECONDS * 20)]
            for camera in range(len(ARGOVERSE_CAMERAS))
        ],
        period_ms=50.0,
        motion_ms=SHRUNK_MOTION_MS,
    )


def run(
    drive: Drive, slowdown: float, stall: Callable[[int], float] = lambda turn: 0.0
) -> tuple[Report, SilenceAlarm]:
    """The scheduler plans with the measured times. slowdown and stall make them wrong.

    stall gives the extra time for each turn of the GPU, counting from 0.
    """
    detect_ms = load_times(FULL_SIZE_TIMES)
    planned_ms, reserve_ms = plan(detect_ms, len(drive.cameras), drive.motion_ms)
    policy = UrgentFirst(
        [LIMIT_MS] * len(drive.cameras), drive.situations, planned_ms, reserve_ms
    )  # fmt: skip
    rng = random.Random(1)
    turns = iter(range(sys.maxsize))
    alarm = SilenceAlarm(len(drive.cameras), drive.period_ms)
    report = simulate(
        [RecordedCamera(times) for times in drive.frames_ms],
        policy,
        lambda: rng.choice(detect_ms) * slowdown + stall(next(turns)),
        drive.duration_ms,
        drive.motion_ms,
        alarm,
    )
    return report, alarm


def misses(report: Report, cameras: list[int], start_ms: float = 0.0) -> int:
    """Gaps over the limit that began after start_ms."""
    count = 0
    for camera in cameras:
        gaps = report.gaps_ms(camera)
        began_ms = 0.0
        for gap in gaps:
            count += began_ms >= start_ms and gap > LIMIT_MS
            began_ms += gap
    return count


def usual_measures(report: Report, uneven_ms: float = 0.0) -> list[Measure]:
    duration_ms = report.duration_ms
    cameras = list(range(report.camera_count))
    # Something can appear just after a picture is taken. Then it waits for the next
    # picture, up to 50 ms or more if frames are uneven, and for the next result,
    # up to LIMIT_MS. 10 ms are to spare.
    slowest_ms = LIMIT_MS + 50 + uneven_ms + 10
    return [
        Measure("front results per second", report.results_per_second(FRONT, 0, duration_ms), 18,
                at_least=True),
        Measure("front reaction, average ms", report.reaction_ms(FRONT)[0], 60),
        Measure("slowest reaction, any camera, ms",
                max(report.reaction_ms(camera)[1] for camera in cameras), slowest_ms),
        Measure("late results", misses(report, cameras), 0),
    ]  # fmt: skip


def normal(slowdown: float) -> list[Measure]:
    report, alarm = run(make_drive(), slowdown)
    return [
        *usual_measures(report),
        Measure("false alarms", len(alarm.alerts), 0),
    ]


def uneven_frames(slowdown: float) -> list[Measure]:
    """Frames arrive up to 20 ms late."""
    report, alarm = run(make_drive(uneven_ms=20), slowdown)
    return [
        *usual_measures(report, uneven_ms=20),
        Measure("false alarms", len(alarm.alerts), 0),
    ]


def silent_camera(slowdown: float) -> list[Measure]:
    """One camera sends nothing for 4 seconds, then comes back."""
    drive = make_drive().silence(ARGOVERSE_CAMERAS[SILENT], FAULT_START_MS, FAULT_END_MS)
    report, alarm = run(drive, slowdown)
    raised_ms = min((a.raised_ms for a in alarm.alerts if a.camera == SILENT), default=float("inf"))
    back_ms = min(time for time in drive.frames_ms[SILENT] if time >= FAULT_END_MS)
    results = [r.finished_ms for r in report.results if r.frame.camera == SILENT]
    served_ms = min((time for time in results if time >= back_ms), default=float("inf"))
    others = [camera for camera in range(7) if camera != SILENT]
    front = report.results_per_second(FRONT, FAULT_START_MS, FAULT_END_MS)
    return [
        Measure("alert raised after, ms", raised_ms - FAULT_START_MS, 250),
        Measure("alerts", len(alarm.alerts), 1),
        Measure("front results per second meanwhile", front, 18, at_least=True),
        Measure("late results, other cameras", misses(report, others), 0),
        Measure("first result after coming back, ms", served_ms - back_ms, 50),
    ]


def one_slow_frame(slowdown: float) -> list[Measure]:
    """One detection takes 60 ms longer, which is far more than the reserve."""
    report, _ = run(make_drive(), slowdown, lambda turn: 60.0 if turn == 300 else 0.0)
    stalled_ms = max(r.finished_ms for r in report.results[:301])
    return [
        Measure("late results", misses(report, list(range(7))), 7),  # one per camera
        # A gap that was already running when the slow frame ended doesn't count.
        Measure("late results after that", misses(report, list(range(7)), stalled_ms), 0),
    ]


def slow_gpu(slowdown: float) -> list[Measure]:
    """Every detection takes twice as long for a while, and nobody told the scheduler."""
    slow_turns = range(300, 400)
    report, _ = run(make_drive(), slowdown, lambda turn: 14.0 if turn in slow_turns else 0.0)
    recovered_ms = report.results[slow_turns.stop - 1].finished_ms + 500
    longest = max(report.longest_gap_ms(camera) for camera in range(7))
    return [
        Measure("longest time between results, ms", longest, 2 * LIMIT_MS),
        Measure("late results from 0.5 s after it ends", misses(report, list(range(7)),
                                                                recovered_ms), 0),
    ]  # fmt: skip


SCENARIOS = {
    "normal": normal,
    "uneven frames": uneven_frames,
    "silent camera": silent_camera,
    "one slow frame": one_slow_frame,
    "slow GPU": slow_gpu,
}


def check(slowdown: float = 1.0, baseline: dict | None = None) -> tuple[list[str], dict]:
    """Print every measure. Returns the failures, and the values for a new baseline."""
    failures, values = [], {}
    for scenario, measure_all in SCENARIOS.items():
        print(f"\n{scenario}")
        values[scenario] = {}
        for measure in measure_all(slowdown):
            before = None if baseline is None else baseline.get(scenario, {}).get(measure.name)
            if not measure.passes():
                verdict = "FAIL: over the limit" if not measure.at_least else "FAIL: under the limit"
            elif baseline is not None and before is None:
                verdict = "FAIL: not in the baseline"
            elif before is not None and measure.regressed(before):
                verdict = "FAIL: worse than the baseline"
            else:
                verdict = "ok"
            if verdict != "ok":
                failures.append(f"{scenario}: {measure.name}")
            sign = ">=" if measure.at_least else "<="
            was = "" if before is None else f"was {before:.1f}"
            print(f"  {measure.name:<38}{measure.value:8.1f}  {sign} {measure.limit:<6g}{was:<12}"
                  f"{verdict}")  # fmt: skip
            values[scenario][measure.name] = round(measure.value, 3)
    return failures, values


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the scheduler under faults.")
    parser.add_argument("--update", action="store_true", help="save a new baseline")
    parser.add_argument("--slowdown", type=float, default=1.0, help="plant a slower GPU")
    args = parser.parse_args()

    baseline = None if args.update else json.loads(BASELINE.read_text())
    failures, values = check(args.slowdown, baseline)
    if failures:
        print(f"\n{len(failures)} failed:", *failures, sep="\n  ")
        return 1
    if args.update:
        BASELINE.write_text(json.dumps(values, indent=2) + "\n")
    print("\nAll passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
