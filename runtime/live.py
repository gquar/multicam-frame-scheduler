"""Runs the C++ scheduler in real time and compares it with the simulator.

    python runtime/live.py [LOG] [--build build/cpu-release] [--seconds 16]

LOG is the folder of one Argoverse 2 log. Without it, frame times are made up. The
detector is a stand-in that waits as long as detections took on a GPU. The Python
scheduler checks every choice that the C++ one made.
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "simulator"))

from drive import ARGOVERSE_CAMERAS, SHRUNK_MOTION_MS, Drive, load_argoverse
from policies import NewestFrameFirst, UrgentFirst
from replay import FULL_SIZE_TIMES, load_times, plan
from scheduler import Frame
from simulation import RecordedCamera, Report, Result, simulate
from decisions import choose


def make_drive(seconds: float) -> Drive:
    return Drive(
        cameras=ARGOVERSE_CAMERAS,
        frames_ms=[
            [frame * 50.0 + 5 * camera for frame in range(int(seconds * 20))]
            for camera in range(len(ARGOVERSE_CAMERAS))
        ],
        period_ms=50.0,
        motion_ms=SHRUNK_MOTION_MS,
    )


@dataclass
class LiveRun:
    """What one run of a live program did."""

    report: Report
    turns: list[dict[str, float]]  # one per processed frame, in order
    differences: int  # how many choices Python disagrees with
    delivery_ms: float  # how late a frame usually reached the scheduler


def plan_arguments(drive: Drive, urgency: bool) -> list[str]:
    if not urgency:
        return ["-", "-"]
    times = load_times(FULL_SIZE_TIMES)
    return [repr(ms) for ms in plan(times, len(drive.cameras), drive.motion_ms)]


def write_lines(path: Path, lines: list[list[float]]) -> Path:
    path.write_text("".join(" ".join(map(repr, line)) + "\n" for line in lines))
    return path


def run_live(
    binary: Path, drive: Drive, detect_ms: list[float], limit_ms: float, urgency: bool
) -> LiveRun:
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        command = [
            binary,
            write_lines(folder / "frames", drive.frames_ms),
            write_lines(folder / "times", [detect_ms]),
            *(repr(limit_ms), repr(drive.motion_ms), *plan_arguments(drive, urgency)),
            *(folder / "results", folder / "trace"),
        ]
        done = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
        return read_run(drive, done.stdout, folder / "results", folder / "trace")


def read_run(drive: Drive, output: str, results_path: Path, trace_path: Path) -> LiveRun:
    produced, skipped, delivery_ms = output.split()
    produced, skipped = int(produced), int(skipped)
    with results_path.open(newline="") as file:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    choices = [choose(line) for line in trace_path.read_text().splitlines()]
    if len(choices) != len(rows):
        raise ValueError("the trace and the results don't match")

    results = [
        Result(Frame(int(r["camera"]), r["captured_ms"]), r["started_ms"], r["finished_ms"])
        for r in rows
        # The simulator stops at the last frame, so leave out what finished after it.
        if r["finished_ms"] <= drive.duration_ms
    ]
    report = Report(
        results, produced, skipped, produced - skipped - len(results), len(drive.cameras),
        drive.duration_ms,
    )  # fmt: skip
    differences = sum(python != cpp for python, cpp in choices)
    return LiveRun(report, rows, differences, float(delivery_ms))


def simulated(
    drive: Drive,
    detect_ms: list[float],
    limit_ms: float,
    urgency: bool,
    moved: Callable[[Frame], float] | None = None,
) -> Report:
    limits = [limit_ms] * len(drive.cameras)
    planned = plan(load_times(FULL_SIZE_TIMES), len(drive.cameras), drive.motion_ms)
    if urgency:
        policy = UrgentFirst(limits, drive.situations, *planned, moved=moved)
    else:
        policy = NewestFrameFirst(limits)
    cameras = [RecordedCamera(times) for times in drive.frames_ms]
    return simulate(cameras, policy, iter(detect_ms).__next__, drive.duration_ms, drive.motion_ms)


def print_report(name: str, report: Report, limit_ms: float) -> None:
    cameras = range(report.camera_count)
    rates = [report.results_per_second(camera, 0, report.duration_ms) for camera in cameras]
    longest = max(report.longest_gap_ms(camera) for camera in cameras)
    late = sum(report.missed_limits(camera, limit_ms) for camera in cameras)
    print(
        f"  {name:<10}{rates[0]:8.1f}{sum(rates[1:]) / len(rates[1:]):9.1f}"
        f"{report.reaction_ms(0)[0]:12.1f}{longest:14.1f}{late:7}"
    )


def print_header(name: str) -> None:
    print(f"\n{name}")
    print("             results per second   front reaction   longest gap   late")
    print("               front   others     average (ms)          (ms)")


def print_choices(run: LiveRun) -> None:
    handovers = sorted(turn["handover_ms"] for turn in run.turns)
    print(
        f"  {len(handovers)} choices, {run.differences} different in Python."
        f" Free GPU to next frame: median {handovers[len(handovers) // 2] * 1000:.0f} us,"
        f" p99 {handovers[len(handovers) * 99 // 100] * 1000:.0f} us,"
        f" max {handovers[-1] * 1000:.0f} us."
        f" Frames arrived {run.delivery_ms:.1f} ms late (median)."
    )


def part(drive: Drive, start: float, seconds: float) -> Drive:
    """A part of the drive, with its times counted from its own start."""
    start_ms, end_ms = start * 1000, (start + seconds) * 1000
    return replace(
        drive,
        frames_ms=[[t - start_ms for t in ts if start_ms <= t < end_ms] for ts in drive.frames_ms],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare the C++ scheduler with the simulator.")
    parser.add_argument("log", type=Path, nargs="?")
    parser.add_argument("--build", type=Path, default=Path("build/cpu-release"))
    parser.add_argument("--limit", type=float, default=150.0)
    parser.add_argument("--seconds", type=float, default=16.0, help="run only this much")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    drive = load_argoverse(args.log) if args.log else make_drive(args.seconds)
    drive = part(drive, 0, args.seconds)
    rng = random.Random(args.seed)
    measured = load_times(FULL_SIZE_TIMES)
    # The same time for the same turn in both, so that only the running differs.
    detect_ms = [rng.choice(measured) for _ in range(sum(map(len, drive.frames_ms)))]

    wrong = 0
    for urgency in (False, True):
        print_header("urgent first" if urgency else "newest first")
        run = run_live(args.build / "mfs_live", drive, detect_ms, args.limit, urgency)
        print_report("simulated", simulated(drive, detect_ms, args.limit, urgency), args.limit)
        print_report("live C++", run.report, args.limit)
        print_choices(run)
        wrong += run.differences
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
