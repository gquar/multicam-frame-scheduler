"""Runs everything together: cameras over TCP, decoding, motion, scheduler and detector.

    python runtime/live_system.py LOG MODEL [--build build/cuda-torch] [--minutes 10]
    python runtime/live_system.py LOG MODEL --kill 5 8    # end camera 5 after 8 seconds

LOG is the folder of one Argoverse 2 log and MODEL comes from detector/export.py. Each
camera is its own process. With --minutes, the drive repeats until that much time is
over. Makes the same checks as live_gpu.py, and also looks at whether the program gets
slower or needs more memory over time.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from live_gpu import (
    MAX_UNMATCHED, PythonDetector, check_boxes, find_pictures, find_sizes, read_gpu_run,
    wrong_motion,
)  # fmt: skip
from live import (
    part, plan_arguments, print_choices, print_header, print_report, simulated, write_lines,
)  # fmt: skip
from live_tcp import percentiles, run_with_cameras

from drive import Drive, load_argoverse


def repeat_drive(drive: Drive, repeats: int, period_ms: float) -> Drive:
    """The drive several times in a row, with times in whole microseconds as sent."""
    return replace(
        drive,
        frames_ms=[
            [
                round((time_ms + repeat * period_ms) * 1000) / 1000
                for repeat in range(repeats)
                for time_ms in times
            ]
            for times in drive.frames_ms
        ],
    )


def memory_mb(process_id: int) -> float | None:
    """The memory that a process uses now, or None if it has ended."""
    done = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(process_id)], capture_output=True, text=True
    )
    return int(done.stdout) / 1024 if done.stdout.strip() else None


def read_sections(path: Path) -> list[list[float]]:
    """The numbers in a file, split wherever a line starts with #."""
    sections: list[list[float]] = []
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            sections.append([])
        else:
            sections[-1].append(float(line))
    return sections


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the whole system with cameras over TCP.")
    parser.add_argument("log", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build/cuda-torch"))
    parser.add_argument("--limit", type=float, default=150.0)
    parser.add_argument("--start", type=float, default=0.0, help="second of the drive")
    parser.add_argument("--seconds", type=float, default=16.0, help="use only this much of it")
    parser.add_argument("--minutes", type=float, default=0.0, help="repeat it for this long")
    parser.add_argument("--kill", nargs=2, type=float, metavar=("CAMERA", "SECOND"))
    args = parser.parse_args()

    whole = load_argoverse(args.log)
    pictures = find_pictures(args.log, whole, args.start, args.seconds)
    once = part(whole, args.start, args.seconds)
    period_ms = once.duration_ms + once.period_ms
    repeats = max(1, round(args.minutes * 60_000 / period_ms))
    drive = repeat_drive(once, repeats, period_ms)

    memory: list[tuple[float, float]] = []  # seconds since the start, MB

    def watch(process_id: int) -> None:
        now = memory_mb(process_id)
        if now is not None:
            memory.append((time.monotonic(), now))

    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        command = [
            args.build / "mfs_live_system",
            write_lines(folder / "sizes", [list(size) for size in find_sizes(pictures)]),
            args.model, repr(args.limit), *plan_arguments(drive, urgency=True), folder,
        ]  # fmt: skip
        kill = (int(args.kill[0]), args.kill[1]) if args.kill else None
        output, late = run_with_cameras(
            command, pictures, once.frames_ms, folder, repeats, period_ms, kill, watch
        )
        run = read_gpu_run(drive, output, folder / "run")
        (most_kept,), decode_ms, delays = read_sections(folder / "delays")
        failures = (folder / "failures").read_text().splitlines()

    killed = kill[0] if kill else None
    healthy = [camera for camera in range(len(drive.cameras)) if camera != killed]
    detect_ms = [float(rows[0]["detect_ms"]) for rows in run.boxes]
    motion_ms = [float(rows[0]["motion_ms"]) for rows in run.boxes]
    frames = sum(map(len, drive.frames_ms))

    print_header(f"the whole system, {drive.duration_ms / 1000:.0f} seconds")
    if killed is None:
        usual_ms = sorted(detect_ms)[len(detect_ms) // 2]
        shares = {frame: share for turn in run.moved for frame, share in turn.items()}
        report = simulated(
            replace(drive, motion_ms=sum(motion_ms) / frames), detect_ms + [usual_ms] * frames,
            args.limit, True, shares.__getitem__,
        )  # fmt: skip
        print_report("simulated", report, args.limit)
        print_report("live", run.live.report, args.limit)
    print_choices(run.live)
    print(percentiles("Detection", detect_ms))
    print(percentiles("Motion for all new frames", motion_ms))
    print(percentiles("Decoding a picture, and making it gray", decode_ms))
    print(percentiles("From its capture time to decoded", delays))
    print(percentiles("of which the camera sent it late by", late))

    minutes = int(drive.duration_ms // 60_000)
    if minutes >= 2:
        print("  By minute: detection p99 (ms), longest gap (ms), memory (MB)")
        started = memory[0][0]
        for minute in range(minutes):
            begin, end = minute * 60_000, (minute + 1) * 60_000
            inside = [begin <= turn["finished_ms"] < end for turn in run.live.turns]
            times = sorted(ms for ms, use in zip(detect_ms, inside) if use)
            gaps = []
            for camera in range(len(drive.cameras)):
                finished = [
                    turn["finished_ms"]
                    for turn, use in zip(run.live.turns, inside)
                    if use and turn["camera"] == camera
                ]
                gaps += [b - a for a, b in zip(finished, finished[1:])]
            used = [mb for at, mb in memory if begin <= (at - started) * 1000 < end]
            print(
                f"  {minute + 1:4}{times[len(times) * 99 // 100]:12.2f}{max(gaps):10.1f}"
                f"{used[-1] if used else float('nan'):10.0f}"
            )

    received = [0] * len(drive.cameras)
    for turn in run.moved:
        for frame in turn:
            received[frame.camera] += 1
    missing = sum(len(drive.frames_ms[camera]) - received[camera] for camera in healthy)
    print(f"  {sum(received)} pictures received, {missing} missing. At most {most_kept:.0f} kept.")
    for failure in failures:
        print(f"  {failure}")
    late_results = sum(run.live.report.missed_limits(c, args.limit) for c in healthy)
    print(f"  Late results from cameras that kept running: {late_results}")
    wrong = wrong_motion(run, len(drive.cameras))
    print(f"  Urgency from motion: {wrong} turns different in Python")

    python = PythonDetector()  # only now, so that it doesn't use the GPU during the run
    total, alone = check_boxes(run, drive, [paths * repeats for paths in pictures], python.detect)
    print(f"  Boxes from C++ and Python: {total}, without a partner: {alone}")

    failed = (
        run.live.differences > 0
        or wrong > 0
        or missing > 0
        or late_results > 0
        or len(failures) != (0 if killed is None else 1)
        or total == 0
        or alone > MAX_UNMATCHED * total
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
