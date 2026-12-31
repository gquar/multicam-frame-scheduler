"""Runs cameras as separate processes that send JPEGs over TCP to the C++ scheduler.

    python runtime/live_tcp.py LOG [--build build/cpu-release] [--seconds 16]
    python runtime/live_tcp.py LOG --kill 5 8    # end camera 5 after 8 seconds

LOG is the folder of one Argoverse 2 log. The detector is a stand-in that waits as long
as detections took on a GPU. Checks that every picture arrived whole and that the Python
scheduler makes the same choices. A killed camera must not make any other one late.
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
import tempfile
import time
import zlib
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "simulator"))

from drive import load_argoverse
from live import (
    part, plan_arguments, print_choices, print_header, print_report, read_run, simulated,
    write_lines,
)  # fmt: skip
from replay import FULL_SIZE_TIMES, load_times

CAMERA = Path(__file__).with_name("camera.py")


def run_with_cameras(
    command: list,
    pictures: list[list[Path]],
    times_ms: list[list[float]],
    folder: Path,
    repeats: int = 1,
    period_ms: float = 0.0,
    kill: tuple[int, float] | None = None,
    watch: Callable[[int], None] = lambda process_id: None,
) -> tuple[str, list[float]]:
    """Start the program and then its cameras, and wait until all are done.

    kill has a camera, and after how many seconds to end it. watch is called about once
    a second with the program's process id. Returns what the program printed after its
    port, and how late the cameras sent each picture.
    """
    program = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    cameras = []
    try:
        port = program.stdout.readline().strip()
        for camera, (paths, times) in enumerate(zip(pictures, times_ms)):
            listing = folder / f"camera-{camera}"
            listing.write_text("".join(f"{t!r} {p}\n" for t, p in zip(times, paths)))
            with (folder / f"late-{camera}").open("w") as late:
                cameras.append(
                    subprocess.Popen(
                        [sys.executable, CAMERA, port, str(camera), listing, str(repeats),
                         repr(period_ms)],
                        stdout=late,
                    )
                )  # fmt: skip
        # The cameras start together once all are connected, about now.
        start = time.monotonic()
        while program.poll() is None:
            if kill and time.monotonic() - start >= kill[1]:
                cameras[kill[0]].kill()
                kill = None
            watch(program.pid)
            time.sleep(1 if kill is None else 0.1)
        output = program.stdout.read()
    finally:
        # The cameras end by themselves, unless something went wrong.
        if program.poll() != 0:
            for process in [program, *cameras]:
                process.kill()
        for process in [program, *cameras]:
            process.wait()
    if program.returncode != 0:
        raise SystemExit(f"{command[0]} failed")
    late = [
        float(word)
        for camera in range(len(cameras))
        for word in (folder / f"late-{camera}").read_text().split()
    ]
    return output, late


def percentiles(name: str, times: list[float]) -> str:
    times = sorted(times)
    middle, high = times[len(times) // 2], times[len(times) * 99 // 100]
    return f"  {name}: median {middle:.1f} ms, p99 {high:.1f} ms, max {times[-1]:.1f} ms"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the C++ scheduler on cameras over TCP.")
    parser.add_argument("log", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build/cpu-release"))
    parser.add_argument("--limit", type=float, default=150.0)
    parser.add_argument("--seconds", type=float, default=16.0, help="run only this much")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--kill", nargs=2, type=float, metavar=("CAMERA", "SECOND"))
    args = parser.parse_args()

    drive = part(load_argoverse(args.log), 0, args.seconds)
    pictures = [
        sorted((args.log / "sensors" / "cameras" / name).glob("*.jpg"), key=lambda p: int(p.stem))
        for name in drive.cameras
    ]
    rng = random.Random(args.seed)
    measured = load_times(FULL_SIZE_TIMES)
    detect_ms = [rng.choice(measured) for _ in range(sum(map(len, drive.frames_ms)))]

    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        command = [
            args.build / "mfs_live_tcp", write_lines(folder / "times", [detect_ms]),
            str(len(drive.cameras)), repr(args.limit), repr(drive.motion_ms),
            *plan_arguments(drive, urgency=True), folder,
        ]  # fmt: skip
        kill = (int(args.kill[0]), args.kill[1]) if args.kill else None
        output, late = run_with_cameras(command, pictures, drive.frames_ms, folder, kill=kill)

        run = read_run(drive, output, folder / "results", folder / "trace")
        with (folder / "pictures").open(newline="") as file:
            received = list(csv.DictReader(file))
        delays = [float(line) for line in (folder / "delays").read_text().split()]
        failures = (folder / "failures").read_text().splitlines()

    # TCP keeps the order, so each camera's pictures must be the first ones it had to send.
    counts = [0] * len(drive.cameras)
    damaged = 0
    for row in received:
        camera = int(row["camera"])
        sent = pictures[camera][counts[camera]].read_bytes()
        damaged += int(row["checksum"]) != zlib.adler32(sent)
        counts[camera] += 1
    killed = int(args.kill[0]) if args.kill else None
    healthy = [camera for camera in range(len(drive.cameras)) if camera != killed]
    missing = sum(len(drive.frames_ms[camera]) - counts[camera] for camera in healthy)

    print_header("urgent first, cameras over TCP")
    if killed is None:
        print_report("simulated", simulated(drive, detect_ms, args.limit, True), args.limit)
        print_report("live TCP", run.report, args.limit)
    print_choices(run)
    print(f"  {len(received)} pictures received, {damaged} damaged, {missing} missing")
    print(percentiles("Decoding a picture", [float(row["decode_ms"]) for row in received]))
    print(percentiles("From its capture time to decoded", delays))
    if late:
        print(percentiles("of which the camera sent it late by", late))
    for failure in failures:
        print(f"  {failure}")
    late_results = sum(run.report.missed_limits(camera, args.limit) for camera in healthy)
    print(f"  Late results from cameras that kept running: {late_results}")

    expected_failures = 0 if killed is None else 1
    failed = run.differences or damaged or missing or len(failures) != expected_failures
    return 1 if failed or late_results else 0


if __name__ == "__main__":
    sys.exit(main())
