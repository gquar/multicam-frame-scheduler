"""Runs the whole C++ system in real time with the real detector, and checks its work.

    python runtime/live_gpu.py LOG MODEL [--build build/cuda-torch] [--seconds 16]

LOG is the folder of one Argoverse 2 log and MODEL comes from detector/export.py. The
pictures are decoded first and kept in memory, about 13 MB each, so reading files is not
part of the measurement. Then three things are checked:
- the Python scheduler makes the same choices,
- the Python rule for motion gives the same urgency, and
- the Python detector finds the same objects in the same pictures.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import itertools
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "simulator"))
sys.path.insert(0, str(Path(__file__).parents[1] / "detector"))

import torch
from detect_log import MODEL, read
from detectors import CANDIDATES, CLASS_NAMES
from drive import Drive, load_argoverse
from live import (
    LiveRun, part, plan_arguments, print_choices, print_header, print_report, read_run,
    simulated, write_lines,
)  # fmt: skip
from motion import motion_urgency
from PIL import Image
from scheduler import Frame

# Boxes with a score near 0.3 can be kept by one detector and dropped by the other
# because of rounding, so a box needs a partner only from this score.
CLEAR_SCORE = 0.35
MAX_SCORE_DIFFERENCE = 0.02
MAX_SIDE_DIFFERENCE = 2.0  # pixels, in pictures about 2048 wide
MAX_UNMATCHED = 0.01  # share of the boxes

POLICIES = {  # the names that mfs_live_gpu uses
    "newest": "newest first",
    "urgent": "urgent first",
    "motion": "urgent first, with motion",
}

Box = tuple[str, float, list[float]]  # name, score, sides


def find_pictures(log: Path, drive: Drive, start: float, seconds: float) -> list[list[Path]]:
    """Each camera's pictures from this part of the drive, in order of time."""
    pictures = []
    for name, times in zip(drive.cameras, drive.frames_ms):
        paths = sorted((log / "sensors" / "cameras" / name).glob("*.jpg"), key=lambda p: int(p.stem))
        pictures.append(
            [p for p, t in zip(paths, times) if start * 1000 <= t < (start + seconds) * 1000]
        )
    return pictures


def decode(path: Path) -> tuple[tuple[int, int], bytes, bytes]:
    with Image.open(path) as image:
        return image.size, image.convert("RGB").tobytes(), image.convert("L").tobytes()


def in_order(pool: ThreadPoolExecutor, paths: list[Path], ahead: int = 16) -> Iterator[tuple]:
    """Decode several at once, without holding all of them in memory."""
    for start in range(0, len(paths), ahead):
        yield from pool.map(decode, paths[start : start + ahead])


def find_sizes(pictures: list[list[Path]]) -> list[tuple[int, int]]:
    """Each camera's width and height."""
    sizes = []
    for paths in pictures:
        with Image.open(paths[0]) as image:
            sizes.append(image.size)
    return sizes


def send_pictures(pictures: list[list[Path]], sizes: list[tuple[int, int]], pipe) -> None:
    with ThreadPoolExecutor() as pool:
        for paths, expected in zip(pictures, sizes):
            for size, rgb, gray in in_order(pool, paths):
                if size != expected:
                    raise ValueError(f"{paths[0].parent.name} has pictures of different sizes")
                pipe.write(rgb)
                pipe.write(gray)


@dataclass
class GpuRun:
    """One live run, with what the GPU found in each turn."""

    live: LiveRun
    boxes: list[list[dict[str, str]]]  # for each turn, its rows from the file of boxes
    moved: list[dict[Frame, float]]  # for each turn, how much its new frames moved
    motion: list[list[float]]  # for each turn, the urgency from motion of every camera


def read_turns(path: Path, count: int) -> list[list[dict[str, str]]]:
    turns: list[list[dict[str, str]]] = [[] for _ in range(count)]
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            turns[int(row["turn"])].append(row)
    return turns


def read_gpu_run(drive: Drive, line: str, path: Path) -> GpuRun:
    """Read the four files of one run. path is without their endings."""
    trace = path.with_suffix(".trace")
    live = read_run(drive, line, path.with_suffix(".results"), trace)
    count = len(live.turns)
    moved = [
        {Frame(int(r["camera"]), float(r["captured_ms"])): float(r["share"]) for r in rows}
        for rows in read_turns(path.with_suffix(".moved"), count)
    ]
    # Seven words for each camera after the first four, and motion is the last.
    motion = [
        [float(word) for word in decision.split()[10::7]]
        for decision in trace.read_text().splitlines()
    ]
    boxes = read_turns(path.with_suffix(".boxes"), count)
    if not all(boxes):
        raise ValueError("the boxes and the results don't match")
    return GpuRun(live, boxes, moved, motion)


def run_gpu(
    binary: Path, model: Path, drive: Drive, pictures: list[list[Path]], limit_ms: float,
    repeats: int,
) -> dict[str, list[GpuRun]]:  # fmt: skip
    """Every policy's runs."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        sizes = find_sizes(pictures)
        command = [
            binary, write_lines(folder / "frames", drive.frames_ms),
            write_lines(folder / "sizes", [list(size) for size in sizes]), model,
            repr(limit_ms), *plan_arguments(drive, urgency=True), str(repeats), folder,
        ]  # fmt: skip
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
            try:
                send_pictures(pictures, sizes, process.stdin)
                process.stdin.close()
            except BrokenPipeError:
                pass  # it stopped early, and its exit code says so
            except BaseException:
                process.kill()
                raise
            lines = process.stdout.read().decode().splitlines()
        if process.returncode != 0:
            raise SystemExit(f"{binary} failed with code {process.returncode}")

        runs: dict[str, list[GpuRun]] = {policy: [] for policy in POLICIES}
        for line, (repeat, policy) in zip(
            lines, itertools.product(range(repeats), POLICIES), strict=True
        ):
            runs[policy].append(read_gpu_run(drive, line, folder / f"{policy}-{repeat}"))
        return runs


def wrong_motion(run: GpuRun, cameras: int) -> int:
    """In how many turns the urgency from motion isn't what the Python rule gives."""
    shares = [1.0] * cameras
    wrong = 0
    for moved, motion in zip(run.moved, run.motion, strict=True):
        wrong += motion != motion_urgency(shares)
        for frame, share in moved.items():
            shares[frame.camera] = share
    return wrong


def boxes_of(rows: list[dict[str, str]]) -> list[Box]:
    sides = ("left", "top", "right", "bottom")
    return [
        (CLASS_NAMES[int(row["class_id"])], float(row["score"]), [float(row[side]) for side in sides])
        for row in rows
        if row["class_id"]
    ]


def unmatched(boxes: list[Box], others: list[Box]) -> int:
    """How many clear boxes have no partner of the same class in about the same place."""

    def same(a: Box, b: Box) -> bool:
        return (
            a[0] == b[0]
            and abs(a[1] - b[1]) <= MAX_SCORE_DIFFERENCE
            and all(abs(x - y) <= MAX_SIDE_DIFFERENCE for x, y in zip(a[2], b[2]))
        )

    return sum(
        box[1] >= CLEAR_SCORE and not any(same(box, other) for other in others) for box in boxes
    )


class PythonDetector:
    """The detector from detector/, which remembers what it found in each picture."""

    def __init__(self) -> None:
        self._detector = CANDIDATES[MODEL].load("cuda" if torch.cuda.is_available() else "cpu")
        self._found: dict[Path, list[Box]] = {}

    def detect(self, path: Path) -> list[Box]:
        if path not in self._found:
            found = self._detector.detect(read(path))
            self._found[path] = list(
                zip(found.names, found.scores.tolist(), found.boxes.tolist())
            )
        return self._found[path]


def percentiles(name: str, times: list[float]) -> str:
    times = sorted(times)
    middle, high = times[len(times) // 2], times[len(times) * 99 // 100]
    return f"{name}: median {middle:.2f} ms, p99 {high:.2f} ms, max {times[-1]:.2f} ms"


def spread(values: list[float]) -> str:
    return f"{min(values):.1f}" if len(values) == 1 else f"{min(values):.1f}-{max(values):.1f}"


def print_when_still(runs: dict[str, list[GpuRun]], cameras: list[str]) -> None:
    """Results per second for each camera, in the time when motion counted."""
    print("\nWhile motion counted, results per second (lowest and highest of the runs)")
    print("  " + "camera".ljust(20) + "".join(name.rjust(27) for name in POLICIES.values()))
    rates: dict[tuple[str, int], list[float]] = {}
    for repeat, with_motion in enumerate(runs["motion"]):
        times = [t["started_ms"] for t in with_motion.live.turns]
        on = [time for time, motion in zip(times, with_motion.motion) if any(motion)]
        if not on or on[-1] == on[0]:
            print("  never")
            return
        share = sum(on[0] <= time for time in times)
        print(
            f"  run {repeat + 1}: from {on[0] / 1000:.2f} s to {on[-1] / 1000:.2f} s,"
            f" and in {100 * len(on) / share:.0f}% of the choices after it first counted"
        )
        for policy in POLICIES:
            turns = runs[policy][repeat].live.turns
            for camera in range(len(cameras)):
                count = sum(
                    t["camera"] == camera and on[0] <= t["started_ms"] <= on[-1] for t in turns
                )
                rates.setdefault((policy, camera), []).append(count / (on[-1] - on[0]) * 1000)
    for camera, name in enumerate(cameras):
        row = "".join(spread(rates[policy, camera]).rjust(27) for policy in POLICIES)
        print("  " + name.ljust(20) + row)


def check_boxes(
    run: GpuRun, drive: Drive, pictures: list[list[Path]], detect: Callable[[Path], list[Box]]
) -> tuple[int, int]:
    """How many boxes C++ and Python found in total, and how many have no partner."""
    total = wrong = 0
    for turn, rows in zip(run.live.turns, run.boxes):
        camera = int(turn["camera"])
        times = drive.frames_ms[camera]
        after = bisect.bisect_left(times, turn["captured_ms"])
        near = range(max(after - 1, 0), min(after + 1, len(times)))
        position = min(near, key=lambda i: abs(times[i] - turn["captured_ms"]))
        expected = detect(pictures[camera][position])
        found = boxes_of(rows)
        total += len(expected) + len(found)
        wrong += unmatched(expected, found) + unmatched(found, expected)
    return total, wrong


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the C++ system with the real detector.")
    parser.add_argument("log", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build/cuda-torch"))
    parser.add_argument("--limit", type=float, default=150.0)
    parser.add_argument("--start", type=float, default=0.0, help="second of the drive")
    parser.add_argument("--seconds", type=float, default=16.0, help="run only this much")
    parser.add_argument("--repeats", type=int, default=1, help="runs of each policy")
    args = parser.parse_args()

    whole = load_argoverse(args.log)
    pictures = find_pictures(args.log, whole, args.start, args.seconds)
    drive = part(whole, args.start, args.seconds)
    runs = run_gpu(
        args.build / "mfs_live_gpu", args.model, drive, pictures, args.limit, args.repeats
    )

    python = PythonDetector()  # only now, so that it doesn't use the GPU during the runs
    failed = False
    for policy, name in POLICIES.items():
        for repeat, run in enumerate(runs[policy]):
            detect_ms = [float(rows[0]["detect_ms"]) for rows in run.boxes]
            motion_ms = [float(rows[0]["motion_ms"]) for rows in run.boxes]
            # The simulator gets the times that were just measured. It may need a few more.
            usual_ms = sorted(detect_ms)[len(detect_ms) // 2]
            frames = sum(map(len, drive.frames_ms))
            same_speed = replace(drive, motion_ms=sum(motion_ms) / frames)
            shares = {frame: share for turn in run.moved for frame, share in turn.items()}

            print_header(f"{name}, run {repeat + 1}")
            report = simulated(
                same_speed, detect_ms + [usual_ms] * frames, args.limit, policy != "newest",
                shares.__getitem__ if policy == "motion" else None,
            )  # fmt: skip
            print_report("simulated", report, args.limit)
            print_report("live GPU", run.live.report, args.limit)
            print_choices(run.live)
            print(f"  {percentiles('Detection', detect_ms)}")
            print(f"  {percentiles('Motion for all new frames', motion_ms)}")
            failed |= run.live.differences > 0
            if policy == "motion":
                wrong = wrong_motion(run, len(drive.cameras))
                print(f"  Urgency from motion: {wrong} turns different in Python")
                failed |= wrong > 0

            total, wrong = check_boxes(run, drive, pictures, python.detect)
            print(f"  Boxes from C++ and Python: {total}, without a partner: {wrong}")
            failed |= total == 0 or wrong > MAX_UNMATCHED * total
    print_when_still(runs, drive.cameras)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
