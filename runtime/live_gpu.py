"""Runs the whole C++ system in real time with the real detector, and checks its work.

    python runtime/live_gpu.py LOG MODEL [--build build/cuda-torch] [--seconds 5]

LOG is the folder of one Argoverse 2 log and MODEL comes from detector/export.py. The
pictures are decoded first and kept in memory, about 13 MB each, so reading files is not
part of the measurement. Then two things are checked:
- the Python scheduler makes the same choices, and
- the Python detector finds the same objects in the same pictures.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "simulator"))
sys.path.insert(0, str(Path(__file__).parents[1] / "detector"))

import torch
from detect_log import MODEL, read
from detectors import CANDIDATES, CLASS_NAMES
from drive import Drive, load_argoverse
from live import (
    LiveRun, first_seconds, plan_arguments, print_choices, print_header, print_report, read_run,
    simulated, write_lines,
)  # fmt: skip
from PIL import Image

# Boxes with a score near 0.3 can be kept by one detector and dropped by the other
# because of rounding, so a box needs a partner only from this score.
CLEAR_SCORE = 0.35
MAX_SCORE_DIFFERENCE = 0.02
MAX_SIDE_DIFFERENCE = 2.0  # pixels, in pictures about 2048 wide
MAX_UNMATCHED = 0.01  # share of the boxes

Box = tuple[str, float, list[float]]  # name, score, sides


def find_pictures(log: Path, drive: Drive) -> list[list[Path]]:
    """Each camera's pictures, in the same order as its frame times."""
    cameras = log / "sensors" / "cameras"
    paths = [sorted((cameras / name).glob("*.jpg"), key=lambda p: int(p.stem))
             for name in drive.cameras]  # fmt: skip
    return [found[: len(times)] for found, times in zip(paths, drive.frames_ms)]


def decode(path: Path) -> tuple[tuple[int, int], bytes, bytes]:
    with Image.open(path) as image:
        return image.size, image.convert("RGB").tobytes(), image.convert("L").tobytes()


def in_order(pool: ThreadPoolExecutor, paths: list[Path], ahead: int = 16) -> Iterator[tuple]:
    """Decode several at once, without holding all of them in memory."""
    for start in range(0, len(paths), ahead):
        yield from pool.map(decode, paths[start : start + ahead])


def write_pictures(pictures: list[list[Path]], folder: Path) -> list[tuple[int, int]]:
    """Write the decoded pictures to one file. Returns each camera's width and height."""
    sizes = []
    with (folder / "pictures").open("wb") as file, ThreadPoolExecutor() as pool:
        for paths in pictures:
            seen = set()
            for size, rgb, gray in in_order(pool, paths):
                seen.add(size)
                file.write(rgb)
                file.write(gray)
            if len(seen) != 1:
                raise ValueError(f"{paths[0].parent.name} has pictures of different sizes")
            sizes.append(seen.pop())
    write_lines(folder / "sizes", [list(size) for size in sizes])
    return sizes


def run_gpu(
    binary: Path, model: Path, drive: Drive, folder: Path, limit_ms: float, urgency: bool
) -> tuple[LiveRun, list[list[dict[str, str]]]]:
    """The run, and for each turn its rows from the file of boxes."""
    results, trace, boxes = folder / "results", folder / "trace", folder / "boxes"
    command = [
        binary, write_lines(folder / "frames", drive.frames_ms), folder / "sizes",
        folder / "pictures", model, repr(limit_ms), *plan_arguments(drive, urgency),
        results, trace, boxes,
    ]  # fmt: skip
    done = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    run = read_run(drive, done.stdout, results, trace)
    with boxes.open(newline="") as file:
        groups = itertools.groupby(csv.DictReader(file), key=lambda row: int(row["turn"]))
        turns = [list(rows) for _, rows in groups]
    if len(turns) != len(run.turns):
        raise ValueError("the boxes and the results don't match")
    return run, turns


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the C++ system with the real detector.")
    parser.add_argument("log", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build/cuda-torch"))
    parser.add_argument("--limit", type=float, default=150.0)
    parser.add_argument("--seconds", type=float, default=5.0, help="run only this much")
    parser.add_argument("--scratch", type=Path, help="a folder with room for the pictures")
    args = parser.parse_args()

    drive = first_seconds(load_argoverse(args.log), args.seconds)
    pictures = find_pictures(args.log, drive)
    failed = False
    with tempfile.TemporaryDirectory(dir=args.scratch) as name:
        folder = Path(name)
        write_pictures(pictures, folder)
        runs = {}
        for urgency in (False, True):
            runs[urgency] = run_gpu(
                args.build / "mfs_live_gpu", args.model, drive, folder, args.limit, urgency
            )

    python = PythonDetector()  # only now, so that it doesn't use the GPU during the runs
    for urgency, (run, turns) in runs.items():
        detect_ms = [float(rows[0]["detect_ms"]) for rows in turns]
        motion_ms = [float(rows[0]["motion_ms"]) for rows in turns]
        # The simulator gets the times that were just measured. It may need a few more.
        usual_ms = sorted(detect_ms)[len(detect_ms) // 2]
        spare = [usual_ms] * sum(map(len, drive.frames_ms))
        same_speed = replace(drive, motion_ms=sum(motion_ms) / sum(map(len, drive.frames_ms)))

        print_header(urgency)
        report = simulated(same_speed, detect_ms + spare, args.limit, urgency)
        print_report("simulated", report, args.limit)
        print_report("live GPU", run.report, args.limit)
        print_choices(run)
        print(f"  {percentiles('Detection', detect_ms)}")
        print(f"  {percentiles('Motion for all new frames', motion_ms)}")

        total = wrong = 0
        for turn, rows in zip(run.turns, turns):
            camera = int(turn["camera"])
            position = min(
                range(len(drive.frames_ms[camera])),
                key=lambda i: abs(drive.frames_ms[camera][i] - turn["captured_ms"]),
            )
            expected = python.detect(pictures[camera][position])
            found = boxes_of(rows)
            total += len(expected) + len(found)
            wrong += unmatched(expected, found) + unmatched(found, expected)
        print(f"  Boxes from C++ and Python: {total}, without a partner: {wrong}")
        failed |= run.differences > 0 or total == 0 or wrong > MAX_UNMATCHED * total
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
