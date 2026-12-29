"""Times the detectors on real images and picks one.

    python detector/benchmark.py IMAGE_FOLDER [--frames 600] [--csv times.csv]

Each time covers one frame, from an image in CPU memory to boxes in CPU memory.
Reading and decoding the image file is not included.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from detectors import CANDIDATES
from PIL import Image

FRAME_SIZE = (1280, 720)  # width, height: the same as for motion estimation

# The rule for choosing, fixed before measuring: the most accurate model that is
# usually fast enough to leave the scheduler spare time, and rarely very slow.
MAX_MEDIAN_MS = 20.0
MAX_P99_MS = 40.0


@dataclass(frozen=True)
class Timing:
    model: str
    image: str
    ms: float
    objects: int


def pick_images(folder: Path, count: int) -> list[Path]:
    """Return up to count JPEG files, spread evenly over everything in the folder."""
    paths = sorted(folder.rglob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"no .jpg files in {folder}")
    count = min(count, len(paths))
    return [paths[i * len(paths) // count] for i in range(count)]


def load_frame(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB").resize(FRAME_SIZE)))


def time_detectors(detectors: dict, images: list[Path], wait, warmups: int = 20) -> list[Timing]:
    """Time every detector on every image.

    wait() must return only when the GPU has finished its work. The detectors take
    turns on each image, so a change in the GPU's clock speed affects all of them.
    """
    first = load_frame(images[0])
    for detector in detectors.values():
        for _ in range(warmups):
            detector.detect(first)

    timings = []
    for path in images:
        frame = load_frame(path)
        for name, detector in detectors.items():
            wait()
            start = time.perf_counter()
            found = detector.detect(frame)
            wait()
            ms = (time.perf_counter() - start) * 1000
            timings.append(Timing(name, path.name, ms, len(found.names)))
    return timings


def percentile(values: list[float], percent: float) -> float:
    """The smallest value that at least this percentage of the values don't exceed."""
    ordered = sorted(values)
    position = -(-len(ordered) * percent // 100)  # rounds up
    return ordered[max(int(position), 1) - 1]


def choose(times_ms: dict[str, list[float]], accuracy: dict[str, float]) -> str | None:
    """Return the most accurate model within both time limits, or None."""
    fast_enough = [
        name
        for name, times in times_ms.items()
        if percentile(times, 50) <= MAX_MEDIAN_MS and percentile(times, 99) <= MAX_P99_MS
    ]
    return max(fast_enough, key=lambda name: accuracy[name], default=None)


def print_report(timings: list[Timing]) -> None:
    times: dict[str, list[float]] = {}
    objects: dict[str, list[int]] = {}
    for timing in timings:
        times.setdefault(timing.model, []).append(timing.ms)
        objects.setdefault(timing.model, []).append(timing.objects)

    print("            COCO    time per frame, ms                  objects")
    print("model        mAP   median     p95     p99     max   per frame")
    for name, values in times.items():
        print(
            f"{name:<11}{CANDIDATES[name].coco_map:5.1f}"
            + "".join(f"{percentile(values, p):8.2f}" for p in (50, 95, 99, 100))
            + f"{sum(objects[name]) / len(values):12.1f}"
        )
    best = choose(times, {name: each.coco_map for name, each in CANDIDATES.items()})
    print(
        f"most accurate with median <= {MAX_MEDIAN_MS:.0f} ms and p99 <= {MAX_P99_MS:.0f} ms: "
        f"{best or 'none'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Time the detectors on real images.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument("--csv", type=Path, help="also save every single time here")
    args = parser.parse_args()

    images = pick_images(args.folder, args.frames)
    on_gpu = torch.cuda.is_available()
    device = "cuda" if on_gpu else "cpu"
    print(f"{len(images)} frames at {FRAME_SIZE[0]}x{FRAME_SIZE[1]}, PyTorch {torch.__version__}")
    print(f"device: {torch.cuda.get_device_name() if on_gpu else 'CPU (not a GPU result)'}")

    detectors = {name: candidate.load(device) for name, candidate in CANDIDATES.items()}
    timings = time_detectors(detectors, images, torch.cuda.synchronize if on_gpu else lambda: None)
    print_report(timings)
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["model", "image", "ms", "objects"])
            writer.writerows((t.model, t.image, f"{t.ms:.3f}", t.objects) for t in timings)


if __name__ == "__main__":
    main()
