"""Runs the chosen detector on every picture of one Argoverse 2 log and saves the boxes.

    python detector/detect_log.py LOG boxes.csv [--every 1]

LOG is the folder of one log. With the boxes and the time each picture took saved,
scheduling policies can be compared without a GPU: see simulator/object_delay.py.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from benchmark import percentile
from detectors import CANDIDATES
from PIL import Image

MODEL = "rtdetrv2-s"  # see decision 5
SIDES = ["left", "top", "right", "bottom"]
COLUMNS = ["camera", "timestamp_ns", "detect_ms", "name", "score", *SIDES]
WARMUPS = 20  # untimed runs, because the first ones include one-time setup


def find_pictures(log: Path) -> list[Path]:
    """Every picture from the seven cameras around the car, but not the stereo pair."""
    pictures = sorted((log / "sensors" / "cameras").glob("ring_*/*.jpg"))
    if not pictures:
        raise FileNotFoundError(f"no pictures from ring cameras in {log}")
    return pictures


def read(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB")))


def detect_all(detector, pictures: list[Path], wait) -> tuple[list[list], list[float]]:
    """Return one row per box, and the time each picture took in ms.

    A picture with nothing in it gets one row with an empty name, so that it can
    be told apart from a picture that was never processed.
    """
    first = read(pictures[0])
    for _ in range(WARMUPS):
        detector.detect(first)

    rows, times_ms = [], []
    for path in pictures:
        frame = read(path)
        wait()
        start = time.perf_counter()
        found = detector.detect(frame)
        wait()
        times_ms.append((time.perf_counter() - start) * 1000)

        picture = [path.parent.name, path.stem, f"{times_ms[-1]:.3f}"]
        for name, score, box in zip(found.names, found.scores.tolist(), found.boxes.tolist()):
            rows.append([*picture, name, f"{score:.3f}", *(f"{side:.1f}" for side in box)])
        if not found.names:
            rows.append([*picture, "", "", "", "", "", ""])
    return rows, times_ms


def count_boxes(rows: list[list]) -> int:
    """The rows with a box in them, leaving out pictures where nothing was found."""
    name = COLUMNS.index("name")
    return sum(row[name] != "" for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save the boxes for every picture of a log.")
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--every", type=int, default=1, help="use only every Nth picture")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device, name, wait = "cuda", torch.cuda.get_device_name(), torch.cuda.synchronize
    elif torch.backends.mps.is_available():
        device, name, wait = "mps", "Apple GPU (for trying it out)", torch.mps.synchronize
    else:
        device, name, wait = "cpu", "CPU (for trying it out)", lambda: None

    pictures = find_pictures(args.log)[:: args.every]
    print(f"{MODEL} on {len(pictures)} pictures, PyTorch {torch.__version__}, {name}")
    detector = CANDIDATES[MODEL].load(device)
    rows, times_ms = detect_all(detector, pictures, wait)
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(rows)

    print(f"{count_boxes(rows)} boxes saved to {args.output}")
    print(
        f"time per picture at full size: median {percentile(times_ms, 50):.2f} ms, "
        f"p99 {percentile(times_ms, 99):.2f} ms, max {max(times_ms):.2f} ms"
    )


if __name__ == "__main__":
    main()
