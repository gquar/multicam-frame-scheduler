"""Asks whether each policy sees real objects late, or misses them.

    python simulator/object_delay.py LOG boxes.csv [--limit 150] [--runs 20]

LOG is the folder of one Argoverse 2 log, with its labels. boxes.csv has what the
detector finds in every picture and how long each one took, from
detector/detect_log.py. Each policy only gets to see the boxes from the pictures it
processes. The schedule is simulated, with detection times drawn from the measured ones.

Comparing with the detector on every picture separates two kinds of failure:
an object it never finds is the model's miss, not the scheduler's.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import numpy as np
from drive import Drive, load_argoverse
from labels import Labels, View
from policies import SimpleQueue
from replay import plan, replay
from simulation import RecordedCamera, Report, simulate

# The labels' boxes are looser than the detector's, so ask for less overlap than
# the usual half.
MIN_OVERLAP = 0.3

NAMES = {  # what the detector may call each kind of object
    "vehicle": {"car", "truck", "bus"},
    "pedestrian": {"person"},
    "cyclist": {"person", "bicycle", "motorcycle"},
}

# Objects in view this early were there before the recording began, so when a policy
# first sees them says nothing about how it reacts to something new.
STARTUP_MS = 200.0

Picture = tuple[int, float]  # camera, capture time in ms
Boxes = list[tuple[str, np.ndarray]]  # what the detector called each one, and where


def load_boxes(path: Path) -> dict[tuple[str, int], Boxes]:
    """The detector's boxes by camera name and time in ns. Some pictures have none."""
    boxes: dict[tuple[str, int], Boxes] = defaultdict(list)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            found = boxes[row["camera"], int(row["timestamp_ns"])]
            if row["name"]:
                sides = [float(row[side]) for side in ("left", "top", "right", "bottom")]
                found.append((row["name"], np.array(sides)))
    return dict(boxes)


def load_detect_times(path: Path) -> list[float]:
    """How long the detector took on each picture, in ms, counting each picture once."""
    with path.open(newline="") as file:
        times = {
            (row["camera"], row["timestamp_ns"]): float(row["detect_ms"])
            for row in csv.DictReader(file)
        }
    return list(times.values())


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """The area two boxes share, divided by the area they cover together."""
    sides = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    if sides.min() <= 0:
        return 0.0
    shared = sides.prod()
    return float(shared / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - shared))


def match(views: list[View], boxes: Boxes) -> set[str]:
    """The labeled objects that the detector found in one picture.

    Best overlaps first, and each box can only count for one object.
    """
    pairs = [
        (overlap(view.box, box), v, b)
        for v, view in enumerate(views)
        for b, (name, box) in enumerate(boxes)
        if name in NAMES[view.kind]
    ]
    used_views, used_boxes = set(), set()
    for score, v, b in sorted(pairs, reverse=True):
        if score >= MIN_OVERLAP and v not in used_views and b not in used_boxes:
            used_views.add(v)
            used_boxes.add(b)
    return {views[v].object for v in used_views}


@dataclass(frozen=True)
class Truth:
    """What there was to see in a drive."""

    kinds: dict[str, str]  # every object that was in view, by name
    found: dict[Picture, set[str]]  # what the detector finds in each picture

    def sightings(self, name: str) -> list[Picture]:
        """The pictures the detector finds this object in, in order of time."""
        return sorted((p for p, names in self.found.items() if name in names), key=lambda p: p[1])


def find_truth(log: Path, drive: Drive, boxes: dict[tuple[str, int], Boxes]) -> Truth:
    labels = Labels(log)
    kinds: dict[str, str] = {}
    found: dict[Picture, set[str]] = {}
    for camera, name in enumerate(drive.cameras):
        images = (log / "sensors" / "cameras" / name).glob("*.jpg")
        times_ns = sorted(int(image.stem) for image in images)
        for time_ns, time_ms in zip(times_ns, drive.frames_ms[camera], strict=True):
            if (name, time_ns) not in boxes:
                raise ValueError(f"the detector was not run on {name}/{time_ns}.jpg")
            views = labels.views(name, time_ns)
            kinds.update((view.object, view.kind) for view in views)
            found[camera, time_ms] = match(views, boxes[name, time_ns])
    return Truth(kinds, found)


@dataclass(frozen=True)
class Seen:
    """How well one policy saw one object."""

    first_ms: float | None  # from the first picture it's in to the first result with it
    age_ms: float  # how old the latest sighting was, on average, while it was in view
    in_view_ms: float  # from the first picture it's in to the last


def follow(sightings: list[Picture], report: Report) -> Seen:
    """Compare what a policy saw of an object with every picture that shows it."""
    showing = set(sightings)
    start_ms, end_ms = sightings[0][1], sightings[-1][1]
    seen = [
        (result.finished_ms, result.frame.captured_ms)
        for result in report.results
        if (result.frame.camera, result.frame.captured_ms) in showing
    ]
    first_ms = seen[0][0] - start_ms if seen else None

    # Between results the latest sighting gets older steadily, so add up trapezoids.
    # Until the first result, count from when the object appeared.
    total, now, latest = 0.0, start_ms, start_ms
    for finished_ms, captured_ms in [*seen, (end_ms, end_ms)]:
        until = min(finished_ms, end_ms)
        total += (until - now) * ((now - latest) + (until - latest)) / 2
        now, latest = until, max(latest, captured_ms)
    in_view_ms = end_ms - start_ms
    return Seen(first_ms, total / in_view_ms if in_view_ms else 0.0, in_view_ms)


def print_policy(
    name: str, runs: list[dict[str, Seen]], groups: dict[str, list[str]], new: set[str]
) -> None:
    """Print how one policy saw each group of objects, averaged over its runs."""
    print(f"\n{name}")
    print("                              new objects                     all objects")
    print("                   count  never seen     first seen (ms)      count  age (ms)")
    print("                                   average  median   worst            average")
    summaries = (mean, median, max)
    for group, objects in groups.items():
        if not objects:
            continue
        arrived = [each for each in objects if each in new]
        firsts = [run[each].first_ms for run in runs for each in arrived]
        delays = [first for first in firsts if first is not None]
        missed = (len(firsts) - len(delays)) / len(runs)
        # Objects that stay in view for longer count for more.
        seen = [run[each] for run in runs for each in objects]
        age = sum(s.age_ms * s.in_view_ms for s in seen) / sum(s.in_view_ms for s in seen)
        print(
            f"  {group:<16}{len(arrived):6}{missed:12.1f}"
            + "".join(f"{summary(delays):8.0f}" if delays else f"{'-':>8}" for summary in summaries)
            + f"{len(objects):9}{age:10.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure how late objects are seen.")
    parser.add_argument("log", type=Path)
    parser.add_argument("boxes", type=Path)
    parser.add_argument("--limit", type=float, default=150.0, help="ms between results")
    parser.add_argument("--runs", type=int, default=20, help="with different detection times")
    args = parser.parse_args()

    drive = load_argoverse(args.log)
    truth = find_truth(args.log, drive, load_boxes(args.boxes))
    sightings = {name: truth.sightings(name) for name in truth.kinds}
    sightings = {name: pictures for name, pictures in sightings.items() if pictures}
    new = {name for name, pictures in sightings.items() if pictures[0][1] > STARTUP_MS}

    print(f"{len(truth.kinds)} labeled objects came into view.")
    never = [kind for name, kind in truth.kinds.items() if name not in sightings]
    print(f"The detector never finds {len(never)} of them, even with every picture.")
    print(f"{len(new)} of the others appear after the recording starts.")

    detect_ms = load_detect_times(args.boxes)
    planned_ms, reserve_ms = plan(detect_ms, len(drive.cameras), drive.motion_ms)
    print(
        f"Detection took a median of {median(detect_ms):.2f} ms and at most "
        f"{max(detect_ms):.2f} ms. Planned time per frame: {planned_ms:.1f} ms. "
        f"Reserve: {reserve_ms:.1f} ms."
    )

    # By the camera that could see each object first, then by type.
    groups = {
        "first ahead": [n for n, pictures in sightings.items() if pictures[0][0] == 0],
        "first elsewhere": [n for n, pictures in sightings.items() if pictures[0][0] != 0],
    }
    for kind in NAMES:
        groups[kind + "s"] = [n for n in sightings if truth.kinds[n] == kind]

    # The floor: what is left here comes from the model losing sight of objects.
    cameras = [RecordedCamera(times) for times in drive.frames_ms]
    instant = simulate(cameras, SimpleQueue(), 0.0, drive.duration_ms)
    runs: dict[str, list[dict[str, Seen]]] = defaultdict(list)
    runs["every picture, instantly (not possible)"] = [
        {n: follow(sightings[n], instant) for n in sightings}
    ]
    for seed in range(1, args.runs + 1):
        for policy, report in replay(drive, detect_ms, args.limit, seed=seed).items():
            runs[policy].append({n: follow(sightings[n], report) for n in sightings})
    for policy, results in runs.items():
        print_policy(policy, results, groups, new)


if __name__ == "__main__":
    main()
