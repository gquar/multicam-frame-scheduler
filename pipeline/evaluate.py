"""Does the work of one job: replays a drive many times and sums up each camera."""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parents[1] / "simulator"))

from drive import ARGOVERSE_CAMERAS, Drive, load_argoverse
from jobs import CameraResult, Job
from replay import FULL_SIZE_TIMES, load_times, replay


@lru_cache(maxsize=8)
def load(drives: Path, name: str) -> Drive:
    return load_argoverse(drives / name)


def evaluate(drives: Path, job: Job) -> list[CameraResult]:
    """The same job always gives the same results, so it is safe to run it again."""
    drive = load(drives, job.drive)
    detect_ms = [ms * job.slowdown for ms in load_times(FULL_SIZE_TIMES)]
    reports = [replay(drive, detect_ms, job.limit_ms, seed=seed) for seed in range(1, job.runs + 1)]

    results = []
    for policy in reports[0]:
        for camera, name in enumerate(drive.cameras):
            mine = [report[policy] for report in reports]
            reactions = [report.reaction_ms(camera) for report in mine]
            results.append(
                CameraResult(
                    policy=policy,
                    camera=name,
                    per_second=mean(
                        r.results_per_second(camera, 0, drive.duration_ms) for r in mine
                    ),
                    reaction_ms=mean(average for average, _ in reactions),
                    worst_reaction_ms=max(worst for _, worst in reactions),
                    longest_gap_ms=max(r.longest_gap_ms(camera) for r in mine),
                    misses=sum(r.missed_limits(camera, job.limit_ms) for r in mine),
                )
            )
    return results


def write_made_up_drives(folder: Path, count: int, seconds: float = 16.0) -> None:
    """Drives with made-up frame times, for trying the pipeline without a dataset.

    They have the layout of Argoverse 2 logs, but every picture is an empty file:
    a replay only needs the times in the names.
    """
    for number in range(count):
        for camera, name in enumerate(ARGOVERSE_CAMERAS):
            pictures = folder / f"made-up-{number}" / "sensors" / "cameras" / name
            pictures.mkdir(parents=True, exist_ok=True)
            for frame in range(int(seconds * 20)):
                offset_ms = 5 * camera + number  # the cameras don't fire together
                (pictures / f"{(frame * 50 + offset_ms) * 1_000_000}.jpg").touch()
