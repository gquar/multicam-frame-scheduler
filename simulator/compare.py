"""Drives one simulated trip with each policy and prints how they compare.

    python simulator/compare.py [--seconds 60] [--seed 1] [--signal-limit 150]

The car drives forward and has its left signal on for the middle third of the trip.
Only the motion estimation time was measured on a GPU. The rest is made up.
"""

from __future__ import annotations

import argparse
import statistics

from policies import NewestFrameFirst, SimpleQueue, UrgentFirst
from scheduler import Situation
from simulation import Camera, Report, simulate, varying_gpu_ms

CAMERAS = ["front", "left", "right", "rear"]
PERIOD_MS = 1000 / 30
LIMIT_MS = 200.0
# A camera's limit while its turn signal is on. It helps with the slow made-up times
# below. With the measured ones it isn't needed (see decision 3).
SIGNAL_LIMIT_MS = 150.0

# One CudaMotionEstimator call on an A100 slice, including copies. See results/.
MOTION_MS = 0.383

# A usual turn: 20 ms to detect, plus motion for the 3 frames that arrive meanwhile.
PLANNED_GPU_MS = 20.0 + 3 * MOTION_MS
# A very slow one: 80 ms to detect, plus motion for the 10 frames that arrive.
RESERVE_MS = 80.0 + 10 * MOTION_MS - PLANNED_GPU_MS


def situations(signal_on: bool) -> list[Situation]:
    """Driving forward, with something moving on the right."""
    return [
        Situation(in_travel_direction=True, motion=0.4),
        Situation(signal_on=signal_on, motion=0.1),
        Situation(motion=0.8),
        Situation(motion=0.1),
    ]


def run_trip(
    seconds: float, seed: int, signal_limit_ms: float = SIGNAL_LIMIT_MS
) -> dict[str, Report]:
    """Run every policy on the same frames and the same GPU times."""
    duration_ms = seconds * 1000
    cameras = [Camera(PERIOD_MS, offset_ms=i * PERIOD_MS / 4) for i in range(4)]
    limits = [LIMIT_MS] * 4

    def situations_at(now_ms: float) -> list[Situation]:
        return situations(signal_on=duration_ms / 3 <= now_ms < duration_ms * 2 / 3)

    policies = {
        "simple queue": SimpleQueue(),
        "newest first": NewestFrameFirst(limits),
        "urgent first": UrgentFirst(limits, situations_at, PLANNED_GPU_MS, RESERVE_MS),
        "urgent first, shorter limit while signaling": UrgentFirst(
            limits, situations_at, PLANNED_GPU_MS, RESERVE_MS, signal_limit_ms
        ),
    }
    return {
        name: simulate(cameras, policy, varying_gpu_ms(seed), duration_ms, MOTION_MS)
        for name, policy in policies.items()
    }


def print_report(name: str, report: Report) -> None:
    ages = [r.age_ms for r in report.results]
    print(f"\n{name}")
    print(f"  result age: median {statistics.median(ages):.0f} ms, worst {max(ages):.0f} ms")
    print(f"  frames skipped: {report.skipped / report.produced:.0%}")
    print("           results per second        longest   missed")
    print(f"  camera   before  signal   after    gap (ms)  {LIMIT_MS:.0f} ms")
    third = report.duration_ms / 3
    for camera, camera_name in enumerate(CAMERAS):
        rates = [report.results_per_second(camera, i * third, (i + 1) * third) for i in range(3)]
        print(
            f"  {camera_name:<7}"
            + "".join(f"{rate:8.1f}" for rate in rates)
            + f"{report.longest_gap_ms(camera):12.0f}{report.missed_limits(camera, LIMIT_MS):8}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the scheduling policies.")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--signal-limit", type=float, default=SIGNAL_LIMIT_MS)
    args = parser.parse_args()

    print("Simulated trip. Detection times are made up.")
    for name, report in run_trip(args.seconds, args.seed, args.signal_limit).items():
        print_report(name, report)


if __name__ == "__main__":
    main()
