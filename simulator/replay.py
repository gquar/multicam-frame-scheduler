"""Replays a recorded drive through each policy.

    python simulator/replay.py TABLES CAN_BUS [--scene scene-0061] [--seed 1]

For nuScenes mini, TABLES is its v1.0-mini folder with scene.json. Frame times and
turn signals are real. Detection times are still made up.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from compare import LIMIT_MS, MOTION_MS, PLANNED_GPU_MS, RESERVE_MS, SIGNAL_LIMIT_MS
from drive import CAMERAS, Drive, load_drive
from policies import NewestFrameFirst, UrgentFirst
from simulation import RecordedCamera, Report, simulate, varying_gpu_ms


def replay(drive: Drive, seed: int) -> dict[str, Report]:
    """Run every policy on the same frames and the same GPU times."""
    limits = [LIMIT_MS] * len(CAMERAS)
    policies = {
        "newest first": NewestFrameFirst(limits),
        "urgent first": UrgentFirst(limits, drive.situations, PLANNED_GPU_MS, RESERVE_MS),
        "urgent first, shorter limit while signaling": UrgentFirst(
            limits, drive.situations, PLANNED_GPU_MS, RESERVE_MS, SIGNAL_LIMIT_MS
        ),
    }
    cameras = [RecordedCamera(times) for times in drive.frames_ms]
    return {
        name: simulate(cameras, policy, varying_gpu_ms(seed), drive.duration_ms, MOTION_MS)
        for name, policy in policies.items()
    }


def signal_seconds(drive: Drive, camera: int) -> tuple[float, float]:
    """How long this camera's signal was on and off, checked every 10 ms."""
    checks = range(0, int(drive.duration_ms), 10)
    on = sum(drive.situations(now)[camera].signal_on for now in checks)
    return on / 100, (len(checks) - on) / 100


def print_report(name: str, report: Report, drive: Drive) -> None:
    print(f"\n{name}")
    print("                    results per second       longest   missed")
    print(f"  camera            signal on  signal off   gap (ms)  {LIMIT_MS:.0f} ms")
    for camera, camera_name in enumerate(CAMERAS):
        on_s, off_s = signal_seconds(drive, camera)
        times = [r.finished_ms for r in report.results if r.frame.camera == camera]
        on = sum(drive.situations(time)[camera].signal_on for time in times)
        rate_on = f"{on / on_s:.1f}" if on_s else "-"
        rate_off = f"{(len(times) - on) / off_s:.1f}" if off_s else "-"
        print(
            f"  {camera_name:<17}{rate_on:>10}{rate_off:>12}"
            f"{report.longest_gap_ms(camera):11.0f}{report.missed_limits(camera, LIMIT_MS):8}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a recorded drive.")
    parser.add_argument("tables", type=Path)
    parser.add_argument("can_bus", type=Path)
    parser.add_argument("--scene", default="scene-0061")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    drive = load_drive(args.tables, args.can_bus, args.scene)
    frames = sum(len(times) for times in drive.frames_ms)
    longest = max(b - a for t in drive.frames_ms for a, b in zip(t, t[1:]))
    seconds = drive.duration_ms / 1000
    print(f"{args.scene}: {frames} frames in {seconds:.1f} s from {len(CAMERAS)} cameras.")
    print(f"Longest time a camera sent nothing: {longest:.0f} ms. Detection times are made up.")
    for name, report in replay(drive, args.seed).items():
        print_report(name, report, drive)


if __name__ == "__main__":
    main()
