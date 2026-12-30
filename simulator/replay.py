"""Replays a recorded drive through each policy.

    python simulator/replay.py nuscenes TABLES CAN_BUS [--scene scene-0061]
    python simulator/replay.py argoverse LOG [--pretend-left-signal 5 10]

For nuScenes mini, TABLES is its v1.0-mini folder with scene.json. For Argoverse 2,
LOG is the folder of one log. Frame times are real, and so are nuScenes' turn
signals. Argoverse has none, so --pretend-left-signal makes one up, from one second
to another. Detection times are drawn from the ones measured on a GPU with nothing
else running. The schedule itself is simulated.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from drive import Drive, TurnSignal, load_argoverse, load_nuscenes
from policies import NewestFrameFirst, UrgentFirst
from scheduler import Alert, SilenceAlarm
from simulation import RecordedCamera, Report, measured_gpu_ms, simulate

TIMES = Path(__file__).with_name("rtdetrv2_s_times.csv")  # 1280x720 pictures
FULL_SIZE_TIMES = Path(__file__).with_name("rtdetrv2_s_full_size_times.csv")  # Argoverse's


def load_times(path: Path = TIMES) -> list[float]:
    """The measured detection times (see decision 5)."""
    with path.open(newline="") as file:
        return [float(row["ms"]) for row in csv.DictReader(file)]


def plan(detect_ms: list[float], cameras: int, motion_ms: float) -> tuple[float, float]:
    """The time to plan for one frame, and the reserve for one very slow frame.

    A usual turn is a median detection plus motion for 2 new frames. The slowest is
    the slowest detection measured plus motion for a new frame from every camera.
    """
    usual = sorted(detect_ms)[len(detect_ms) // 2] + 2 * motion_ms
    slowest = max(detect_ms) + cameras * motion_ms
    return usual, slowest - usual


def replay(
    drive: Drive,
    detect_ms: list[float],
    limit_ms: float,
    signal_limit_ms: float | None = None,
    seed: int = 1,
) -> dict[str, Report]:
    """Run every policy on the same frames and the same GPU times.

    With signal_limit_ms, also try a shorter limit for a camera while it signals.
    """
    limits = [limit_ms] * len(drive.cameras)
    planned_ms, reserve_ms = plan(detect_ms, len(drive.cameras), drive.motion_ms)
    policies = {
        "newest first": NewestFrameFirst(limits),
        "urgent first": UrgentFirst(limits, drive.situations, planned_ms, reserve_ms),
    }
    if signal_limit_ms is not None:
        policies["urgent first, shorter limit while signaling"] = UrgentFirst(
            limits, drive.situations, planned_ms, reserve_ms, signal_limit_ms
        )
    cameras = [RecordedCamera(times) for times in drive.frames_ms]
    return {
        name: simulate(
            cameras, policy, measured_gpu_ms(detect_ms, seed), drive.duration_ms, drive.motion_ms
        )
        for name, policy in policies.items()
    }


def find_alerts(drive: Drive) -> list[Alert]:
    """The cameras that go silent. This depends only on when frames arrive."""
    alarm = SilenceAlarm(len(drive.cameras), drive.period_ms)
    cameras = [RecordedCamera(times) for times in drive.frames_ms]
    policy = NewestFrameFirst([float("inf")] * len(cameras))
    simulate(cameras, policy, 0.0, drive.duration_ms, alarm=alarm)
    return alarm.alerts


def signal_seconds(drive: Drive, camera: int) -> tuple[float, float]:
    """How long this camera's signal was on and off, checked every 10 ms."""
    checks = range(0, int(drive.duration_ms), 10)
    on = sum(drive.situations(now)[camera].signal_on for now in checks)
    return on / 100, (len(checks) - on) / 100


def print_report(name: str, report: Report, drive: Drive, limit_ms: float) -> None:
    """Print one policy's results.

    Reaction: how long until something new in front of the camera is noticed.
    Late: times between results that went over the limit. Avoidable: how many of
    those a faster GPU could have prevented, and how late the worst one was.
    """
    print(f"\n{name}: {report.skipped} of {report.produced} frames skipped")
    print("                     results per second    reaction (ms)      late   avoidable")
    print("  camera            signal on  signal off  average  worst   total  count  worst (ms)")
    for camera, camera_name in enumerate(drive.cameras):
        on_s, off_s = signal_seconds(drive, camera)
        times = [r.finished_ms for r in report.results if r.frame.camera == camera]
        on = sum(drive.situations(time)[camera].signal_on for time in times)
        rate_on = f"{on / on_s:.1f}" if on_s else "-"
        rate_off = f"{(len(times) - on) / off_s:.1f}" if off_s else "-"
        average, worst = report.reaction_ms(camera)
        late = report.avoidable_misses_ms(camera, limit_ms, drive.frames_ms[camera])
        print(
            f"  {camera_name:<17}{rate_on:>10}{rate_off:>12}{average:9.0f}{worst:7.0f}"
            f"{report.missed_limits(camera, limit_ms):8}{len(late):7}"
            + (f"{max(late):12.1f}" if late else f"{'-':>12}")
        )


def pretend_signal(start_s: float, end_s: float) -> TurnSignal:
    """A made-up signal that blinks twice a second."""
    return TurnSignal([float(ms) for ms in range(int(start_s * 1000), int(end_s * 1000), 500)])


def main() -> None:
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--limit", type=float, default=150.0, help="ms between results")
    options.add_argument("--signal-limit", type=float, help="also try this one while signaling")
    options.add_argument("--seed", type=int, default=1)
    options.add_argument(
        "--silence",
        nargs=3,
        metavar=("CAMERA", "START", "END"),
        help="pretend a camera sends nothing from one second to another",
    )
    parser = argparse.ArgumentParser(description="Replay a recorded drive.")
    datasets = parser.add_subparsers(dest="dataset", required=True)
    nuscenes = datasets.add_parser("nuscenes", parents=[options])
    nuscenes.add_argument("tables", type=Path)
    nuscenes.add_argument("can_bus", type=Path)
    nuscenes.add_argument("--scene", default="scene-0061")
    argoverse = datasets.add_parser("argoverse", parents=[options])
    argoverse.add_argument("log", type=Path)
    argoverse.add_argument(
        "--pretend-left-signal", type=float, nargs=2, metavar=("START", "END"), help="in seconds"
    )
    args = parser.parse_args()

    if args.dataset == "nuscenes":
        drive = load_nuscenes(args.tables, args.can_bus, args.scene)
    else:
        drive = load_argoverse(args.log)
        if args.pretend_left_signal:
            drive = replace(drive, left=pretend_signal(*args.pretend_left_signal))
            print("The turn signal is made up.")

    if args.silence:
        camera, start_s, end_s = args.silence
        if camera not in drive.cameras:
            parser.error(f"no camera called {camera}; choose from {', '.join(drive.cameras)}")
        drive = drive.silence(camera, float(start_s) * 1000, float(end_s) * 1000)
        print(f"{camera} is made to go silent.")

    detect_ms = load_times(TIMES if args.dataset == "nuscenes" else FULL_SIZE_TIMES)
    planned_ms, reserve_ms = plan(detect_ms, len(drive.cameras), drive.motion_ms)
    frames = sum(len(times) for times in drive.frames_ms)
    seconds = drive.duration_ms / 1000
    print(
        f"{frames} frames in {seconds:.1f} s from {len(drive.cameras)} cameras: "
        f"{frames / seconds:.0f} per second. The GPU can process about {1000 / planned_ms:.0f}."
    )
    longest = max(b - a for t in drive.frames_ms for a, b in zip(t, t[1:]))
    print(f"Longest time a camera sent nothing: {longest:.0f} ms.")
    print(f"Planned time per frame: {planned_ms:.1f} ms. Reserve: {reserve_ms:.1f} ms.")
    for alert in find_alerts(drive):
        end = "the end" if alert.ended_ms is None else f"{alert.ended_ms / 1000:.2f} s"
        name = drive.cameras[alert.camera]
        print(f"ALERT: {name} is silent, raised at {alert.raised_ms / 1000:.2f} s until {end}.")
    for name, report in replay(drive, detect_ms, args.limit, args.signal_limit, args.seed).items():
        print_report(name, report, drive, args.limit)


if __name__ == "__main__":
    main()
