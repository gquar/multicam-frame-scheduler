"""Evaluates the scheduling policies on many drives, with many workers.

    export DATABASE_URL=postgresql://localhost/mfs
    python pipeline/run.py submit --drives FOLDER [--limits 125 150 200]
    python pipeline/run.py work --drives FOLDER [--workers 4]
    python pipeline/run.py status
    python pipeline/run.py report

FOLDER has one folder per Argoverse 2 log. Only the pictures' names are used. To try
it without a dataset, `python pipeline/run.py make-drives FOLDER` makes some up.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import sys
from pathlib import Path

from evaluate import write_made_up_drives
from jobs import connect, create_tables, submit
from worker import run_worker

STATUS = """
SELECT count(*) FILTER (WHERE state = 'waiting') AS waiting,
       count(*) FILTER (WHERE state = 'running') AS running,
       count(*) FILTER (WHERE state = 'done') AS done,
       count(*) FILTER (WHERE state = 'failed') AS failed,
       coalesce(sum(greatest(attempts - 1, 0)), 0) AS retries,
       percentile_cont(ARRAY[0.5, 0.99]) WITHIN GROUP (
           ORDER BY extract(epoch FROM finished_at - started_at)
       ) FILTER (WHERE state = 'done') AS seconds
FROM jobs
"""

# Per drive first, so that every drive counts the same.
REPORT = """
WITH per_drive AS (
    SELECT j.experiment, j.limit_ms, j.slowdown, r.policy, j.drive,
           avg(r.per_second) FILTER (WHERE r.camera = 'ring_front_center') AS front,
           avg(r.per_second) FILTER (WHERE r.camera <> 'ring_front_center') AS others,
           avg(r.reaction_ms) FILTER (WHERE r.camera = 'ring_front_center') AS front_reaction,
           avg(r.reaction_ms) FILTER (WHERE r.camera <> 'ring_front_center') AS other_reaction,
           max(r.longest_gap_ms) AS longest_gap,
           sum(r.misses) AS misses
    FROM jobs j JOIN results r ON r.job_id = j.id
    GROUP BY j.id, r.policy
)
SELECT experiment, limit_ms, slowdown, policy, count(*), avg(front), avg(others),
       avg(front_reaction), avg(other_reaction), max(longest_gap), sum(misses)
FROM per_drive
GROUP BY experiment, limit_ms, slowdown, policy
ORDER BY experiment, limit_ms, slowdown, policy
"""


def find_drives(folder: Path) -> list[str]:
    drives = sorted(path.parents[1].name for path in folder.glob("*/sensors/cameras"))
    if not drives:
        sys.exit(f"no drives in {folder}")
    return drives


def start_workers(count: int, drives: Path, lease_s: float) -> list[multiprocessing.Process]:
    """Separate processes, so that one can crash without taking the others along."""
    context = multiprocessing.get_context("spawn")
    workers = []
    for number in range(count):
        name = f"{os.uname().nodename}-{os.getpid()}-{number}"
        workers.append(context.Process(target=run_worker, args=(name, drives, lease_s)))
        workers[-1].start()
    return workers


def print_status() -> None:
    with connect() as db:
        waiting, running, done, failed, retries, seconds = db.execute(STATUS).fetchone()
        print(f"{waiting} waiting, {running} running, {done} done, {failed} failed")
        print(f"{retries} retries")
        if seconds:
            print(f"time per job: median {seconds[0]:.2f} s, p99 {seconds[1]:.2f} s")
        for job, drive, error in db.execute(
            "SELECT id, drive, error FROM jobs WHERE state = 'failed' ORDER BY id"
        ):
            print(f"job {job} ({drive}) failed: {error}")


def print_report() -> None:
    print("                                             results per second  reaction (ms)")
    print("experiment  limit  slowdown  policy        drives  front  others  front  others"
          "  longest gap  misses")  # fmt: skip
    with connect() as db:
        for row in db.execute(REPORT):
            name, limit, slowdown, policy, drives, *rates, gap, misses = row
            print(
                f"{name:<10}{limit:7.0f}{slowdown:10.2f}  {policy:<13}{drives:7}"
                f"{rates[0]:7.1f}{rates[1]:8.1f}{rates[2]:7.0f}{rates[3]:8.0f}"
                f"{gap:13.0f}{misses:8}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate policies on many drives.")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("submit", help="add jobs to the queue")
    add.add_argument("--drives", type=Path, required=True)
    add.add_argument("--experiment", default="limits")
    add.add_argument("--limits", type=float, nargs="+", default=[125.0, 150.0, 200.0])
    add.add_argument("--slowdowns", type=float, nargs="+", default=[1.0, 1.2])
    add.add_argument("--runs", type=int, default=50, help="replays per job")

    work = commands.add_parser("work", help="run workers until no jobs are left")
    work.add_argument("--drives", type=Path, required=True)
    work.add_argument("--workers", type=int, default=1)
    work.add_argument("--lease", type=float, default=10.0, help="seconds without a sign of life")

    commands.add_parser("status", help="show the queue")
    commands.add_parser("report", help="compare the policies")
    make = commands.add_parser("make-drives", help="write made-up drives")
    make.add_argument("folder", type=Path)
    make.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(processName)s %(message)s")

    if args.command == "submit":
        with connect() as db:
            create_tables(db)
            added = submit(
                db, args.experiment, find_drives(args.drives), args.limits, args.slowdowns,
                args.runs,
            )  # fmt: skip
        print(f"{added} new jobs")
    elif args.command == "work":
        workers = start_workers(args.workers, args.drives, args.lease)
        for worker in workers:
            worker.join()
        print_status()
        return int(any(worker.exitcode for worker in workers))
    elif args.command == "status":
        print_status()
    elif args.command == "report":
        print_report()
    else:
        write_made_up_drives(args.folder, args.count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
