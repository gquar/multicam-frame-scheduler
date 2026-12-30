"""The job queue, kept in PostgreSQL.

Every change is one transaction, so a crash at any moment leaves a job either
untouched or completely changed. All times come from the database's clock, so the
workers' own clocks don't matter.
"""

from __future__ import annotations

import os
from dataclasses import astuple, dataclass
from pathlib import Path

import psycopg

SCHEMA = Path(__file__).with_name("schema.sql")
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class Job:
    id: int
    attempt: int  # goes up each time the job is taken, so it shows who has it now
    drive: str
    limit_ms: float
    slowdown: float
    runs: int


@dataclass(frozen=True)
class CameraResult:
    policy: str
    camera: str
    per_second: float
    reaction_ms: float
    worst_reaction_ms: float
    longest_gap_ms: float
    misses: int


def connect(url: str | None = None) -> psycopg.Connection:
    """Connect to url, or to DATABASE_URL."""
    return psycopg.connect(url or os.environ["DATABASE_URL"], autocommit=True)


def create_tables(db: psycopg.Connection) -> None:
    db.execute(SCHEMA.read_text())


def submit(
    db: psycopg.Connection,
    experiment: str,
    drives: list[str],
    limits_ms: list[float],
    slowdowns: list[float],
    runs: int,
) -> int:
    """Add a job for every combination, and return how many were new."""
    added = 0
    with db.transaction():
        for drive in drives:
            for limit_ms in limits_ms:
                for slowdown in slowdowns:
                    added += db.execute(
                        "INSERT INTO jobs (experiment, drive, limit_ms, slowdown, runs)"
                        " VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                        (experiment, drive, limit_ms, slowdown, runs),
                    ).rowcount
    return added


def claim(db: psycopg.Connection, worker: str, lease_s: float) -> Job | None:
    """Take the oldest job that is waiting or whose worker stopped renewing it."""
    with db.transaction():
        # A job that keeps killing its workers must not be retried forever.
        db.execute(
            "UPDATE jobs SET state = 'failed', finished_at = now(),"
            " error = 'the worker stopped responding'"
            " WHERE state = 'running' AND lease_until < now() AND attempts >= %s",
            (MAX_ATTEMPTS,),
        )
        # SKIP LOCKED lets workers pass over a job that another one is taking right
        # now, so they never wait for each other or take the same job.
        row = db.execute(
            """
            UPDATE jobs
            SET state = 'running', worker = %s, attempts = attempts + 1,
                started_at = now(), lease_until = now() + make_interval(secs => %s)
            WHERE id = (
                SELECT id FROM jobs
                WHERE state = 'waiting' OR (state = 'running' AND lease_until < now())
                ORDER BY id
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            RETURNING id, attempts, drive, limit_ms, slowdown, runs
            """,
            (worker, lease_s),
        ).fetchone()
    return Job(*row) if row else None


def renew(db: psycopg.Connection, job: Job, lease_s: float) -> bool:
    """Keep the job for longer. False if it now belongs to another attempt."""
    renewed = db.execute(
        "UPDATE jobs SET lease_until = now() + make_interval(secs => %s)"
        " WHERE id = %s AND attempts = %s AND state = 'running'",
        (lease_s, job.id, job.attempt),
    )
    return renewed.rowcount == 1


def finish(db: psycopg.Connection, job: Job, results: list[CameraResult]) -> bool:
    """Save the results and mark the job done, both or neither.

    Returns False and saves nothing if another attempt has taken over. That happens
    when a slow worker comes back after its lease ran out.
    """
    with db.transaction():
        done = db.execute(
            "UPDATE jobs SET state = 'done', finished_at = now(), error = NULL"
            " WHERE id = %s AND attempts = %s AND state = 'running'",
            (job.id, job.attempt),
        )
        if done.rowcount == 0:
            return False
        with db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO results VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [(job.id, *astuple(result)) for result in results],
            )
    return True


def fail(db: psycopg.Connection, job: Job, error: str) -> None:
    """Give the job back for another attempt, or give up after the last one."""
    db.execute(
        """
        UPDATE jobs
        SET error = %s,
            state = CASE WHEN attempts < %s THEN 'waiting' ELSE 'failed' END,
            finished_at = CASE WHEN attempts < %s THEN NULL ELSE now() END
        WHERE id = %s AND attempts = %s AND state = 'running'
        """,
        (error, MAX_ATTEMPTS, MAX_ATTEMPTS, job.id, job.attempt),
    )


def unfinished(db: psycopg.Connection) -> int:
    return db.execute(
        "SELECT count(*) FROM jobs WHERE state IN ('waiting', 'running')"
    ).fetchone()[0]
