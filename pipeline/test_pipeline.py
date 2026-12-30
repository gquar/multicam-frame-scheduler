"""Needs a PostgreSQL server: set DATABASE_URL. Each test uses its own empty schema."""

import os
import signal
import time
import uuid

import jobs
import psycopg
import pytest
import run
import worker
from evaluate import evaluate, write_made_up_drives
from jobs import CameraResult, claim, connect, fail, finish, renew, submit, unfinished

pytestmark = pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="needs DATABASE_URL")

RESULT = CameraResult("newest first", "front", 10.0, 90.0, 160.0, 110.0, 0)
EXPIRED = -1.0  # a lease that has already run out


@pytest.fixture
def db(monkeypatch):
    schema = f"test_{uuid.uuid4().hex}"
    with connect() as admin:
        admin.execute(f"CREATE SCHEMA {schema}")
        url = psycopg.conninfo.make_conninfo(
            os.environ["DATABASE_URL"], options=f"-csearch_path={schema}"
        )
        monkeypatch.setenv("DATABASE_URL", url)  # worker processes get it too
        with connect() as connection:
            jobs.create_tables(connection)
            yield connection
        admin.execute(f"DROP SCHEMA {schema} CASCADE")


def state(db, job):
    return db.execute("SELECT state FROM jobs WHERE id = %s", (job.id,)).fetchone()[0]


def saved(db):
    """Every result, by what was asked for and not by who did it."""
    return db.execute(
        "SELECT drive, limit_ms, slowdown, policy, camera, per_second"
        " FROM jobs JOIN results ON job_id = id"
    ).fetchall()


def test_submitting_twice_adds_nothing(db):
    assert submit(db, "a", ["x", "y"], [150, 200], [1.0], runs=1) == 4
    assert submit(db, "a", ["x", "y", "z"], [150, 200], [1.0], runs=1) == 2


def test_workers_never_get_the_same_job(db):
    submit(db, "a", ["x", "y"], [150], [1.0], runs=1)
    with connect() as first, connect() as second, first.transaction():
        # The first claim is not committed yet, so its job is still locked.
        one = claim(first, "one", 60)
        two = claim(second, "two", 60)
        assert {one.drive, two.drive} == {"x", "y"}
        assert claim(second, "two", 60) is None


def test_a_dead_workers_job_is_taken_over(db):
    submit(db, "a", ["x"], [150], [1.0], runs=1)
    lost = claim(db, "dies", EXPIRED)
    again = claim(db, "lives", 60)
    assert (again.id, again.attempt) == (lost.id, 2)

    # The first worker was only slow, and now comes back.
    assert not renew(db, lost, 60)
    assert not finish(db, lost, [RESULT])
    assert db.execute("SELECT count(*) FROM results").fetchone()[0] == 0

    assert finish(db, again, [RESULT])
    assert not finish(db, again, [RESULT])
    assert db.execute("SELECT count(*) FROM results").fetchone()[0] == 1


def test_a_renewed_job_is_not_taken_over(db):
    submit(db, "a", ["x"], [150], [1.0], runs=1)
    job = claim(db, "slow", EXPIRED)
    assert renew(db, job, 60)
    assert claim(db, "other", 60) is None


def test_results_and_state_are_saved_together(db):
    submit(db, "a", ["x"], [150], [1.0], runs=1)
    job = claim(db, "one", 60)
    with pytest.raises(psycopg.errors.UniqueViolation):
        finish(db, job, [RESULT, RESULT])
    assert state(db, job) == "running"
    assert db.execute("SELECT count(*) FROM results").fetchone()[0] == 0


@pytest.mark.parametrize("crashes", [True, False])
def test_gives_up_after_the_last_attempt(db, crashes):
    submit(db, "a", ["x"], [150], [1.0], runs=1)
    for attempt in range(1, jobs.MAX_ATTEMPTS + 1):
        job = claim(db, "one", EXPIRED if crashes else 60)
        assert job.attempt == attempt
        if not crashes:
            fail(db, job, "broken")
    assert claim(db, "one", 60) is None
    assert state(db, job) == "failed"


def test_one_bad_drive_does_not_stop_the_rest(db, tmp_path):
    write_made_up_drives(tmp_path, count=1, seconds=1)
    submit(db, "a", ["made-up-0", "missing"], [150], [1.0], runs=1)
    worker.run_worker("one", tmp_path, lease_s=60)
    states = dict(db.execute("SELECT drive, state FROM jobs").fetchall())
    assert states == {"made-up-0": "done", "missing": "failed"}


def test_a_long_job_keeps_its_lease(db, tmp_path, monkeypatch):
    submit(db, "a", ["x"], [150], [1.0], runs=1)
    monkeypatch.setattr(worker, "evaluate", lambda *_: time.sleep(1.2) or [RESULT])
    job = claim(db, "one", 0.6)
    worker.work_on(db, None, job, tmp_path, 0.6)
    assert state(db, job) == "done"


def test_reconnects_when_the_database_drops_the_connection(db, tmp_path, monkeypatch):
    submit(db, "a", ["x"], [150], [1.0], runs=1)
    dropped = []

    def drop_once(drives, job):
        if not dropped:
            dropped.append(True)
            db.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity"
                " WHERE application_name = 'dropped'"
            )
        return [RESULT]

    url = psycopg.conninfo.make_conninfo(os.environ["DATABASE_URL"], application_name="dropped")
    monkeypatch.setattr(worker, "evaluate", drop_once)
    worker.run_worker("one", tmp_path, lease_s=0.5, url=url)
    assert dropped and unfinished(db) == 0
    assert db.execute("SELECT count(*) FROM results").fetchone()[0] == 1


def test_killed_workers_lose_and_repeat_nothing(db, tmp_path):
    write_made_up_drives(tmp_path, count=3)
    submit(db, "a", run.find_drives(tmp_path), [125, 150, 200], [1.0, 1.2], runs=10)
    expected = sorted(
        (job.drive, job.limit_ms, job.slowdown, r.policy, r.camera, r.per_second)
        for job in (
            jobs.Job(0, 1, drive, limit, slowdown, 10)
            for drive in run.find_drives(tmp_path)
            for limit in (125, 150, 200)
            for slowdown in (1.0, 1.2)
        )
        for r in evaluate(tmp_path, job)
    )

    workers = run.start_workers(3, tmp_path, lease_s=1)
    killed = set()
    deadline = time.monotonic() + 30
    while len(killed) < 2 and time.monotonic() < deadline:
        # Kill a worker only while it has a job, so that there is something to lose.
        for (name,) in db.execute("SELECT worker FROM jobs WHERE state = 'running'").fetchall():
            number = int(name.rsplit("-", 1)[1])
            if number not in killed and len(killed) < 2:
                os.kill(workers[number].pid, signal.SIGKILL)
                killed.add(number)
    for each in workers:
        each.join(timeout=60)

    assert sorted(each.exitcode for each in workers) == [-signal.SIGKILL, -signal.SIGKILL, 0]
    assert unfinished(db) == 0
    assert db.execute("SELECT max(attempts) FROM jobs").fetchone()[0] > 1
    assert sorted(saved(db)) == expected  # exactly, with none twice


def test_prints_the_status_and_the_report(db, tmp_path, monkeypatch, capsys):
    write_made_up_drives(tmp_path, count=2, seconds=2)
    drives = ["--drives", str(tmp_path)]
    for command in (["submit", *drives, "--runs", "1"], ["work", *drives], ["report"]):
        monkeypatch.setattr("sys.argv", ["run.py", *command])
        assert run.main() == 0
    printed = capsys.readouterr().out
    assert "12 new jobs" in printed
    assert "0 waiting, 0 running, 12 done, 0 failed" in printed
    assert "urgent first" in printed
