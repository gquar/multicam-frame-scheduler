"""Takes jobs from the queue until none are left."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import psycopg
from evaluate import evaluate
from jobs import Job, claim, connect, fail, finish, renew, unfinished

log = logging.getLogger("worker")

IDLE_S = 0.1  # between looks when every job is taken
RECONNECT_TRIES = 10


class Lease:
    """Renews a job in the background while it is being worked on.

    It has its own connection, because the worker is busy meanwhile.
    """

    def __init__(self, url: str | None, job: Job, lease_s: float) -> None:
        self._url, self._job, self._lease_s = url, job, lease_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._keep_renewing, daemon=True)

    def __enter__(self) -> None:
        self._thread.start()

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join()

    def _keep_renewing(self) -> None:
        # Three chances to renew before the lease runs out. Short jobs never need one.
        if self._stop.wait(self._lease_s / 3):
            return
        try:
            with connect(self._url) as db:
                while renew(db, self._job, self._lease_s):
                    if self._stop.wait(self._lease_s / 3):
                        return
        except psycopg.OperationalError as error:
            # Without renewals another worker may take over. finish() handles that.
            log.warning("job %d can't be renewed: %s", self._job.id, error)


def work_on(db: psycopg.Connection, url: str | None, job: Job, drives: Path, lease_s: float):
    try:
        with Lease(url, job, lease_s):
            results = evaluate(drives, job)
    except Exception as error:  # a bad job must not stop the worker
        log.warning("job %d, attempt %d failed: %r", job.id, job.attempt, error)
        fail(db, job, repr(error))
        return
    if not finish(db, job, results):
        log.warning("job %d was taken over, so this result is dropped", job.id)


def run_worker(name: str, drives: Path, lease_s: float, url: str | None = None) -> None:
    """Work until every job is done or has failed, reconnecting if the database restarts."""
    tries = 0
    while True:
        try:
            with connect(url) as db:
                tries = 0
                while True:
                    job = claim(db, name, lease_s)
                    if job is not None:
                        work_on(db, url, job, drives, lease_s)
                    elif unfinished(db) == 0:
                        return
                    else:
                        time.sleep(IDLE_S)  # someone else may still fail
        except psycopg.OperationalError as error:
            tries += 1
            if tries > RECONNECT_TRIES:
                raise
            log.warning("lost the database, trying again: %s", error)
            time.sleep(min(0.1 * 2**tries, 5))
