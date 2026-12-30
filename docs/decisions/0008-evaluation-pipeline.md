# 8. Evaluating policies with many workers

**Status:** first version working, on one machine and without a GPU. [Measured](../../results/2026-12-30-evaluation-pipeline.md).

## Problem
One drive is not enough to compare scheduling policies. Many drives, settings and random detection times take long on one process, and a crash partway must not lose results or count any twice.

## Decision
Keep the queue in PostgreSQL. A job is one drive with one setting, replayed many times.

- **Taking a job:** workers use `SELECT ... FOR UPDATE SKIP LOCKED`, so two of them never take the same job and they don't wait for each other.
- **Dead workers:** a job is lent for a limited time (a lease), which a living worker keeps renewing. When a worker dies, its lease runs out and another one takes over.
- **Slow workers:** a worker can come back after its lease ran out. Each attempt has a number, and only the latest attempt may save results.
- **Saving:** the results and the job's new state are saved in one transaction, both or neither.
- **Jobs that always fail:** a job is given up after 3 attempts, including when it kills its worker each time. The other jobs carry on.
- **Lost connection:** workers reconnect, waiting longer after each failure.

A job can run more than once, but its results are saved once. That is safe because the same job always gives the same results.

## Alternatives
- **A coordinator that hands out work over TCP:** it would need its own storage and recovery to survive a crash. PostgreSQL already has both.
- **A message queue such as RabbitMQ:** the results still need a database, and keeping the two in step is the hard part.
- **Slurm job arrays:** a good fit for GPU work on a cluster, but tied to one, and results would still have to be checked for gaps.

## Consequences
- The database is a single point of failure. Workers wait for it and carry on when it returns.
- A dead worker's job waits until its lease runs out, 10 seconds by default. A shorter lease recovers sooner, but may take jobs from workers that are only slow.
- A worker that hangs but keeps renewing is not detected yet.
