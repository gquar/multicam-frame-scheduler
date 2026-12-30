-- One row per piece of work. A worker takes a job for a limited time (a lease) and
-- keeps renewing it. If the worker dies, the lease runs out and another takes over.
CREATE TABLE IF NOT EXISTS jobs (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    experiment  text NOT NULL,
    drive       text NOT NULL,
    limit_ms    double precision NOT NULL,
    slowdown    double precision NOT NULL,  -- detection times are multiplied by this
    runs        integer NOT NULL,           -- replays, each with other random times
    state       text NOT NULL DEFAULT 'waiting'
                CHECK (state IN ('waiting', 'running', 'done', 'failed')),
    attempts    integer NOT NULL DEFAULT 0,
    worker      text,
    lease_until timestamptz,
    started_at  timestamptz,
    finished_at timestamptz,
    error       text,
    UNIQUE (experiment, drive, limit_ms, slowdown)  -- submitting twice adds nothing
);

CREATE INDEX IF NOT EXISTS unfinished_jobs ON jobs (id) WHERE state IN ('waiting', 'running');

-- What a finished job found. The primary key makes a duplicate result impossible.
CREATE TABLE IF NOT EXISTS results (
    job_id            bigint NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    policy            text NOT NULL,
    camera            text NOT NULL,
    per_second        double precision NOT NULL,
    reaction_ms       double precision NOT NULL,  -- average
    worst_reaction_ms double precision NOT NULL,
    longest_gap_ms    double precision NOT NULL,
    misses            integer NOT NULL,           -- times over the limit, in all runs
    PRIMARY KEY (job_id, policy, camera)
);
