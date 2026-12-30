# Evaluation pipeline, 2026-12-30

**Four workers finished the same work 3.8 times faster than one. With two of the four killed partway, every job still finished, and the results were identical.**

The work is 36 jobs: 6 Argoverse 2 drives with 3 limits and 2 detection speeds. Each job replays its drive 40 times with both policies, for 2,880 simulated replays in total.

| Workers | Round 1 | Round 2 | Round 3 | Speedup (median) |
|---|---|---|---|---|
| 1 | 27.08 s | 27.34 s | 27.29 s | 1 |
| 2 | 13.69 s | 14.02 s | 14.03 s | 1.9 |
| 4 | 7.03 s | 7.50 s | 7.14 s | 3.8 |
| 8 | 3.92 s | 4.30 s | 4.05 s | 6.7 |

Times run from the first job taken to the last one finished. Starting the processes is not included.

## Killing workers
Two of four workers were killed with `SIGKILL` in the middle of a job. The lease was 2 seconds.

- Both lost jobs were taken over by the remaining workers, and all 36 finished in 13.9 s.
- All 504 rows of results matched the run without crashes exactly, with none missing or repeated.

An [automated test](../pipeline/test_pipeline.py) does the same on every push, with made-up drives.

## Limits
- All workers and the database ran on one computer. Several computers were not tested.
- The jobs are simulated replays on the CPU. Detection on a GPU is not part of the pipeline yet.
- Small amounts of data: only the times of the pictures are read, not the pictures.
- One run with killed workers was timed.

## Setup
- **Computer:** Apple M4 Pro, 12 cores, 24 GB of memory
- **Software:** Python 3.13.5, PostgreSQL 18.7, psycopg 3.3.11
