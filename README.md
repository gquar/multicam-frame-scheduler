# multicam-frame-scheduler

**Decides which camera frames a GPU should analyze when it can't keep up with all of them.**

A car with seven cameras can produce more pictures than its GPU can search for objects. If every picture waits its turn, results come too late to be useful. This project always takes the newest pictures, aims to give every camera a result at least every 150 ms, and gives the spare time to the camera that matters most right now.

It is written in C++ and CUDA, with a PyTorch detector that runs without Python. After each live run, a Python version of the scheduler checks every choice that the C++ one made.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/timeline-dark.svg">
  <img src="docs/figures/timeline-light.svg" alt="Two timelines of one second. With newest first, the GPU gives all seven cameras equal turns. With urgent first, the front camera gets a turn about every 50 ms and the others share the rest.">
</picture>

## Results

On a 20 GB slice of an NVIDIA A100, replaying a real 16-second drive with seven cameras in real time:

| | Newest first | Urgent first |
|---|---|---|
| Time until something new ahead is in a result, average | 72 to 74 ms | **41 ms** |
| Results per second, front camera* | 13.4 to 13.8 | **19.7 to 20.1** |
| Results per second, each other camera* | 13.4 to 14.1 | 12.3 to 12.7 |
| Longest time without a result from a camera (limit: 150 ms) | 77 ms | 88 ms |

*Measured in the last 3 seconds, while the car stood still. The other rows cover the whole drive.

Ranges are over three runs of each policy. The GPU processed 94 to 97 of the roughly 140 pictures per second that the cameras took. No result was late. The pictures were decoded beforehand. [Details and limits](results/2026-12-30-motion-as-urgency.md)

A third policy also counts motion while the car stands still. Here, something was moving on the front left:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/cameras-dark.svg">
  <img src="docs/figures/cameras-light.svg" alt="The car from above with the results per second of each camera, for three policies. With motion, the front left camera rises from 12.5 to 18.3 while the cameras on the right get fewer.">
</picture>

More measurements:

- **Everything together for 10 minutes:** seven camera processes repeated the same 16-second drive 37 times and sent 82,658 JPEGs over TCP to the same type of GPU slice. [None went missing, no result was late](results/2026-12-30-whole-system.md), and detection didn't get slower over time. A second run also had nothing missing or late. Decoding on the CPU adds about 12 ms, so the average reaction time was 53 ms.
- **A dying camera:** when one camera process was killed, the program reported it, and [the other six lost nothing and were never late](results/2026-12-30-whole-system.md).
- **Evaluation on many workers:** four workers were [3.8 times faster than one](results/2026-12-30-evaluation-pipeline.md). With two of the four killed partway, the results were identical.
- **Shared memory, only as a benchmark:** on a Mac, a decoded picture is ready in another process [in under 1 ms, against about 2 ms over TCP](results/2026-12-30-pictures-between-processes.md). It saves little for JPEGs, so the live system doesn't use it.
- **CUDA motion estimation:** 0.38 ms per 1280x720 frame including copies, down from 1.43 ms for the first version. [Comparing four pixels per instruction](results/2026-12-28-four-pixels-at-a-time.md) and [reusing GPU memory](results/2026-12-28-reusing-gpu-memory.md) made the difference:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/motion-time-dark.svg">
  <img src="docs/figures/motion-time-light.svg" alt="Stacked bars of the time for one motion estimation: 1.43 ms in the first version, 0.65 ms with four pixels per instruction, and 0.38 ms when also reusing GPU memory.">
</picture>

[All results](results/README.md), each with its hardware, settings and limits.

## How it works

```mermaid
flowchart TB
    cameras["7 camera processes"] -->|"JPEGs over TCP"| threads["One thread per camera:<br>receive and decode"]
    threads -->|"newest frame<br>of each camera"| scheduler["Scheduler (C++)"]
    threads -->|"every frame"| motion["Motion estimation<br>(GPU, CUDA)"]
    motion -->|"how much moved"| scheduler
    scheduler -->|"chosen frame"| detector["Object detector<br>(GPU, RT-DETRv2-S)"]
    detector --> results["Detected objects<br>(such as a car or person,<br>and where it is)"]
    detector -->|"GPU is free again"| scheduler
```

The scheduler picks the next frame with [three rules](docs/decisions/0003-scheduler-rules.md):

1. **Newest frame wins.** A camera's older waiting frames are dropped.
2. **No camera waits too long.** One that is close to its 150 ms limit goes first.
3. **Spare time goes to the most urgent camera.** That is the one facing the direction of travel. While the car stands still, cameras that see [more motion](docs/decisions/0012-motion-as-urgency.md) come next. Time is spare only if every other camera can still meet its limit.

## How it is tested

- **CPU and CUDA must agree.** Both versions of motion estimation must return identical results.
- **C++ and Python must agree.** In the 10-minute run, all 57,646 choices were the ones that the Python scheduler would have made.
- **Things are broken on purpose.** Tests kill cameras and workers, silence a camera, and slow the GPU down.
- **Every push** runs the CPU tests, with checks for memory errors and data races. It also runs [five situations](checks/scenarios.py) that the scheduler must handle. GitHub's machines have no GPU, so the CUDA tests run on a cluster.

## Try it

The tests and the live scheduler need neither a GPU nor a dataset, only CMake 3.21, a C++17 compiler and Python 3.12, or newer. The first build downloads GoogleTest.

```bash
cmake --preset cpu && cmake --build --preset cpu && ctest --preset cpu

python3 -m venv .venv && .venv/bin/pip install pytest -r simulator/requirements.txt
cmake --preset cpu-release && cmake --build --preset cpu-release
.venv/bin/python runtime/live.py    # 7 made-up cameras in real time, about 35 seconds
```

[Running everything](docs/running.md) covers real drives, the detector, TCP cameras, the evaluation pipeline and CUDA.

## Limits and next steps

- **One drive.** The live GPU results come from a single 16-second recording, repeated for the long run. That tests endurance, not variety, so more drives are needed before making general claims.
- **Decoding is slow.** It takes longer than detection. Decoding on the GPU is the next thing to try.
- **No real network yet.** The cameras run on the same computer as the GPU.
- **Motion is ignored while driving,** because then everything seems to move.
- **Cameras can't reconnect** after a failure. The C++ program reports a camera whose connection closes or stays silent for 2 seconds. The faster alarm, which also notices when a camera comes back, exists only in the Python simulator.
- **Live runs have no turn signals.** The C++ scheduler has the rule for them, and it matches the Python one, but only the simulator replays real signals.
- **Shared memory** has not been timed on Linux.
- **Not a safety system.** Linux gives no guarantee for the slowest case, and faster results are not proof of safer driving.

## Finding your way around

| Folder | Contents |
|---|---|
| [src](src), [include/mfs](include/mfs) | C++ and CUDA: motion estimation, scheduler, networking, detector |
| [apps](apps), [runtime](runtime) | The live programs, and the Python scripts that start and check them |
| [simulator](simulator) | The scheduling policies in Python, and replays of real drives |
| [detector](detector) | Comparing five detectors, and exporting the chosen one for C++ |
| [pipeline](pipeline) | Evaluation on many workers, with a job queue in PostgreSQL |
| [checks](checks) | Fault situations and limits on speed |
| [results](results) | Measurements |
| [docs/decisions](docs/decisions) | Why it is built this way |
| [docs/figures.py](docs/figures.py) | Draws the figures on this page |
| [CHANGELOG.md](CHANGELOG.md) | What each release contains |

<details>
<summary>All design decisions</summary>


- [Why block matching instead of change detection](docs/decisions/0001-block-matching.md)
- [How threads agree on the best match](docs/decisions/0002-atomic-minimum.md)
- [How the scheduler chooses frames](docs/decisions/0003-scheduler-rules.md)
- [Reusing GPU memory between frames](docs/decisions/0004-reuse-gpu-memory.md)
- [Choosing an object detector](docs/decisions/0005-choosing-a-detector.md)
- [Judging the scheduler by real objects](docs/decisions/0006-judging-by-real-objects.md)
- [Shrinking frames before motion estimation](docs/decisions/0007-shrinking-frames.md)
- [Evaluating policies with many workers](docs/decisions/0008-evaluation-pipeline.md)
- [Automatic checks for speed and faults](docs/decisions/0009-automatic-checks.md)
- [Running the scheduler live in C++](docs/decisions/0010-live-scheduler.md)
- [Running the detector from C++](docs/decisions/0011-detector-in-cpp.md)
- [Using motion to decide what is urgent](docs/decisions/0012-motion-as-urgency.md)
- [Cameras over TCP](docs/decisions/0013-cameras-over-tcp.md)
- [Shared memory between processes](docs/decisions/0014-shared-memory.md)

</details>

## License

The code is under the [MIT license](LICENSE). The recorded drives come from [Argoverse 2](https://www.argoverse.org/av2.html) and [nuScenes](https://www.nuscenes.org/nuscenes), which have their own non-commercial terms and are not included.
