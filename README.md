# multicam-frame-scheduler

A motion-aware CUDA scheduler for running real-time vision on many cameras with one GPU.

**Status: early development.** Motion estimation works on the CPU and in CUDA, with identical results in tests on an NVIDIA A100. The fastest CUDA version takes 0.38 ms per 1280x720 frame on a slice of an A100, including data copies ([details](results/2026-12-28-reusing-gpu-memory.md)).

## The problem

A vehicle's cameras can produce more frames than its GPU can analyze. If every frame waits its turn, results arrive too late to be useful. This project asks which frames to process, which to skip, and what skipping costs.

## Planned design

1. **Estimate motion** in every frame with a CUDA block-matching kernel.
2. **Choose what to analyze.** Use each camera's newest frame, never leave a camera unchecked for too long, and give spare time to the most urgent camera.
3. **Detect objects** in the chosen frames with a pretrained PyTorch model.

| Part | State |
|---|---|
| Test images and block-matching tests | All pass, including the CUDA tests on an A100 |
| Block matching on the CPU (reference) | Working |
| Block matching in CUDA | Three versions working and timed; [comparing four pixels at a time](results/2026-12-28-four-pixels-at-a-time.md) made the kernel 4 times faster, and [reusing GPU memory](results/2026-12-28-reusing-gpu-memory.md) made the whole call another 1.7 times faster. Larger frames are [shrunk on the GPU first](results/2026-12-30-shrinking-frames.md) |
| Scheduling policies | Four policies compared in a [simulator](simulator/simulation.py) with made-up GPU times, and replayed on real drives with measured detection times. On one drive, giving urgent cameras more turns [showed new objects ahead after 22 ms instead of 113](results/2026-12-30-when-objects-are-seen.md) |
| Detection model | [Five pretrained models](detector/detectors.py) timed on an A100 slice; [RT-DETRv2-S was chosen](results/2026-12-29-choosing-a-detector.md) at about 12.6 ms per frame |
| Evaluation pipeline | [Many workers](pipeline/worker.py) share a job queue in PostgreSQL; [killing workers partway](results/2026-12-30-evaluation-pipeline.md) loses and repeats no results. Runs on one computer so far |
| Automatic checks | On every push, the scheduler must pass [five situations](checks/scenarios.py), such as a dead camera or a slow GPU. [GPU benchmark jobs](checks/check_benchmark.py) fail if they get slower |
| Live scheduler in C++ | [Camera threads](src/runtime/runtime.cpp) and a scheduler that runs in real time and [makes the same choices as the Python one](results/2026-12-30-live-scheduler.md). Those runs used a stand-in for the detector |
| The whole system on a GPU | Motion estimation, the scheduler and the [detector](src/torch/detector.cpp) run together in C++. On a slice of an A100 they [processed 96 frames per second from 7 recorded cameras](results/2026-12-30-live-gpu.md) with no late results |
| Motion as urgency | While the car stands still, cameras that see more motion get the spare time. On a GPU, a camera with moving objects [went from about 12 to 18 results per second](results/2026-12-30-motion-as-urgency.md) |
| Cameras over TCP | [Seven camera processes](runtime/camera.py) send JPEGs that are [received](src/net/net.cpp) and decoded during the run. [No picture was lost and no result was late](results/2026-12-30-cameras-over-tcp.md), even when one camera was killed. One computer and a stand-in for the detector so far. Running it with the GPU is built, but not measured yet |
| Shared memory | A [second way](src/net/shared_memory.cpp) to pass pictures between processes on one computer, not used by the live system. It is [faster than TCP for decoded pictures](results/2026-12-30-pictures-between-processes.md), but hardly matters for JPEGs |
| Motion while driving, reconnecting cameras | Planned |

## Build and test

Needs CMake 3.21 or newer and a C++17 compiler. The first build downloads GoogleTest.

```bash
cmake --preset cpu
cmake --build --preset cpu
ctest --preset cpu
```

The scheduling simulator needs Python 3.10 or newer:

```bash
python3 -m venv .venv && .venv/bin/pip install pytest -r simulator/requirements.txt
.venv/bin/pytest simulator
.venv/bin/python simulator/compare.py    # compares the scheduling policies on one trip
```

It can also replay real drives, using their frame times and detection times measured on a GPU. The datasets are not included. [nuScenes](https://www.nuscenes.org/nuscenes) (the mini split and the CAN bus expansion) has 6 cameras and turn signals. [Argoverse 2](https://www.argoverse.org/av2.html) (one log of the sensor dataset) has 7 cameras and about twice as many frames per second:

```bash
.venv/bin/python simulator/replay.py nuscenes path/to/v1.0-mini path/to/can_bus --scene scene-0061
.venv/bin/python simulator/replay.py argoverse path/to/log
.venv/bin/python simulator/replay.py argoverse path/to/log --silence ring_rear_right 5 7    # a camera fails for 2 s
```

The detector comparison needs PyTorch and a folder of driving images, which are not included:

```bash
.venv/bin/pip install -r detector/requirements.txt
.venv/bin/pytest detector --weights    # downloads the model weights
.venv/bin/python detector/benchmark.py path/to/images
```

To see which labeled objects each policy sees late, run the detector once on every picture of an Argoverse 2 log, then replay the policies on what it found:

```bash
.venv/bin/python detector/detect_log.py path/to/log boxes.csv
.venv/bin/python simulator/object_delay.py path/to/log boxes.csv
```

To compare the policies on many drives at once, use the evaluation pipeline. With Docker, this starts the database and 4 workers, and makes up drives so that no dataset is needed:

```bash
docker compose up --build --detach --scale worker=4    # returns when the workers are done
docker compose logs --follow report
docker compose down --volumes    # removes everything again
```

[pipeline/run.py](pipeline/run.py) shows how to run it without Docker.

To run the C++ scheduler in real time and compare it with the simulator (about 35 seconds):

```bash
cmake --preset cpu-release && cmake --build --preset cpu-release
.venv/bin/python runtime/live.py    # or add the folder of an Argoverse 2 log
```

With libjpeg installed, cameras can also run as separate processes that send their pictures over TCP:

```bash
.venv/bin/python runtime/live_tcp.py path/to/log --kill 5 8    # end camera 5 after 8 seconds
```

[scripts/adroit/live_gpu.sbatch](scripts/adroit/live_gpu.sbatch) shows how to run it on a GPU with the real detector, and [live_system.sbatch](scripts/adroit/live_system.sbatch) how to run that together with cameras over TCP.

To check the scheduler under faults, against fixed limits and a saved baseline:

```bash
.venv/bin/python checks/scenarios.py
.venv/bin/python checks/scenarios.py --slowdown 1.2    # a slower GPU, which must fail
```

The CUDA version needs an NVIDIA GPU and toolkit. [scripts/adroit/gpu_test.sbatch](scripts/adroit/gpu_test.sbatch) shows how to build and test it on a Slurm cluster, and [gpu_bench.sbatch](scripts/adroit/gpu_bench.sbatch) times it.

## Design notes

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

## License

[MIT](LICENSE)
