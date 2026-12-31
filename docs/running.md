# Running everything

Run all commands from the main folder. The [README](../README.md) covers the build and the tests that need neither a GPU nor a dataset.

## Simulator

The scheduling simulator needs Python 3.12 or newer:

```bash
python3 -m venv .venv && .venv/bin/pip install pytest -r simulator/requirements.txt
.venv/bin/pytest simulator
.venv/bin/python simulator/compare.py    # compares the scheduling policies on one trip
```

It can also replay real drives, using their frame times and detection times measured on a GPU. The datasets are not included. [nuScenes](https://www.nuscenes.org/nuscenes) (the mini split and the CAN bus expansion) has 6 cameras and turn signals. [Argoverse 2](https://www.argoverse.org/av2.html) (one log of the sensor dataset) has 7 cameras and about twice as many frames per second. For nuScenes, give the folders that directly contain `scene.json` and the `scene-0061_*.json` files:

```bash
.venv/bin/python simulator/replay.py nuscenes path/to/v1.0-mini path/to/can_bus --scene scene-0061
.venv/bin/python simulator/replay.py argoverse path/to/log
.venv/bin/python simulator/replay.py argoverse path/to/log --silence ring_rear_right 5 7    # a camera fails for 2 s
```

## Detector comparison

The detector comparison needs PyTorch and a folder of driving images, which are not included:

```bash
.venv/bin/pip install -r detector/requirements.txt
.venv/bin/pytest detector --weights    # downloads the model weights
.venv/bin/python detector/benchmark.py path/to/images
```

## When objects are seen

To see which labeled objects each policy sees late, run the detector once on every picture of an Argoverse 2 log, then replay the policies on what it found:

```bash
.venv/bin/python detector/detect_log.py path/to/log boxes.csv
.venv/bin/python simulator/object_delay.py path/to/log boxes.csv
```

## Evaluation pipeline

To compare the policies on many drives at once, use the evaluation pipeline. With Docker, this starts the database and 4 workers, and makes up drives so that no dataset is needed:

```bash
docker compose up --build --detach --scale worker=4    # returns when the workers are done
docker compose logs --follow report
docker compose down --volumes    # removes everything again
```

[pipeline/run.py](../pipeline/run.py) shows how to run it without Docker.

## Live scheduler

To run the C++ scheduler in real time and compare it with the simulator (about 35 seconds):

```bash
cmake --preset cpu-release && cmake --build --preset cpu-release
.venv/bin/python runtime/live.py    # or add the folder of an Argoverse 2 log
```

With libjpeg installed, cameras can also run as separate processes that send their pictures over TCP:

```bash
.venv/bin/python runtime/live_tcp.py path/to/log --kill 5 8    # end camera 5 after 8 seconds
```

[scripts/adroit/live_gpu.sbatch](../scripts/adroit/live_gpu.sbatch) shows how to run it on a GPU with the real detector, and [live_system.sbatch](../scripts/adroit/live_system.sbatch) how to run that together with cameras over TCP.

## Automatic checks

To check the scheduler under faults, against fixed limits and a saved baseline:

```bash
.venv/bin/python checks/scenarios.py
.venv/bin/python checks/scenarios.py --slowdown 1.2    # a slower GPU, which must fail
```

## Passing pictures between processes

This times TCP, Unix sockets and shared memory (about 45 seconds):

```bash
build/cpu-release/mfs_ipc_bench
```

## CUDA

The CUDA version needs an NVIDIA GPU and toolkit. [scripts/adroit/gpu_test.sbatch](../scripts/adroit/gpu_test.sbatch) shows how to build and test it on a Slurm cluster, and [gpu_bench.sbatch](../scripts/adroit/gpu_bench.sbatch) times it.
