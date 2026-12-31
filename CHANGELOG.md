# Changelog

## 0.1.0

The first release. It has been tested on macOS (Apple M4 Pro) and Linux, with CUDA on a slice of an NVIDIA A100.

### What works
- **Scheduler in C++:** takes the newest frame of each camera, aims for a result from every camera at least every 150 ms, and gives spare time to the most urgent one. While the car stands still, cameras that see more motion come first.
- **Motion estimation:** a CPU reference and three CUDA versions that return identical results.
- **Object detection from C++:** RT-DETRv2-S, compiled ahead of time and run without Python.
- **Cameras over TCP:** each camera is its own process. If one dies, the program reports it and the others continue.
- **Simulator in Python:** compares scheduling policies and replays nuScenes and Argoverse 2 drives.
- **Evaluation pipeline:** many workers share a job queue in PostgreSQL. If a worker dies, others take over its jobs.
- **Automatic checks:** five situations that the scheduler must handle, on every push.
- **Shared memory between processes:** built, tested and benchmarked, but not used by the live system.

### Known limits
- The live GPU results come from one 16-second drive, which is repeated for the 10-minute run.
- Cameras can't reconnect, and they have only been tested on the same computer as the GPU.
- Pictures are decoded on the CPU, which takes longer than detection.
- Motion is ignored while the car drives.
- Live runs have no turn signals, and only the simulator has the fast alarm for silent cameras. The C++ program reports a camera after 2 seconds of silence or when its connection closes.
- Shared memory has only been timed on macOS.
- The CUDA tests need a GPU, so they don't run on GitHub.

### Requirements
- CMake 3.21, a C++17 compiler and Python 3.12, or newer
- Optional: libjpeg for cameras over TCP, Docker or PostgreSQL for the pipeline, and an NVIDIA GPU with the CUDA toolkit for the GPU parts

The [README](README.md) has the measurements, and [Running everything](docs/running.md) has the commands.
