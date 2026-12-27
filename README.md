# multicam-frame-scheduler

A motion-aware CUDA scheduler for running real-time vision on many cameras with one GPU.

**Status: early development.** The CPU reference version of motion estimation works and is tested. A first CUDA version is written but has not run on a GPU yet, and there are no performance results.

## The problem

A vehicle's cameras can produce more frames than its GPU can analyze. If every frame waits its turn, results arrive too late to be useful. This project asks which frames to process, which to skip, and what skipping costs.

## Planned design

1. **Estimate motion** in every frame with a CUDA block-matching kernel.
2. **Choose what to analyze.** Use each camera's newest frame, never leave a camera unchecked for too long, and give spare time to the most urgent camera.
3. **Detect objects** in the chosen frames with a pretrained PyTorch model.

| Part | State |
|---|---|
| Test images and block-matching tests | CPU tests pass; CUDA tests have not run yet |
| Block matching on the CPU (reference) | Working |
| Block matching in CUDA | First version written; not yet run on a GPU |
| Scheduler, detection model, camera networking | Planned |

## Build and test

Needs CMake 3.21 or newer and a C++17 compiler. The first build downloads GoogleTest.

```bash
cmake --preset cpu
cmake --build --preset cpu
ctest --preset cpu
```

The CUDA version needs an NVIDIA GPU and toolkit. [scripts/adroit/gpu_test.sbatch](scripts/adroit/gpu_test.sbatch) shows how to build and test it on a Slurm cluster.

## Design notes

- [Why block matching instead of change detection](docs/decisions/0001-block-matching.md)
- [How threads agree on the best match](docs/decisions/0002-atomic-minimum.md)
- [How the scheduler chooses frames](docs/decisions/0003-scheduler-rules.md)

## License

[MIT](LICENSE)
