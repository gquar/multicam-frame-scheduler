# Results

- [Reusing GPU memory between frames, 2026-12-28](2026-12-28-reusing-gpu-memory.md): the whole call became 1.7 times faster, at 0.383 ms
- [What limits the kernels, 2026-12-28](2026-12-28-kernel-profile.md): the number of read instructions, not main memory
- [Comparing four pixels at a time, 2026-12-28](2026-12-28-four-pixels-at-a-time.md): the kernel became 4.0 times faster, and the whole call 2.2 times
- [Global memory against shared memory, 2026-12-27](2026-12-27-shared-memory.md): shared memory made the kernel only about 0.7% faster
- [First CUDA version, 2026-12-27](2026-12-27-first-cuda-version.md): 1.43 ms per 1280x720 frame on an A100 slice, including data copies

Each result will record the GPU model (and slice, if any), driver and CUDA versions, compiler settings, commit, image size, number of runs, median and 95th percentile, and whether data copies are included.
