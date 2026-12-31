# Results

- [The whole system for 10 minutes, 2026-12-30](2026-12-30-whole-system.md): 82,658 pictures over TCP to one GPU slice, none missing and no late results
- [Passing pictures between processes, 2026-12-30](2026-12-30-pictures-between-processes.md): shared memory beats TCP for decoded pictures, but hardly matters for JPEGs
- [Motion as urgency, 2026-12-30](2026-12-30-motion-as-urgency.md): a camera with moving objects went from about 12 to 18 results per second while the car stood still
- [The whole system live on a GPU, 2026-12-30](2026-12-30-live-gpu.md): 96 frames per second from seven recorded cameras, with no late results
- [Cameras over TCP, 2026-12-30](2026-12-30-cameras-over-tcp.md): all 2,234 pictures arrived whole, and in a second test killing one camera made no other late
- [Live scheduler, 2026-12-30](2026-12-30-live-scheduler.md): the C++ scheduler makes the same choices as the Python one
- [Evaluation pipeline, 2026-12-30](2026-12-30-evaluation-pipeline.md): four workers were 3.8 times faster than one, and killing two changed no results
- [Shrinking frames, 2026-12-30](2026-12-30-shrinking-frames.md): shrinking on the GPU cut the whole call from 1.17 to 0.48 ms
- [When objects are seen, 2026-12-30](2026-12-30-when-objects-are-seen.md): on one drive, new objects ahead were seen after 22 ms instead of 113, in simulated schedules
- [Choosing a detector, 2026-12-29](2026-12-29-choosing-a-detector.md): RT-DETRv2-S, the most accurate of five that met the time limits
- [Reusing GPU memory between frames, 2026-12-28](2026-12-28-reusing-gpu-memory.md): the whole call became 1.7 times faster, at 0.383 ms
- [What limits the kernels, 2026-12-28](2026-12-28-kernel-profile.md): the number of read instructions, not main memory
- [Comparing four pixels at a time, 2026-12-28](2026-12-28-four-pixels-at-a-time.md): the kernel became 4.0 times faster, and the whole call 2.2 times
- [Global memory against shared memory, 2026-12-27](2026-12-27-shared-memory.md): shared memory made the kernel only about 0.7% faster
- [First CUDA version, 2026-12-27](2026-12-27-first-cuda-version.md): 1.43 ms per 1280x720 frame on an A100 slice, including data copies

GPU results record the GPU model (and slice, if any), driver and CUDA versions, compiler settings, commit, image size, number of runs, median and 95th percentile, and whether data copies are included.
