# What limits the kernels, 2026-12-28

**The number of read instructions was the limit, not main memory.** Comparing four pixels at a time ran 4.2 times fewer instructions and took 4.1 times less time.

This is one launch of each kernel under Nsight Compute, on one 1280x720 frame pair of random noise, shifted 5 right and 3 down. Global, shared and packed are described in [the timing results](2026-12-28-four-pixels-at-a-time.md).

| | Global | Shared | Packed |
|---|---|---|---|
| Duration | 1.02 ms | 1.02 ms | 0.247 ms |
| Instructions run, counted per group of 32 threads | 168.4 million | 164.5 million | 40.3 million |
| Instructions per cycle, per SM | 2.81 | 2.76 | 2.79 |
| Load/store unit in use | 96.0% | 97.5% | 80.4% |
| Arithmetic unit in use | 82.5% | 80.8% | 79.3% |
| L1 cache hit rate | 99.6% | 60.2% | 60.3% |
| 32-byte pieces read from global memory | 85.2 million | 0.85 million | 0.85 million |
| Main memory (DRAM) speed used | 0.23% | 0.23% | 0.97% |

## What this shows
- **All three ran at nearly the same rate.** The packed kernel is faster because it has less to do.
- **Shared memory couldn't help much.** The cache already served 99.6% of the global version's reads.
- **Both slower kernels were waiting to issue reads.** About 40% of the time between instructions was spent on a full queue: the L1 cache's for the global version, and shared memory's for the shared version.
- **The lower hit rate of the shared and packed versions is not a problem.** They make about 100 times fewer global reads, so there are few left to miss.

## Limits
- One launch of each kernel. The profiler repeats a kernel many times to collect everything, so use [the benchmark](2026-12-28-four-pixels-at-a-time.md) for timings.
- Clock speeds were not locked, because a GPU slice does not allow it.

## Setup
- **GPU:** a slice of an NVIDIA A100-PCIE-40GB with 42 SMs and 20,096 MiB
- **Software:** CUDA 12.8.93, GCC 11.5.0, `-O3 -DNDEBUG`
- **Code:** the kernels from commit 9738e7f
- **Command:** `ncu --clock-control none --launch-count 3 --set full ./build/cuda/mfs_bench`
