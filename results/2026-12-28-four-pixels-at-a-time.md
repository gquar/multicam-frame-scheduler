# Comparing four pixels at a time, 2026-12-28

**Comparing four pixels per instruction made the kernel 4.0 times faster and the whole call 2.2 times faster.** All three versions give the same motion vectors as the CPU reference.

- **Global:** reads each pixel from the GPU's main memory, through its caches.
- **Shared:** searches a copy in shared memory, one pixel at a time.
- **Packed:** searches a copy in shared memory, four pixels at a time.

The input is one 1280x720 frame pair of random noise, shifted 5 right and 3 down. Each round has 50 runs of each version, alternating between them.

| Median | Version | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| Kernel | Global | 1.031 ms | 1.030 ms | 1.030 ms |
| Kernel | Shared | 1.025 ms | 1.024 ms | 1.024 ms |
| Kernel | Packed | 0.255 ms | 0.255 ms | 0.255 ms |
| Whole call | Global | 1.425 ms | 1.428 ms | 1.429 ms |
| Whole call | Shared | 1.419 ms | 1.421 ms | 1.422 ms |
| Whole call | Packed | 0.652 ms | 0.651 ms | 0.650 ms |

## Where the time goes
Medians from round 3. The GPU is made to finish each step before the next one starts, so that each can be timed.

| Step | Global | Shared | Packed |
|---|---|---|---|
| Prepare on the CPU | 0.028 ms | 0.028 ms | 0.028 ms |
| Reserve GPU memory | 0.068 ms | 0.068 ms | 0.068 ms |
| Copy frames in | 0.191 ms | 0.191 ms | 0.192 ms |
| **Kernel** | **1.030 ms** | **1.024 ms** | **0.255 ms** |
| Copy results out | 0.012 ms | 0.012 ms | 0.011 ms |
| Release GPU memory | 0.073 ms | 0.073 ms | 0.073 ms |
| Unpack on the CPU | 0.029 ms | 0.029 ms | 0.029 ms |

The other steps now take longer than the kernel. Reusing GPU memory, and keeping the previous frame on the GPU, should reduce them.

## Likely explanation, not yet confirmed
Changing where pixels are read from [made little difference](2026-12-27-shared-memory.md), while doing a quarter of the comparison steps made the kernel four times faster. This suggests that the work per comparison was the limit, not main memory. Profiling is needed to confirm it.

## Limits
- One image size, one kind of image and one type of GPU.
- This compares GPU versions with each other. It is not a CPU-versus-GPU comparison.

## Setup
- **GPU:** a slice of an NVIDIA A100-PCIE-40GB with 42 SMs and 20,096 MiB
- **Software:** driver 620.70.10, CUDA 12.8.93, GCC 11.5.0, `-O3 -DNDEBUG`
- **Code:** the kernels and benchmark from commit 9738e7f. All 17 tests passed in the same job.
- **GPU clock before each round:** 1410 MHz. Other jobs share the card and its 250 W power limit.
