# Global memory against shared memory, 2026-12-27

**Copying pixels into shared memory first made the kernel only about 0.7% faster.** Both versions give the same motion vectors as the CPU reference.

- **Global:** every read goes to the GPU's main memory, through its caches.
- **Shared:** each thread block first copies the 2,465 pixels it needs into shared memory, then searches there.

The input is one 1280x720 frame pair of random noise, shifted 5 right and 3 down. Each round has 50 runs of each version, alternating between them.

| Median | Version | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| Kernel | Global | 1.104 ms | 1.104 ms | 1.103 ms |
| Kernel | Shared | 1.097 ms | 1.096 ms | 1.095 ms |
| Whole call | Global | 1.497 ms | 1.508 ms | 1.495 ms |
| Whole call | Shared | 1.488 ms | 1.496 ms | 1.489 ms |

## Where the time goes
Medians from round 3. The GPU is made to finish each step before the next one starts, so that each can be timed.

| Step | Global | Shared |
|---|---|---|
| Prepare on the CPU | 0.028 ms | 0.028 ms |
| Reserve GPU memory | 0.068 ms | 0.068 ms |
| Copy frames in | 0.192 ms | 0.191 ms |
| **Kernel** | **1.103 ms** | **1.095 ms** |
| Copy results out | 0.012 ms | 0.012 ms |
| Release GPU memory | 0.074 ms | 0.074 ms |
| Unpack on the CPU | 0.030 ms | 0.030 ms |

## Likely explanation, not yet confirmed
The global version requests each pixel about 213 times, but the caches probably serve most of those requests. Both versions do the same number of comparisons, so the number of instructions may be what limits them. Profiling is needed to confirm this.

## Limits
- One image size, one kind of image and one type of GPU.
- Compare versions only within a job. In an earlier job the same day, the global kernel took 1.030 ms, a bigger change than the difference between the two versions here.

## Setup
- **GPU:** a slice of an NVIDIA A100-PCIE-40GB with 42 SMs and 20,096 MiB
- **Software:** driver 620.70.10, CUDA 12.8.93, GCC 11.5.0, `-O3 -DNDEBUG`
- **Code:** commit 134d796. All 14 tests passed in the same job.
- **GPU clock before each round:** 1410, 1350 and 1380 MHz. Other jobs share the card and its 250 W power limit.
