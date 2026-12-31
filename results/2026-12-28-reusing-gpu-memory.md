# Reusing GPU memory between frames, 2026-12-28

**Keeping memory and the previous frame on the GPU cut the whole call from 0.646 to 0.383 ms, 1.7 times faster.** The kernel is unchanged; only the work around it shrank.

- **Packed:** `match_blocks_cuda` with the four-pixel kernel. Every call reserves memory, copies in two frames and frees the memory.
- **Reused:** `CudaMotionEstimator` with the same kernel. Memory is reserved once, and each call copies in one frame.

The input is one 1280x720 frame pair of random noise, shifted 5 right and 3 down. Each round has 50 runs of each version, alternating between them. The reused version matches the pair in both directions, since each frame becomes the next one's previous frame.

| Whole call | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| Packed, median | 0.646 ms | 0.643 ms | 0.648 ms |
| Reused, median | 0.383 ms | 0.382 ms | 0.383 ms |
| Reused, 95th percentile | 0.387 ms | 0.386 ms | 0.386 ms |

## Where the time goes
Medians from round 1. The GPU is made to finish each step before the next one starts, so that each can be timed.

| Step | Packed | Reused |
|---|---|---|
| Prepare on the CPU | 0.028 ms | 0 |
| Reserve GPU memory | 0.068 ms | 0 |
| Copy frames in | 0.192 ms | 0.092 ms |
| **Kernel** | **0.258 ms** | **0.257 ms** |
| Copy results out | 0.012 ms | 0.011 ms |
| Release GPU memory | 0.070 ms | 0 |
| Unpack on the CPU | 0.028 ms | 0.027 ms |

The kernel is now about two thirds of the call.

## Limits
- Setting up each camera's estimator, and its first frame, are not included. Both happen once.
- One image size, one kind of image, one type of GPU, and one camera at a time.

## Setup
- **GPU:** a slice of an NVIDIA A100-PCIE-40GB with 42 SMs and 20,096 MiB
- **Software:** driver 620.70.10, CUDA 12.8.93, `-O3 -DNDEBUG`
- **Code:** commit adfa68b. All 29 tests passed in the same job.
- **GPU clock before each round:** 1410 MHz. Other jobs share the card and its 250 W power limit.
