# Shrinking frames before motion estimation, 2026-12-30

**Shrinking 2048x1550 frames to half size on the GPU cut the whole call from 1.17 to 0.48 ms, 2.4 times faster.** Shrinking them on the CPU first was slower than not shrinking at all.

- **Full size:** motion estimation on the original frame, without its last 14 rows, because it needs whole 16-pixel blocks.
- **CPU shrink:** averages each 2x2 square on the CPU, then copies the small frame to the GPU.
- **GPU shrink:** copies the original frame to the GPU, then averages it there.

Each round has 200 runs of each way, taking turns. The input is a pair of random-noise frames, shifted 10 right and 6 down.

| Whole call | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| Full size, median | 1.162 ms | 1.171 ms | 1.167 ms |
| CPU shrink, median | 3.801 ms | 3.803 ms | 3.801 ms |
| **GPU shrink, median** | **0.479 ms** | **0.482 ms** | **0.479 ms** |
| GPU shrink, 95th percentile | 0.484 ms | 0.508 ms | 0.484 ms |
| 1280x720 frame, not shrunk, median | 0.381 ms | 0.383 ms | 0.382 ms |

## Where the time goes
Medians from round 1. The GPU is made to finish each step before the next one starts, so that each can be timed.

| Step | Full size | CPU shrink | GPU shrink |
|---|---|---|---|
| Shrink | 0 | 3.469 ms | 0.022 ms |
| Copy the frame in | 0.220 ms | 0.079 ms | 0.212 ms |
| Matching kernel | 0.844 ms | 0.218 ms | 0.216 ms |
| Copy results out | 0.014 ms | 0.010 ms | 0.010 ms |
| Unpack on the CPU | 0.089 ms | 0.023 ms | 0.023 ms |

- **The matching kernel does a quarter of the work:** 3,072 blocks instead of 12,288. It took 3.9 times less time.
- **Shrinking on the CPU saves 0.13 ms of copying but costs 3.5 ms.** This is simple code on one thread. A faster version would have to finish in about 0.15 ms to match the GPU.
- **Copying the frame in is now about 44% of the call.**

## Limits
- The CPU and GPU give identical results in tests, but how well motions are found on real pictures at half size was not measured.
- One frame size, random noise, one type of GPU, and one camera at a time. Nothing else ran on the GPU slice.
- Frames were already grayscale. Converting color pictures is not included.

## Setup
- **GPU:** a slice of an NVIDIA A100-PCIE-40GB with 42 SMs and 20,096 MiB
- **Software:** driver 620.70.10, CUDA 12.8.93, `-O3 -DNDEBUG`
- **Code:** commit 4cf79eb. All 37 tests passed in the same job.
- **GPU clock before each round:** 1410 MHz. Other jobs share the card and its 250 W power limit.
