# First CUDA version, 2026-12-27

One 1280x720 frame pair of random noise, shifted 5 right and 3 down. Times cover the whole call. For CUDA that includes reserving GPU memory and copying data both ways.

| Version | Runs per round | Round 1 median | Round 2 median | Round 3 median | Highest p95 |
|---|---|---|---|---|---|
| CUDA, reading global memory | 50 | 1.422 ms | 1.426 ms | 1.428 ms | 1.439 ms |
| CPU reference, one core | 5 | 336.569 ms | 336.400 ms | 336.492 ms | 336.631 ms |

**This is not a fair CPU-versus-GPU comparison.** The CPU version is a simple single-threaded reference, built without options for this processor.

## Setup
- **GPU:** a slice of an NVIDIA A100-PCIE-40GB with 42 SMs and 20,096 MiB
- **CPU:** Intel Xeon Gold 6342
- **Software:** driver 620.70.10, CUDA 12.8.93, GCC 11.5.0, `-O3 -DNDEBUG`
- **Code:** commit cf2f12c. All 10 tests passed in the same job.
- **GPU clock before each round:** 1410, 1410 and 1395 MHz. Other jobs share the card and its 250 W power limit.
