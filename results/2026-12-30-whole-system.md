# The whole system for 10 minutes, 2026-12-30

**Seven camera processes sent 82,658 JPEGs over TCP to one GPU slice for about 10 minutes. None went missing, no result was late, and detection didn't get slower.**

This joins everything that was measured separately before: cameras as their own processes, TCP, decoding, motion estimation on the GPU, the C++ scheduler and the real detector. The cameras repeat one 16-second drive, with pictures of about 2048x1550. The policy is "urgent first, with motion", and the limit is 150 ms.

| | Front, results/s | Others, results/s | Front reaction, average | Longest gap | Late results |
|---|---|---|---|---|---|
| Simulated | 19.9 | 12.9 | 41.0 ms | 135.7 ms | 0 |
| **Live, 592 seconds** | 19.9 | 12.9 | 52.7 ms | 136.4 ms | 0 |

The simulator was given the detection times of the live run, but not the time for sending and decoding.

## Where the time goes
| | Median | 99th percentile | Slowest |
|---|---|---|---|
| Capture time to decoded | 12.7 ms | 15.2 ms | 16.4 ms |
| Of which decoding and making it gray | 12.4 ms | 14.9 ms | 16.0 ms |
| Motion for all new frames | 0.6 ms | 1.2 ms | 1.8 ms |
| Detection | 9.5 ms | 9.8 ms | 11.9 ms |

- **Decoding explains the slower reaction.** It accounts for almost all of the 11.7 ms between simulated and live. It runs on the CPU, in one thread per camera.
- **Decoding beside it doesn't slow the GPU work.** Detection took 9.4 ms in [earlier runs](2026-12-30-motion-as-urgency.md) with pictures that were already decoded.

## Does it stay steady?
| Minute | Detection, 99th percentile | Longest gap | Memory |
|---|---|---|---|
| 1 | 9.79 ms | 135.8 ms | 1,371 MB |
| 5 | 9.90 ms | 136.4 ms | 1,397 MB |
| 9 | 9.59 ms | 134.9 ms | 1,423 MB |

**Memory grew by about 6.5 MB per minute.** The program keeps a record of every choice and every box until it ends, so that they can be checked. By the size of those records, they should need about 5.6 MB per minute, so they explain most of the growth. To run for days, it would have to write them out along the way. At most 11 pictures were kept at once.

## A camera that dies
In a second run of 16 seconds, one camera process was killed after 8. The program reported which one. The other six lost no pictures and had no late results.

## Checked against Python
- **Choices:** all 57,646 in the long run and 1,570 in the short one were the same, and so was the urgency from motion.
- **Boxes:** counting both sides, 2,333 of 1,458,918 had no partner (0.16%), and 64 of 38,883 in the short run. The [rounding of the compiled model](2026-12-30-live-gpu.md) causes such differences.

## A second run
The same job ran again on 2027-01-01 on the same type of GPU slice. All 62 tests passed first.

| 592 seconds | First run | Second run |
|---|---|---|
| Pictures received, missing | 82,658, 0 | 82,658, 0 |
| Late results | 0 | 0 |
| Results per second, front and others | 19.9 and 12.9 | 19.9 and 12.1 |
| Front reaction, average | 52.7 ms | 53.5 ms |
| Longest gap | 136.4 ms | 131.2 ms |
| Detection, median and 99th percentile | 9.5 and 9.8 ms | 10.0 and 10.1 ms |
| Choices different in Python | 0 of 57,646 | 0 of 54,843 |
| Boxes without a partner | 2,333 of 1,458,918 | 2,239 of 1,406,143 |

- **Detection was about 5% slower,** so the other cameras got fewer results. The cause was not looked into. Within each run it stayed steady.
- **Memory grew by about the same amount:** from 1,368 to 1,421 MB.
- **The killed camera** was reported again, and the other six had no late results.

## Limits
- One drive, repeated 37 times, so this tests endurance and not variety.
- Two long runs, and two short ones with a killed camera.
- The cameras and the GPU were on one computer, so there was no real network.
- A camera that dies can't reconnect.
- Linux here is not a real-time system, so nothing guarantees the slowest case.

## Setup
- **GPU:** a 20 GB slice of an NVIDIA A100-PCIE-40GB
- **CPU:** 12 cores requested
- **Drive:** Argoverse 2 validation log 02678d04
- **Build:** the `cuda-torch` preset, CUDA toolkit 12.8. The job runs all tests first and stops if one fails
- **Command:** `sbatch scripts/adroit/live_system.sbatch LOG`
