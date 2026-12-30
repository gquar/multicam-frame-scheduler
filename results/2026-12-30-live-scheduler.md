# The scheduler running live, 2026-12-30

**The C++ scheduler ran a real drive in real time and matched the simulator: the same results per second, and no late results. All 6,496 choices it made were the ones the Python scheduler would have made.**

Seven camera threads deliver frames at the times of a recorded drive, 140 per second. One thread picks the next frame and runs the detector, which here is a **stand-in that waits as long as real detections took**. The simulator was given the same detection times in the same order.

| Policy | | Front, results/s | Others, results/s | Front reaction, average | Longest gap | Late results |
|---|---|---|---|---|---|---|
| Newest first | Simulated | 9.7 | 9.6 | 91 to 92 ms | 106 to 107 ms | 0 |
| | **Live** | 9.7 | 9.6 | 95 to 97 ms | 106 to 107 ms | 0 |
| Urgent first | Simulated | 19.9 | 7.9 | 47 to 48 ms | 135 to 137 ms | 0 |
| | **Live** | 19.9 | 7.9 | 52 ms | 136 to 137 ms | 0 |

Ranges are over 3 runs of 16 seconds with different random detection times. The limit was 150 ms.

- **Handing over the next frame takes almost no time.** From the moment the detector was free and a frame was waiting, the next one started within 3 microseconds in 99% of cases. The slowest took 137.
- **The live reaction is about 4 to 5 ms slower.** Frames reached the scheduler about 5 ms late, because macOS wakes sleeping threads late. Real cameras would deliver frames themselves.

## Limits
- The detector is a stand-in. No pictures are processed, and no GPU is used.
- One drive on one computer that was otherwise idle.
- macOS is not a real-time system, so nothing guarantees the slowest case.

## Setup
- **Computer:** Apple M4 Pro, 12 cores, 24 GB of memory
- **Build:** the `cpu-release` preset, Apple clang 21.0.0
- **Drive:** Argoverse 2 validation log 02678d04
- **Command:** `python runtime/live.py LOG --seed 1`, and with seeds 2 and 3
