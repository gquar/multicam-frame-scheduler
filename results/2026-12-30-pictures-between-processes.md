# Passing pictures between processes, 2026-12-30

**Shared memory passes a decoded picture to another process in 0.2 to 0.6 ms, against 1.6 to 2.3 ms over TCP. For a JPEG it saves only about 0.05 to 0.12 ms, while decoding that JPEG takes 4.2 ms. So the cameras stay on TCP.**

Two processes on one computer: one sends a picture every few milliseconds, the other receives it and reads every byte.

- **Ready:** the receiver can use the whole picture.
- **Read:** it has also looked at every byte.
- **CPU:** processor time of both processes together, per picture.

All values are in microseconds. Each is the range of the medians (for CPU, the averages) of 3 rounds with 300 pictures each.

## A JPEG, 370 KB
| | Ready | Read | CPU |
|---|---|---|---|
| TCP | 106 to 213 | 125 to 250 | 154 to 331 |
| Unix socket | 260 to 559 | 281 to 597 | 322 to 706 |
| Shared memory | 59 to 88 | 78 to 126 | 68 to 140 |
| Shared memory, created in place | 54 to 61 | 76 to 99 | 65 to 142 |

## A decoded picture, 9.5 MB
| | Ready | Read | CPU |
|---|---|---|---|
| TCP | 1,590 to 2,332 | 2,019 to 2,990 | 2,447 to 3,185 |
| Unix socket | 6,103 to 6,340 | 6,558 to 6,782 | 6,956 to 7,233 |
| Shared memory | 220 to 628 | 694 to 1,767 | 936 to 1,734 |
| Shared memory, created in place | 62 to 72 | 1,019 to 1,108 | 1,448 to 1,824 |

"Created in place" is for a sender that can write its picture straight into the shared memory, as a decoder could. Its times start when the picture is finished, so they leave out creating it. Its CPU time includes a copy that stands for creating it.

## What this shows
- **Fewer copies.** TCP copies every byte into the system and out again. Shared memory needs one copy, or none if the picture is created in place.
- **Created in place, "ready" hardly depends on the size:** about 0.06 ms for both, because only a small message is sent.
- **Looking at the picture still costs time.** For large pictures, "read" takes about 1 ms even without a copy.
- **The slowest pictures vary a lot.** For decoded pictures, the 99th percentile of "read" was 1.7 to 2.1 ms created in place, 2.6 to 5.8 ms with shared memory and 2.4 to 4.8 ms over TCP. So shared memory with a copy did not improve the slowest cases.
- **Unix sockets were the slowest here.** Small default buffers on macOS are a likely reason, but this was not checked.

## A second run
The same benchmark ran again on 2026-12-31 on the same computer. For decoded pictures, the medians until "ready" were 440 to 823 microseconds with shared memory and 1,915 to 2,428 over TCP. Shared memory was slower than in most rounds above but still well ahead, so the conclusion is the same. The exact times are not stable.

## Limits
- One computer with macOS. Linux may differ, especially for Unix sockets.
- One sender at a time, with no decoding or detection running beside it.
- Rounds 2 and 3 were mostly slower than round 1, by up to about 2.9 times. The cause is unknown, so small differences mean nothing.
- Default socket settings, not tuned.

## Setup
- **Computer:** Apple M4 Pro, 12 cores, 24 GB of memory
- **Build:** the `cpu-release` preset
- **Pictures:** made-up bytes, 370,000 or 2048 x 1550 x 3 of them, with a pause of 4 ms before each. The first 20 of each run are not counted
- **Command:** `build/cpu-release/mfs_ipc_bench`, about 45 seconds
