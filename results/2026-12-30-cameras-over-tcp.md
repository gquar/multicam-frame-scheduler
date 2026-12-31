# Cameras over TCP, 2026-12-30

**Seven camera processes sent 2,234 JPEGs over TCP to the C++ scheduler in 16 seconds. All arrived whole, no result was late, and killing one camera didn't make any other late.**

Each camera is its own process and sends a recorded drive's pictures (about 2048x1550, 827 MB in all) at the times they were taken. One thread per camera receives and decodes them. The detector is a **stand-in that waits as long as real detections took**, and all processes run on the same computer.

| Urgent first | Front, results/s | Others, results/s | Front reaction, average | Longest gap | Late results |
|---|---|---|---|---|---|
| Simulated | 19.9 | 7.9 | 47 to 48 ms | 135 to 137 ms | 0 |
| **Live, over TCP** | 19.9 | 7.9 | 55 to 56 ms | 135 to 137 ms | 0 |

Ranges are over 3 full runs with different random detection times. The limit was 150 ms. All 3,246 choices were the ones the Python scheduler would have made.

## Where the extra 8 ms come from
| | Median | 99th percentile | Slowest |
|---|---|---|---|
| Capture time to decoded | 9.6 to 9.7 ms | 11.9 to 12.2 ms | 17.2 ms |
| The camera sent it late by | 4.5 to 4.7 ms | 5.0 ms | 6.2 ms |
| Decoding | 4.2 ms | 5.7 ms | 9.4 ms |

- **Decoding is a real cost.** It takes more time than everything else that the program does to a picture before the detector.
- **Sending late is not the network.** macOS wakes sleeping processes up to 5 ms late. A real camera wouldn't have this delay.
- **TCP itself adds little here,** because the pictures never leave the computer. A real network would add more.

## A camera that dies
In a 10-second run, one camera process was killed after about 5 seconds. The program reported which camera had stopped and why. The other six lost no pictures and had no late results.

The first version missed this. A camera killed between two pictures closes its connection just like one that has finished. Cameras now send an end message, so closing without one counts as a failure.

## Limits
- The detector is a stand-in, so decoding was not measured next to a busy GPU.
- One computer, so there is no real network and one shared clock. With several computers, their clocks would have to be matched before delays mean anything.
- A camera that dies can't reconnect.
- One drive, and one run with a killed camera.

## Setup
- **Computer:** Apple M4 Pro, 12 cores, 24 GB of memory
- **Build:** the `cpu-release` preset, libjpeg-turbo 3.1.4.1
- **Drive:** Argoverse 2 validation log 02678d04
- **Commands:** `python runtime/live_tcp.py LOG --seed 1`, and with seeds 2 and 3, then `--seconds 10 --kill 5 5`
