# Motion as urgency, live on a GPU, 2026-12-30

**While the car stood still, the front-left camera, which had moving objects in view, got 18.0 to 18.6 results per second instead of 12.3 to 12.7. No result was late in any of the nine 16-second runs.**

Each policy ran three times over the whole recorded drive, with real motion estimation and the real detector. "With motion" adds [the rule](../docs/decisions/0012-motion-as-urgency.md) that motion counts while more than half of the cameras are still. It first counted 13.14 to 13.15 seconds in, as the car stopped, and then in 88 to 89% of the choices.

Results per second in that time, lowest and highest of three runs:

| Camera | Newest first | Urgent first | Urgent first, with motion |
|---|---|---|---|
| Front | 13.4 to 13.8 | 19.7 to 20.1 | 20.0 to 20.1 |
| **Front left** | 13.4 to 14.1 | 12.3 to 12.7 | **18.0 to 18.6** |
| Front right | 13.4 to 13.8 | 12.3 to 12.7 | 8.8 to 9.5 |
| Side left | 13.4 to 13.8 | 12.3 to 12.7 | 11.2 to 11.6 |
| Side right | 13.4 to 13.8 | 12.3 to 12.7 | 9.5 to 9.9 |
| Rear left | 13.4 to 14.1 | 12.3 | 10.6 to 10.9 |
| Rear right | 13.4 to 13.8 | 12.3 to 12.7 | 14.4 to 15.9 |

- **The time comes from cameras with less motion.** Front right and side right pay the most.
- **The longest gap grows** from 88 to 137 ms, because cameras with little motion wait longer. The limit is 150 ms.

## The whole drive
| | Newest first | Urgent first | Urgent first, with motion |
|---|---|---|---|
| Frames processed | 94 to 97 per second | 94 to 95 | 94 |
| Front reaction, average | 71.6 to 74.1 ms | 40.7 to 41.2 ms | 41.1 to 41.9 ms |
| Longest gap | 77.3 ms | 88.2 ms | 136.9 ms |
| Late results | 0 | 0 | 0 |

- **Times on the GPU:** detection took a median of 9.40 to 9.43 ms, with a 99th percentile of at most 10.17 and a slowest of 12.48.
- **Same choices as Python:** all 13,620, and the same urgency from motion in every turn.
- **Same boxes as Python:** counting both sides, 476 of 335,556 boxes had no partner (0.14%).

## Limits
- One drive, and the car stands still for only its last 3 seconds.
- More results from a camera with moving objects is not yet proof that objects are seen sooner. This drive has too few of them to tell.
- While the car drives, motion is ignored.
- Pictures were decoded beforehand and kept in memory.
- The plan for spare time still uses the slower detection times measured from Python.

## Setup
The same as for [the first live runs](2026-12-30-live-gpu.md): a 20 GB slice of an NVIDIA A100-PCIE-40GB, the `cuda-torch` preset, and Argoverse 2 validation log 02678d04. Command: `sbatch scripts/adroit/live_gpu.sbatch LOG`.
