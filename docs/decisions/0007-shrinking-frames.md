# 7. Shrinking frames before motion estimation

**Status:** implemented and [timed](../../results/2026-12-30-shrinking-frames.md): the whole call fell from 1.17 to 0.48 ms on 2048x1550 frames.

## Problem
Motion is estimated in every frame, including those the detector skips. Seven cameras send 140 frames per second. At 1.17 ms each, motion estimation would take 16% of the GPU's time, which the scheduler could spend on detection instead.

## Decision
Copy the original frame to the GPU, and replace each 2x2 square of pixels by its average before matching. That takes 0.48 ms per frame, or about 7% of the GPU's time.

- **Rounding:** averages are whole numbers, with halves rounded up. The CPU and CUDA versions use only integers, so they give identical results.
- **Leftover pixels:** what doesn't fill a 16-pixel block is dropped at the right and bottom. 2048x1550 becomes 1024x775, and then 1024x768.

## Alternatives
- **Shrink on the CPU:** less to copy, but the simple version took 3.5 ms.
- **Keep one pixel of every four:** even less work, but fine patterns can turn into false ones. Averaging already takes only 0.02 ms.
- **Estimate motion in fewer frames:** motions between frames would be longer, and could leave the search range.

## Consequences
- The search reaches twice as far in the original picture: about 32 pixels each way instead of 16.
- Motions are in steps of 2 original pixels, and small objects have less detail to match.
- Copying the frame to the GPU is now almost half of the call.
