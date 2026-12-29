# 4. Reusing GPU memory between frames

**Status:** implemented and [timed](../../results/2026-12-28-reusing-gpu-memory.md): the whole call fell from 0.646 to 0.383 ms.

## Problem
Each call to `match_blocks_cuda` reserves GPU memory, copies in two frames, and frees the memory again. In an [earlier measurement](../../results/2026-12-28-four-pixels-at-a-time.md), the steps around the kernel took longer than the kernel itself. A camera's previous frame was also copied to the GPU twice: once as the current frame, then again as the previous one.

## Decision
`CudaMotionEstimator` is an object that owns the GPU memory for one camera. It reserves memory once and copies in only the new frame. After each match, the two frame buffers swap roles by exchanging pointers.

- **Failures:** the buffers swap only after everything has succeeded. If a step fails, the next frame is compared with the last good one.
- **Cleanup:** each GPU array is freed by its owner's destructor, so memory is not leaked when an exception is thrown.
- **Ownership:** an estimator can be moved but not copied, so two objects never free the same memory.

The one-call functions stay, and share the same code. They are simpler to use for a single pair of frames.

## Alternatives
- **One object that shares buffers between cameras:** saves little memory. Two 1280x720 frames are about 1.8 MB per camera, so 8 cameras need about 15 MB. It would also tie the cameras together.
- **A general memory pool:** useful for buffers of many sizes, but every buffer here has a fixed size.

## Consequences
- Each camera needs its own estimator, used from one thread at a time.
- If a frame is skipped before motion estimation, the next motion covers a longer time. The planned pipeline avoids this by estimating motion in every frame.
