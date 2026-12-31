# 13. Cameras over TCP

**Status:** working on one computer, together with the real detector on a GPU. [Measured](../../results/2026-12-30-whole-system.md).

## Problem
The live scheduler read its frames from memory. Real cameras are separate devices: they send compressed pictures, arrive on their own schedule, and can fail on their own.

## Decision
**One process per camera, one connection per camera.** On the other side, one thread per camera receives and decodes its pictures, so a slow or broken camera only holds up itself.

**A header of fixed size, then the picture.** TCP carries a stream of bytes, not messages: a picture arrives in many pieces, and one piece can hold the end of one picture and the start of the next. The header says how many bytes belong to the picture. The size is checked before memory is reserved for it.

**An explicit end.** A camera says when it is done. Closing the connection without that is a failure, because a crash also closes it.

**Silence is a failure too.** A camera that stays connected but sends nothing for 2 seconds is given up. The scheduler's limits don't wait for this: the other cameras are served all the time.

**The scheduler doesn't know where frames come from.** It asks a [feed](../../include/mfs/runtime.hpp) for each camera's next frame. The recording and TCP are two feeds, so the same scheduler and the same tests cover both.

## Alternatives
- **UDP:** a lost packet doesn't hold up the next picture, which suits live video. But a picture of 370 KB takes hundreds of packets, so losing one loses the picture or needs repair code. Worth comparing on a real, lossy network.
- **Shared memory:** faster on one computer, since nothing is copied through the system. It can't connect a camera on another device, and a crash can leave the memory half-written. [Compared later](0014-shared-memory.md).
- **One thread with an event loop for all cameras:** fewer threads, and better for hundreds of connections. With seven cameras that each need a core for decoding anyway, threads are simpler.
- **ROS 2 or gRPC:** would replace this code in a product. Both are large dependencies for one kind of message.

## Consequences
- Only connections from the same computer are accepted, because nothing is encrypted and nobody is asked who they are.
- If decoding were slower than the camera, old pictures would wait in the connection. Decoding takes about 4 ms on an Apple M4 Pro and 12 ms on the cluster, and a camera sends a picture every 50 ms.
- Next: reconnecting, and decoding on the GPU.
