# 14. Shared memory between processes

**Status:** built and tested, not used by the live system. [Measured](../../results/2026-12-30-pictures-between-processes.md).

## Problem
[Cameras send JPEGs over TCP](0013-cameras-over-tcp.md), which copies every picture into the system and out again. Between two processes on one computer, shared memory avoids that. Is it worth using?

## Decision
**The cameras stay on TCP.** For a JPEG, shared memory saves about 0.1 ms, next to 4.2 ms for decoding it. TCP also works when the camera is another device.

**Shared memory is for decoded pictures between processes on one computer.** They are about 25 times larger, and the median time until the receiver has read one fell by 0.6 to 1.3 ms. The live system decodes and detects in one process, so nothing needs it today. It would if decoding moved to its own process, for example so that a damaged picture can't crash the scheduler.

**The memory holds pictures and a socket holds the conversation.** The memory is split into slots. Small socket messages say "slot 2 is ready" and "slot 2 is free again". The socket does three jobs that shared memory can't do alone:
- It wakes the receiver, which would otherwise have to keep checking.
- It makes sure that a slot is read only after it was written.
- It closes when a process dies, so a crash is noticed.

**A slot belongs to one side at a time.** A sender that crashes while writing leaves a half-written slot, but the receiver never hears about that slot, so it never reads it.

**The receiver checks every message.** A slot that doesn't exist, is still in use or is too small for the picture ends the connection. Reading past the memory would crash the receiver.

## Alternatives
- **A lock or semaphore inside the shared memory:** no system call when nobody waits. But a process that dies while holding it can block the other one forever.
- **A ring buffer with atomic counters:** the fastest for many small messages. With about 140 large pictures per second, the messages are not what costs time.
- **Unix sockets:** also only work on one computer, and were slower than TCP on macOS.

## Consequences
- The sender must be trusted. It could still change a picture while it is being read.
- If the receiver keeps all slots, the sender waits. A live camera should drop its oldest picture instead.
- Next, if it is needed: a feed that reads from shared memory, and the same measurements on Linux.
