# 10. Running the scheduler live in C++

**Status:** working, first [measured](../../results/2026-12-30-live-scheduler.md) with a stand-in for the detector, and now [with the real one](../../results/2026-12-30-whole-system.md).

## Problem
The scheduler existed only in a Python simulator, where nothing happens at the same time. A vehicle needs one that runs while cameras deliver frames, and it must still follow the rules that were tested.

## Decision
**Threads:** each camera has a thread that delivers its frames. One more thread picks the next frame and runs the detector. One lock protects everything they share, and it is not held while the detector runs, so cameras never wait for the GPU.

**Waiting:** threads sleep on condition variables instead of checking again and again.

**Same rules in both languages:** the checks go both ways.

- Python writes 1,500 random situations, many of them with ties, and what it chooses in each. The C++ tests must choose the same.
- The live program logs each choice with everything it was based on, and Python checks them all.

**Stopping:** when the detector fails, the camera threads are woken and joined before the error is passed on, so none is left running.

**Data races:** the tests also run with ThreadSanitizer, which reports threads that use the same data without a lock.

## Alternatives
- **Use the C++ scheduler in the simulator too:** only one version to maintain, but it needs a binding between the languages. Comparing two independent versions also finds mistakes in either one.
- **Queues without locks:** faster, but much harder to get right. Handing over a frame already takes only microseconds, against 14 ms for a detection.
- **Compare only the final results of a live run:** thread timing changes from run to run, so these never match exactly. The choices can be compared exactly, because each is logged with its situation.

## Consequences
- A change to the rules must be made twice, and the tests fail until both agree.
- The alarm for silent cameras and changing turn signals exist only in Python so far.
- The detector is passed in as a function, so [the real one](0011-detector-in-cpp.md) could replace the stand-in without changing the scheduler.
