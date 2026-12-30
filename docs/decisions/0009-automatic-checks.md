# 9. Automatic checks for speed and faults

**Status:** implemented. The scheduler checks run on every push, and the GPU speed check at the end of each benchmark job.

## Problem
Unit tests show that single parts work. They don't show that a change made the scheduler react later, or that it copes when a camera dies. Results measured once can also get worse without anyone noticing.

## Decision
**Scheduler:** simulate five situations: normal, uneven frames, a silent camera, one very slow frame, and a GPU that is twice as slow for a while. Each measure must pass two checks:

- **A fixed limit** says what is acceptable. For example, no camera may have a late result in normal use.
- **A saved baseline** catches a change of more than 5% for the worse that is still within the limits.

The simulation uses fixed random seeds, so the same code always gives the same numbers, and a failure is never just noise.

**GPU:** benchmark jobs compare the middle round's median with a baseline from the same type of GPU, and fail if it is more than 15% slower. Jobs have differed by about 7% with the same code, so a tighter limit would raise false alarms.

**Testing the checks:** problems are planted on purpose, and the checks must catch them: a GPU that is 20% slower, time saved for a dead camera, urgency that ignores the limits, old frames kept instead of new ones, and an alarm that never rings.

## Alternatives
- **Time the code on GitHub's machines:** they are shared and have no GPU, so times vary too much to compare.
- **Only fixed limits:** they would miss slow decline.
- **Only a baseline:** it would accept bad behavior if it was already there.

## Consequences
- An intended change in behavior needs a new baseline, which shows up in the review of that change.
- The checks cover the simulated scheduler, not a running system.
- GPU slowdowns below 15% are not caught.
- While the GPU is twice as slow without warning, cameras do go over their 150 ms limit, by up to about 60 ms. The check only requires that this stays under 300 ms and ends soon after.
