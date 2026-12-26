# 3. Scheduler rules

**Status:** structure accepted, not yet implemented. Time limits and weights are undecided.

## Problem
Cameras produce more frames than the detection model can process. Which frame should run next?

## Decision
1. **Newest frame wins.** Drop a camera's older waiting frames.
2. **Limit the time between looks.** A camera close to its limit goes first.
3. **Spend spare time on the most urgent camera**, judged by travel direction, turn signals and motion.

The baseline for comparison is a simple queue that processes every frame in order.

## Alternatives
- **Always favor the front cameras:** the others may never run.
- **Give each camera a fixed share:** if the GPU slows down, the time between looks grows without anything noticing.

## Consequences
Something visible only in a dropped frame is missed. The evaluation must measure missed objects as well as delay.
