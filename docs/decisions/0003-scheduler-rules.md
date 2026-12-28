# 3. Scheduler rules

**Status:** accepted and implemented in the simulator, not yet connected to a GPU. Time limits are undecided.

## Problem
Cameras produce more frames than the detection model can process. Which frame should run next?

## Decision
1. **Newest frame wins.** Drop a camera's older waiting frames.
2. **Limit the time between looks.** A camera close to its limit goes first.
3. **Spend spare time on the most urgent camera**, judged by travel direction, then turn signal, then motion.

Time is spare only if every other camera could still meet its limit after the urgent frame runs. The check adds up the turns of all the cameras, because each one can look safe alone while together they need too much time. When there is no spare time, only rules 1 and 2 apply.

The check assumes that every frame takes the typical time, and holds back one reserve in case a single frame is very slow.

The baseline for comparison is a simple queue that processes every frame in order.

## Alternatives
- **Always favor the front cameras:** the others may never run.
- **Give each camera a fixed share:** if the GPU slows down, the time between looks grows without anything noticing.
- **Plan every frame at a high percentile instead of keeping a reserve:** in simulation this still missed limits, because it ignored the slowest 1% of frames. Planning every frame at the slowest time left no spare time at all.
- **Add the urgency signals together with weights:** more flexible, but the weights would be guesses until there is driving data to tune them.

## Consequences
- The spare-time check needs an estimate of how long the GPU takes per frame. The simulator uses made-up times, so the typical time and the reserve must be set again from real measurements. Two very slow frames close together can still make a camera miss its limit.
- Something visible only in a dropped frame is missed. The evaluation must measure missed objects as well as delay.
