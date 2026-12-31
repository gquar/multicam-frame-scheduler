# 12. Using motion to decide what is urgent

**Status:** working on a GPU. [Measured](../../results/2026-12-30-motion-as-urgency.md).

## Problem
The GPU estimated motion for every frame, but nothing used the result. Rule 3 of the [scheduler](0003-scheduler-rules.md) ranks cameras by travel direction, then turn signal, then motion, without saying how to turn thousands of motion vectors into one number.

The obvious number is the share of the picture that moved. In a trial on one labeled drive, this is how often that ranked a camera with a moving vehicle, pedestrian or cyclist above one without, at the same moment. The front camera is left out, because it goes first anyway.

| The car is | Right order | Pairs |
|---|---|---|
| Driving | 53% | 193 |
| Braking | 11% | 663 |
| Standing still | 89% | 367 |

A coin flip gives 50%. While the car drives, everything seems to move, and scenery beside the car moves much farther between two frames than the search range of 32 pixels.

## Decision
- A camera is **still** if less than half of the blocks in its picture moved.
- If more than half of the cameras are still, the car is probably standing still. Then the share that moved is the camera's urgency.
- Otherwise motion counts as 0 for every camera, so they share spare time as before.

**Several cameras decide together.** A truck passing close by can fill one camera's picture with motion. That camera should then be more urgent, not be taken as proof that the car is driving.

**Motion counts from the next choice.** The GPU estimates motion at the start of a turn, for the frames that arrived during the last one. Waiting for it before choosing would leave the choice itself to a later moment.

**The limits don't change.** Motion only decides who gets spare time, so a wrong estimate can't make a camera miss its limit.

## Alternatives
- **Always use the share that moved:** gives time to the wrong cameras while driving, as the table shows.
- **Subtract the car's own movement:** fitting a smooth motion over the picture and counting what didn't fit was no better in the trial. It needs vectors that are right, and so a longer search range.
- **Use the car's speed:** more direct, but the live program doesn't receive vehicle data yet.
- **Notice objects that grow:** something that grows in the picture is coming closer, which matters more than movement alone. Worth adding once motion can be trusted while driving.

## Consequences
- Motion helps at junctions and in traffic, not while driving.
- The trial was one drive, and the car stood still for only 3 seconds of it. The limit of one half was not tuned.
- A camera that goes silent keeps its last value. It is one vote of several until the alarm is raised.
- Whether objects are seen sooner has not been shown. That needs more drives.
