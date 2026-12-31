# 3. Scheduler rules

**Status:** working in the simulator and [live on a GPU](../../results/2026-12-30-motion-as-urgency.md).

## Problem
Cameras produce more frames than the detection model can process. Which frame should run next?

## Decision
1. **Newest frame wins.** Drop a camera's older waiting frames.
2. **Limit the time between looks.** A camera close to its limit goes first.
3. **Spend spare time on the most urgent camera**, judged by travel direction, then turn signal, then [motion](0012-motion-as-urgency.md). If several are equally urgent, the one closest to its limit goes first.

Time is spare only if every other camera could still meet its limit after the urgent frame runs. The check adds up the turns of all the cameras, because each one can look safe alone while together they need too much time. When there is no spare time, only rules 1 and 2 apply.

The check leaves out a camera that has no frame and would be late even if one arrived now. Saving time can't help it. When its next frame arrives, it is the most overdue, so it goes first.

**Silent cameras:** an alert is raised when a camera has missed three frames in a row, plus half a frame for uneven timing. The scheduler can't replace the missing pictures, but the rest of the vehicle should know that it can't see in that direction.

**Limit:** 150 ms for every camera. It can be made shorter for a camera while its turn signal is on, but that is off by default.

The check assumes that every frame takes the typical time, and holds back one reserve in case a single frame is very slow.

The baseline for comparison is a simple queue that processes every frame in order.

## Evidence
Simulated schedules, using real frame times and measured detection times. The input is one 16-second Argoverse 2 log (validation log 02678d04): 7 cameras send 140 frames per second, and the GPU can process about 68, using detection and motion times measured at this picture size. Averages of 5 runs with different random detection times. No camera missed its limit.

| 150 ms limit | Newest first | Urgent first |
|---|---|---|
| Front: results per second | 9.7 | 19.9 |
| Front: reaction time, average and worst | 92, 169 ms | 47, 80 ms |
| Each other camera: results per second | 9.6 to 9.7 | 7.9 to 8.0 |
| Each other camera: reaction time, average and worst | 91 to 92, 167 to 169 ms | 97 to 108, 183 to 198 ms |

**Reaction time** is how long until something that appears at a random moment is in a finished result. It shows both what urgency gains and what the other cameras pay. The number of skipped frames doesn't: both policies skip about 1,150 of 2,234. Reaction times are from one run.

The tests below were run earlier, with times for 1280x720 pictures (about 75 frames per second), except where noted.

- **Ties:** when the first camera in the list won ties, front-left got 18.1 results per second and most others about 7, for no reason but its position.
- **150 ms:** tested on 6 logs with a made-up signal on one side for 5 seconds, 120 runs per limit. The longest time between results was 121 ms with a 125 ms limit, 148 ms with 150 and 188 ms with 200. The front camera kept 20 results per second with all three. With detection 20% slower, and planned for, it still did with 150 ms, but fell to 9 with 125.
- **150 ms, tested again at the larger picture size:** the same 120 runs per limit gave longest times of 122, 137 and 196 ms with limits of 125, 150 and 200 ms, and no misses. The front camera kept 20 results per second with 150 and 200, but fell to about 16.5 with 125.
- **If detection is much slower than planned, the limit is not kept:** at 50% slower, cameras missed it often.
- **No shorter limit while signaling:** on one log, 125 ms changed nothing, and 100 ms gave the left cameras about 1 more result per second but cut the front from 20.0 to 16.7. An earlier test with made-up detection times (usually 20 ms, rarely 80 ms) did need a shorter limit, because there was much less spare time.
- **Light load:** in nuScenes scene 0061, 6 cameras send 69 frames per second and the GPU nearly keeps up, so urgency gains little. The front camera's average reaction time fell from 71 to 66 ms. Results were late 45 times, against 28 for newest first. A faster GPU could have avoided 24 and 8 of these, all less than 10 ms late. The rest happened because the camera took no picture for longer than the limit.

- **Silent cameras:** before the check left them out, one silent camera stopped urgency for all the others. With the rear-right camera of the same log cut after 5 seconds, the front camera got 12.8 results per second instead of 20.0. The alert was raised 0.16 s after the cut. It raised no false alarms on the 10 nuScenes mini scenes, where cameras pause for up to 250 ms, or on 6 Argoverse 2 logs.

These measures don't show whether the urgent cameras were the right ones to favor. [Decision 6](0006-judging-by-real-objects.md) tests that with labeled objects.

## Alternatives
- **Always favor the front cameras:** the others may never run.
- **Give each camera a fixed share:** if the GPU slows down, the time between looks grows without anything noticing.
- **Plan every frame at a high percentile instead of keeping a reserve:** in simulation this still missed limits, because it ignored the slowest 1% of frames. Planning every frame at the slowest time left no spare time at all.
- **Add the urgency signals together with weights:** more flexible, but the weights would be guesses until there is driving data to tune them.

## Consequences
- The spare-time check needs an estimate of how long the GPU takes per frame. It now uses detection times measured at [1280x720](../../simulator/rtdetrv2_s_times.csv) and at [Argoverse's picture size](../../simulator/rtdetrv2_s_full_size_times.csv): the median as the usual time, and the slowest one for the reserve. They were measured without motion estimation running, so they must be checked again once both share a GPU. Two very slow frames close together can still make a camera miss its limit.
- Urgency only helps when the cameras send more frames than the GPU can process.
- Something visible only in a dropped frame is missed. The evaluation must measure missed objects as well as delay.
