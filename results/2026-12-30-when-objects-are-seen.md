# When each policy first sees real objects, 2026-12-30

**On one real drive, "urgent first" saw new objects ahead after 22 ms on average, against 113 ms for "newest first". Outside the front view, there were too few objects to say which policy is better.**

The detector ran on every picture of the drive on a GPU. The schedules are simulated: each policy sees only the boxes from the pictures it had time to process. What counts as an object, and as seen, is in [decision 6](../docs/decisions/0006-judging-by-real-objects.md).

25 labeled objects came into view, and 18 of them appeared after the recording started. The table shows how long after its first detectable picture each of those 18 was in a finished result, in milliseconds, over 20 runs with different random detection times.

| New objects, by the camera that could see them first | Policy | Average | Median | Worst |
|---|---|---|---|---|
| Front (12) | Newest first | 113 | 96 | 534 |
| | **Urgent first** | **22** | **21** | **31** |
| Any other (6) | Newest first | 227 | 47 | 917 |
| | Urgent first | 174 | 33 | 843 |

- **Ahead:** all 12 objects were seen sooner on average. For the 7 pedestrians, the average fell from 137 to 21 ms.
- **Elsewhere:** one car dominates the averages. The detector finds it in only 4 pictures, and both policies usually skip the early ones, so it took more than 800 ms with either. Of the other five, three were seen sooner and two later (32 to 63 ms, and 28 to 45 ms).
- **Neither policy missed an object completely.**

## The cost of urgency
The cameras send 140 frames per second and the GPU can process about 68. The front camera went from 9.7 to 19.9 results per second, and each of the others from about 9.7 to 7.9. No camera went over its 150 ms limit: the longest time between results was 139 ms.

## Larger pictures
These pictures have about 3.4 times as many pixels as the 1280x720 ones used to [choose the detector](2026-12-29-choosing-a-detector.md), but detection took only about 10% longer:

| Pictures | Median | 99th percentile | Slowest |
|---|---|---|---|
| 1280x720 (slower round) | 12.63 ms | 12.77 ms | 13.96 ms |
| About 2048x1550 | 13.82 ms | 14.15 ms | 16.96 ms |

The model shrinks every picture to 640x640, so its own work stays the same. Copying and shrinking the picture are the steps that should grow. They were not timed separately.

## How much the answer depends on the overlap rule
Average first seen in milliseconds, newest first and then urgent first:

| Overlap needed | Front | Any other |
|---|---|---|
| 20% | 278, 22 | 57, 98 |
| **30% (used)** | **113, 22** | **227, 174** |
| 40% | 199, 21 | 118, 49 |

The result for urgent first ahead barely changes. The other averages move a lot, because a few objects that are hard to detect decide them. At 40%, 2 of the 25 objects are never found, which leaves 4 new ones outside the front view.

## Limits
- One 16-second drive with 18 new objects. This tests the method and is not a general claim.
- The schedule is simulated. Detection and motion estimation were timed separately, and could slow each other down when they share a GPU.
- Small changes in timing matter outside the front view. In an earlier trial with detection about 1 ms faster, "newest first" averaged 51 ms there, because it happened to catch the hard car early.
- An object counts from the first picture the detector finds it in, so the model's own delay is not included.

## Setup
- **Drive:** Argoverse 2 validation log 02678d04, 2,234 pictures from 7 cameras
- **Detector:** RT-DETRv2-S, one picture at a time, full precision, after 20 warm-up runs. Times cover one picture from CPU memory to boxes in CPU memory, without reading the file.
- **Motion estimation:** charged at [0.482 ms per frame](2026-12-30-shrinking-frames.md), measured on the same type of GPU at this picture size. Its results are not used yet: urgency comes from the travel direction.
- **GPU:** a slice of an NVIDIA A100-PCIE-40GB (MIG 3g.20gb) at 1410 MHz
- **Software:** driver 620.70.10, PyTorch 2.16.0 (CUDA 13.2 build)
- **Code:** detection as of commit 6cfbf99. An earlier run on the same GPU type gave identical boxes.
