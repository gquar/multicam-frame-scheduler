# 6. Judging the scheduler by real objects

**Status:** accepted and implemented. First results: [one drive](../../results/2026-12-30-when-objects-are-seen.md).

## Problem
Results per second and reaction times show how often a camera is checked. They don't show whether the policy looks at the right pictures. Does it see real cars and people late, or miss them?

## Decision
Run the detector once on every picture of a labeled drive and save the boxes. Then replay each policy, letting it see only the boxes from the pictures it processed.

- **Objects:** vehicles, pedestrians (including wheelchair users) and cyclists within 50 m, reported separately.
- **Found:** a box of the right type that overlaps the label by at least 30%.
- **Main measure:** the time from the first picture in which the detector finds an object to the first finished result with it. Average, median and worst are all reported, because a few hard objects can dominate an average.

This separates two kinds of failure. If the detector never finds an object in any picture, that is the model's miss. If it does but the policy skipped those pictures, that is the scheduler's.

**Labels between pictures:** labels come 10 times per second and pictures 20, at different moments. Each object's position is interpolated to the moment of the picture before it is drawn into it. A car 30 m away at one label and 29 m at the next is placed at 29.5 m halfway between.

**Why 30% overlap:** the usual 50% is too strict here, because a labeled 3D box drawn into a picture is looser than the detector's box. In a trial, 4 of 25 objects were never found at 50%, 2 at 40% and none at 30%.

## Alternatives
- **Run the detector only on the pictures a policy chose:** every new policy or setting would need the GPU again.
- **Count skipped frames:** both policies skip about the same number. What matters is which ones.
- **Count from when the label first appears:** this mixes the model's delay with the scheduler's.

## Consequences
- Policies can be compared on a laptop once the boxes are saved.
- An object that the detector finds in only a few pictures suffers most from skipped frames. With few objects, one like that can decide the average.
- One drive is not enough to compare policies outside the front view. That needs many drives, with confidence intervals.
