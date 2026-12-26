# 1. Use block matching to estimate motion

**Status:** accepted, not yet implemented

## Problem
The scheduler needs a cheap signal, for every frame, of where something important may be happening.

## Options
- **Change detection:** compare each pixel with the previous frame. Simple, but when the vehicle moves, nearly every pixel changes.
- **Block matching:** for each 16x16 block, search the previous frame for the closest match. More work, but it gives direction and distance.

## Decision
Use block matching, scored by the sum of absolute differences, over motions of -16 to +15 pixels each way. Ties go to the smallest motion, so a blank area reports none.

## Consequences
- A 1280x720 frame needs up to about 940 million pixel comparisons, which suits a GPU.
- Blank areas, repeating patterns, lighting changes and large motions can give wrong answers. Motion may guide priority, but it must not be the only thing protecting a camera.
