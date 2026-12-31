# 2. Pick the best match with an atomic minimum

**Status:** accepted and used in all three CUDA versions. The alternative was never built or timed

## Problem
Many GPU threads each score some of the candidate motions for one block. They must agree on a single best score and the motion it belongs to, without a data race.

## Options
- **Atomic minimum:** every thread updates one shared value. Little code, but threads compete for that value.
- **Tree reduction:** compare results in pairs over several rounds. More code and more waiting at barriers, but no competition.

## Decision
Start with the atomic minimum. Pack the score into the high bits and the candidate number into the low bits of one 32-bit value, so they can never be separated. Number the candidates so that ties follow the documented rule.

## Consequences
Scoring takes far more comparisons than choosing the winner, so a tree reduction is expected to make little difference. That is a prediction, not a measurement. [Profiling](../../results/2026-12-28-kernel-profile.md) showed that the first two versions were limited by reading pixels, so the effort went there instead.
