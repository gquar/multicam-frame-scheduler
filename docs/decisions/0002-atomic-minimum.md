# 2. Pick the best match with an atomic minimum

**Status:** accepted and implemented in the first version; not yet compared with a tournament

## Problem
Many GPU threads each score some of the candidate motions for one block. They must agree on a single best score and the motion it belongs to, without a data race.

## Options
- **Atomic minimum:** every thread updates one shared value. Little code, but threads compete for that value.
- **Tree reduction:** compare results in pairs over several rounds. More code and more waiting at barriers, but no competition.

## Decision
Start with the atomic minimum. Pack the score into the high bits and the candidate number into the low bits of one 32-bit value, so they can never be separated. Number the candidates so that ties follow the documented rule.

## Consequences
Scoring takes far more comparisons than choosing the winner, so we expect little speed difference. That is a prediction. The tree reduction will be benchmarked against it later.
