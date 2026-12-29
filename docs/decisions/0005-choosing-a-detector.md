# 5. Choosing an object detector

**Status:** RT-DETRv2-S chosen after [timing all five on a GPU](../../results/2026-12-29-choosing-a-detector.md).

## Problem
The scheduler exists because detection is too slow to run on every frame. Which model should it run? A fast model may miss objects. A slow one leaves no time for the scheduler to give urgent cameras extra turns.

## Decision
Compare five models trained on COCO, covering different designs:

| Model | Design | Published COCO mAP | License of the code |
|---|---|---|---|
| SSDLite320 MobileNetV3 | Small and fast | 21.3 | BSD-3-Clause |
| FCOS ResNet-50 | One pass, no preset box shapes | 39.2 | BSD-3-Clause |
| YOLOX-m | YOLO family | 46.9 | Apache-2.0 |
| RT-DETRv2-S | Transformer | 48.1 | Apache-2.0 |
| D-FINE-M | Transformer | 52.3 | Apache-2.0 |

**The rule, set before measuring:** use the most accurate model with a median of at most 20 ms and a 99th percentile of at most 40 ms per frame. In simulation, urgent cameras got much less extra time when detection usually took 25 ms instead of 20.

The slow frames matter as much as the usual ones, because they set the scheduler's reserve. The first three models remove overlapping boxes in a step called non-maximum suppression, whose work grows with the number of boxes. The transformers don't need that step, so their times may vary less.

**Result:** RT-DETRv2-S, with a median of 12.6 ms and a 99th percentile of 12.8 ms in the slower round. D-FINE-M is more accurate but missed the median limit by about 1.5 ms. The rule was not loosened to let it in.

## Alternatives
- **Ultralytics YOLO:** a strong and well-supported family, but its code and models use the AGPL-3.0 license, which does not suit this MIT project.
- **Training a model:** not needed to study scheduling.

## Consequences
- Each model runs at the input size it was designed for, so this compares complete detectors, not designs at equal size.
- COCO is not a driving dataset. The published scores rank the models, but accuracy on driving video still has to be measured.
- All the models run in PyTorch at full precision. Half precision or a compiled model could be faster.
