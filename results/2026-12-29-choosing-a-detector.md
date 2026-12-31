# Choosing a detector, 2026-12-29

**RT-DETRv2-S is the most accurate of five models that meets the time limits: a median of 12.4 to 12.6 ms per frame, and never more than 14.0 ms in 1,200 runs.**

The rule was set before measuring: the highest published COCO mAP with a median of at most 20 ms and a 99th percentile of at most 40 ms ([decision 5](../docs/decisions/0005-choosing-a-detector.md)).

Times are in milliseconds per frame. Where there are two, they are for rounds 1 and 2.

| Model | COCO mAP | Median | 99th percentile | Slowest | Meets the rule |
|---|---|---|---|---|---|
| SSDLite320 MobileNetV3 | 21.3 | 16.77, 16.85 | 17.31, 17.13 | 45.30 | Yes |
| FCOS ResNet-50 | 39.2 | 32.92, 33.04 | 33.38, 33.51 | 33.59 | No |
| YOLOX-m | 46.9 | 9.15, 9.25 | 9.46, 9.46 | 10.69 | Yes |
| **RT-DETRv2-S** | **48.1** | **12.43, 12.63** | **12.81, 12.77** | **13.96** | **Yes** |
| D-FINE-M | 52.3 | 21.29, 21.65 | 21.89, 21.87 | 23.61 | No |

Each time covers one frame, from an image in CPU memory to boxes in CPU memory. Reading and decoding the file is not included. The models took turns on each image, so a change in the GPU's clock speed affects them all.

SSDLite's slowest time came on the same image in both rounds. The cause was not investigated.

## Limits
- Accuracy is the published COCO score. It was not measured on driving images.
- The detector had this GPU slice to itself, with no motion estimation running.
- One type of GPU, one frame at a time, PyTorch at full precision.

## Setup
- **Images:** 600 nuScenes mini camera images, spread evenly over the set and resized to 1280x720. The same images in both rounds, after 20 warm-up runs per model.
- **GPU:** a slice of an NVIDIA A100-PCIE-40GB with 42 SMs and 20,096 MiB
- **CPU:** Intel Xeon Gold 6342
- **Software:** driver 620.70.10, PyTorch 2.16.0 (CUDA 13.2 build), torchvision 0.29.2, transformers 5.27.1
- **Code:** `detector/` as of commit 0e43731
- **GPU clock before each round:** 1410 MHz. Other jobs share the card and its 250 W power limit.
