# 11. Running the detector from C++

**Status:** working on a GPU. [Measured](../../results/2026-12-30-live-gpu.md).

## Problem
The live scheduler waited instead of detecting anything. It needs real motion estimation and the real detector, but the detector is a PyTorch model written in Python.

## Decision
**Compile the model ahead of time.** [export.py](../../detector/export.py) turns it into one file with `torch.export` and AOTInductor, and C++ loads that file with PyTorch's own library. No Python runs in the vehicle program.

**Write the steps around the model in C++:** resizing the picture before it, and picking the boxes after it. These run on the GPU too, so only the final boxes are copied back.

**One thread uses the GPU.** In each turn it estimates motion for every new frame, then detects objects in the frame that the scheduler picked.

**Check the boxes, not only the speed.** After a live run, the Python detector looks at the same pictures. Every clear box needs a partner of the same class, with a score within 0.02 and sides within 2 pixels. At most 1% may lack one, or the run fails.

**Compare the compiled model in full precision.** The GPU normally computes convolutions in TF32, which rounds more. Merged steps then give visible differences even when the model was compiled correctly, so TF32 is turned off for this check only.

## Alternatives
- **Call Python from C++:** less code, but Python's lock and memory cleanup could delay a frame at any time.
- **TorchScript:** the older way to do this. PyTorch 2.16 no longer has `torch.jit.trace`.
- **ONNX Runtime or TensorRT:** may be faster, but each adds a large dependency and its own differences in the results. Worth measuring later.

## Consequences
- The compiled file only works on the kind of processor it was made on, so it is made as part of each run and never committed.
- PyTorch brings its own CUDA runtime, and the motion code has another one inside. The program hides its own, so that PyTorch can't pick it up by accident.
- In the first runs, pictures were decoded beforehand and motion didn't affect urgency. Both have changed since: [motion counts while the car stands still](0012-motion-as-urgency.md), and [the whole system](../../results/2026-12-30-whole-system.md) decodes pictures as they arrive.
