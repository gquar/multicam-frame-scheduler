"""Compiles the chosen detector into a package that C++ can run without Python.

    python detector/export.py detector.pt2

Run it on the same type of machine that will use the package: one compiled for a GPU
only works on that kind of GPU. It takes a 1x3x640x640 picture with values from 0 to 1,
and returns the raw scores and boxes. src/torch/detector.cpp does the rest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from detect_log import MODEL
from detectors import CANDIDATES, TransformerDetector

LARGEST_DIFFERENCE = 0.01  # in scores before the sigmoid, and in shares of the picture
MAX_UNMATCHED = 0.01  # share of the candidates


class RawOutput(torch.nn.Module):
    """Returns plain tensors instead of the model's own output type."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pictures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(pixel_values=pictures)
        return output.logits, output.pred_boxes


def differences(
    expected: tuple[torch.Tensor, torch.Tensor], actual: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """How far each candidate object is from the most similar one in the other output.

    Goes both ways. The order is ignored: the model sorts its candidates by score, so
    rounding can swap two that are almost equal, and can replace the last few.
    """
    a, b = (torch.cat([scores[0], boxes[0]], dim=1) for scores, boxes in (expected, actual))
    distances = (a[:, None] - b[None]).abs().amax(dim=2)
    return torch.cat([distances.amin(dim=1), distances.amin(dim=0)])


def export(package: Path, device: str) -> dict[str, torch.Tensor]:
    """Write the package. Returns its differences from the original on a new picture.

    NVIDIA GPUs compute convolutions in TF32 unless told otherwise. It is faster, but
    keeps only 10 bits after the point instead of 23. The compiled model merges some
    steps, so it rounds in other places, and in TF32 that alone gives visible
    differences. Full precision shows whether both compute the same thing.
    """
    model = RawOutput(CANDIDATES[MODEL].load(device)._model).eval()
    size = TransformerDetector.SIZE
    generator = torch.Generator().manual_seed(1)
    example, other = (
        torch.rand(1, 3, size, size, generator=generator).to(device) for _ in range(2)
    )
    with torch.no_grad():
        program = torch.export.export(model, (example,))
        torch._inductor.aoti_compile_and_package(program, package_path=str(package))
        compiled = torch._inductor.aoti_load_package(str(package))
        found = {}
        usual = torch.backends.cudnn.allow_tf32
        try:
            for precision, allow_tf32 in (("full precision", False), ("usual precision", usual)):
                torch.backends.cudnn.allow_tf32 = allow_tf32
                found[precision] = differences(model(other), compiled(other))
        finally:
            torch.backends.cudnn.allow_tf32 = usual
        return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile the detector for C++.")
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{MODEL} for {device}, compared with the original:")
    unmatched = {}
    for precision, found in export(args.package, device).items():
        unmatched[precision] = (~(found <= LARGEST_DIFFERENCE)).sum().item()  # also counts NaN
        print(
            f"  {precision}: usual difference {found.median().item():.2g}, largest"
            f" {found.max().item():.2g}, {unmatched[precision]} of {len(found)}"
            f" candidates over {LARGEST_DIFFERENCE}"
        )
    # runtime/live_gpu.py checks the final boxes in the usual precision.
    if unmatched["full precision"] > MAX_UNMATCHED * len(found):
        raise SystemExit("that is too many in full precision")


if __name__ == "__main__":
    main()
