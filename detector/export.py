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


class RawOutput(torch.nn.Module):
    """Returns plain tensors instead of the model's own output type."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pictures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output = self.model(pixel_values=pictures)
        return output.logits, output.pred_boxes


def export(package: Path, device: str) -> float:
    """Write the package. Returns the largest difference from the original's output."""
    model = RawOutput(CANDIDATES[MODEL].load(device)._model).eval()
    size = TransformerDetector.SIZE
    generator = torch.Generator().manual_seed(1)
    example, other = (
        torch.rand(1, 3, size, size, generator=generator).to(device) for _ in range(2)
    )
    with torch.no_grad():
        program = torch.export.export(model, (example,))
        torch._inductor.aoti_compile_and_package(program, package_path=str(package))
        expected = model(other)
        actual = torch._inductor.aoti_load_package(str(package))(other)
    return max((a - b).abs().max().item() for a, b in zip(expected, actual, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile the detector for C++.")
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    difference = export(args.package, device)
    print(f"{MODEL} for {device}: differs from the original by at most {difference:.2g}")
    if difference > LARGEST_DIFFERENCE:
        raise SystemExit("that is too much")


if __name__ == "__main__":
    main()
