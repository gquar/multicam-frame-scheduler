"""Object detectors behind one interface, so they can be compared and swapped.

Every detector takes a color frame and returns boxes in that frame's pixels, with
the same class names. All were trained on COCO; none is trained here.

    python detector/detectors.py    # downloads all the weights
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn import functional
from torchvision.models import detection
from torchvision.ops import batched_nms, box_convert

# Boxes below this score are dropped. The same for every model, because keeping
# more boxes also means more work after the network.
MIN_SCORE = 0.3

# The 80 COCO classes in the order that YOLOX and the transformer models number
# them. torchvision's own numbering has gaps, which are marked N/A.
_TORCHVISION_NAMES = detection.FCOS_ResNet50_FPN_Weights.COCO_V1.meta["categories"]
CLASS_NAMES = [name for name in _TORCHVISION_NAMES if name not in ("__background__", "N/A")]


@dataclass(frozen=True)
class Detections:
    """The objects found in one frame. Entry i of each field is the same object."""

    boxes: torch.Tensor  # left, top, right, bottom, in pixels of the original frame
    scores: torch.Tensor  # from 0 to 1
    names: list[str]


class TorchvisionDetector:
    """SSDLite and FCOS. They resize the frame and remove duplicates themselves."""

    def __init__(self, build: Callable, weights, device: str) -> None:
        self._model = build(weights=weights, score_thresh=MIN_SCORE).eval().to(device)
        self._device = device

    @torch.inference_mode()
    def detect(self, frame: torch.Tensor) -> Detections:
        image = frame.to(self._device).permute(2, 0, 1).float() / 255
        found = self._model([image])[0]
        names = [_TORCHVISION_NAMES[label] for label in found["labels"].tolist()]
        return Detections(found["boxes"].cpu(), found["scores"].cpu(), names)


class YoloxDetector:
    """YOLOX-m. Overlapping boxes for the same object are removed with NMS."""

    REPO = "Megvii-BaseDetection/YOLOX:6ddff4824372906469a7fae2dc3206c7aa4bbaee"
    SIZE = 640
    MAX_OVERLAP = 0.65  # the value YOLOX is evaluated with

    def __init__(self, device: str) -> None:
        # The commit above is fixed, so there is no need to look it up on GitHub.
        self._model = torch.hub.load(
            self.REPO, "yolox_m", trust_repo=True, skip_validation=True, device=device
        ).eval()
        self._device = device

    @torch.inference_mode()
    def detect(self, frame: torch.Tensor) -> Detections:
        image, scale = fit_in_square(frame.to(self._device), self.SIZE)
        # each row: center x, center y, width, height, object score, 80 class scores
        rows = self._model(image.flip(1))[0]  # flip: YOLOX expects blue first
        scores, classes = (rows[:, 4:5] * rows[:, 5:]).max(dim=1)

        keep = scores > MIN_SCORE
        boxes = box_convert(rows[keep, :4], "cxcywh", "xyxy") / scale
        scores, classes = scores[keep], classes[keep]
        keep = batched_nms(boxes, scores, classes, self.MAX_OVERLAP)
        return _to_cpu(boxes[keep], scores[keep], classes[keep])


class TransformerDetector:
    """RT-DETRv2 and D-FINE. They are trained to give one box per object: no NMS."""

    SIZE = 640
    MAX_OBJECTS = 300

    def __init__(self, model_id: str, revision: str, device: str) -> None:
        from transformers import AutoModelForObjectDetection  # slow to import

        self._model = AutoModelForObjectDetection.from_pretrained(model_id, revision=revision)
        self._model = self._model.eval().to(device)
        self._device = device

    @torch.inference_mode()
    def detect(self, frame: torch.Tensor) -> Detections:
        height, width, _ = frame.shape
        image = frame.to(self._device).permute(2, 0, 1)[None].float() / 255
        # These models are trained on squares, so the shape is not preserved.
        image = functional.interpolate(
            image, (self.SIZE, self.SIZE), mode="bilinear", antialias=True
        )
        output = self._model(pixel_values=image)

        # one score per candidate box and class; take the best over all of them
        all_scores = output.logits[0].sigmoid()
        class_count = all_scores.shape[1]
        scores, index = all_scores.flatten().topk(self.MAX_OBJECTS)
        keep = scores > MIN_SCORE
        scores, index = scores[keep], index[keep]

        boxes = box_convert(output.pred_boxes[0][index // class_count], "cxcywh", "xyxy")
        boxes = boxes * boxes.new_tensor([width, height, width, height])  # were 0 to 1
        return _to_cpu(boxes, scores, index % class_count)


def fit_in_square(frame: torch.Tensor, size: int) -> tuple[torch.Tensor, float]:
    """Shrink or grow a frame to fit in a square, padding the right or bottom.

    Returns the image and its scale: divide box coordinates by it to get back to
    the frame's own pixels.
    """
    height, width, _ = frame.shape
    scale = min(size / height, size / width)
    new_height, new_width = int(height * scale), int(width * scale)
    image = frame.permute(2, 0, 1)[None].float()
    image = functional.interpolate(image, (new_height, new_width), mode="bilinear")
    gray = 114  # the padding that YOLOX was trained with
    padding = (0, size - new_width, 0, size - new_height)
    return functional.pad(image, padding, value=gray), scale


def _to_cpu(boxes: torch.Tensor, scores: torch.Tensor, classes: torch.Tensor) -> Detections:
    return Detections(boxes.cpu(), scores.cpu(), [CLASS_NAMES[c] for c in classes.tolist()])


@dataclass(frozen=True)
class Candidate:
    """A detector to compare."""

    coco_map: float  # accuracy on COCO val2017, as published by its authors
    load: Callable[[str], TorchvisionDetector | YoloxDetector | TransformerDetector]


CANDIDATES = {
    "ssdlite320": Candidate(
        21.3,
        lambda device: TorchvisionDetector(
            detection.ssdlite320_mobilenet_v3_large,
            detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,
            device,
        ),
    ),
    "fcos-r50": Candidate(
        39.2,
        lambda device: TorchvisionDetector(
            detection.fcos_resnet50_fpn, detection.FCOS_ResNet50_FPN_Weights.COCO_V1, device
        ),
    ),
    "yolox-m": Candidate(46.9, YoloxDetector),
    "rtdetrv2-s": Candidate(
        48.1,
        lambda device: TransformerDetector(
            "PekingU/rtdetr_v2_r18vd", "5650961749fa93567c0d46fc7f43ea4f9e914107", device
        ),
    ),
    "dfine-m": Candidate(
        52.3,
        lambda device: TransformerDetector(
            "ustc-community/dfine-medium-coco", "4ab9f5e466432f4fcf9a9a023da6aa5ecc9c9829", device
        ),
    ),
}


if __name__ == "__main__":
    for name, candidate in CANDIDATES.items():
        candidate.load("cpu")
        print(f"{name}: ready")
