import urllib.request

import numpy as np
import pytest
import torch
from detectors import CANDIDATES, CLASS_NAMES, MIN_SCORE, fit_in_square
from PIL import Image
from torchvision.models import detection
from torchvision.ops import box_iou

# Two cats on a couch, from the COCO validation set. Downloaded, never committed.
CATS_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"


def test_class_names_have_no_gaps():
    assert len(CLASS_NAMES) == 80
    assert [CLASS_NAMES[i] for i in (0, 2, 5, 7, 79)] == [
        "person",
        "car",
        "bus",
        "truck",
        "toothbrush",
    ]


def test_fit_in_square_keeps_the_shape_and_pads_the_bottom():
    frame = torch.full((720, 1280, 3), 200, dtype=torch.uint8)
    image, scale = fit_in_square(frame, 640)
    assert image.shape == (1, 3, 640, 640)
    assert scale == 0.5
    assert (image[:, :, :360] == 200).all()
    assert (image[:, :, 360:] == 114).all()


def test_fit_in_square_pads_the_right_of_a_tall_frame():
    image, scale = fit_in_square(torch.zeros(1280, 640, 3, dtype=torch.uint8), 640)
    assert scale == 0.5
    assert (image[:, :, :, :320] == 0).all()
    assert (image[:, :, :, 320:] == 114).all()


@pytest.fixture(scope="module")
def cats(tmp_path_factory):
    path = tmp_path_factory.mktemp("images") / "cats.jpg"
    urllib.request.urlretrieve(CATS_URL, path)
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB")))


@pytest.mark.weights
@pytest.mark.parametrize("name", CANDIDATES)
def test_finds_two_cats_in_the_right_places(name, cats):
    found = CANDIDATES[name].load("cpu").detect(cats)
    # Weaker models also report low-scoring cats that aren't there, so take the best two.
    cat_boxes = [
        (score, box)
        for score, box, each in zip(found.scores.tolist(), found.boxes, found.names, strict=True)
        if each == "cat"
    ]
    cat_boxes.sort(key=lambda pair: pair[0], reverse=True)
    best = torch.stack([box for _, box in cat_boxes[:2]])
    # COCO's own labels for the two cats, as left, top, right, bottom
    labels = torch.tensor([[17.5, 54.4, 318.8, 469.4], [347.5, 25.6, 640.0, 369.4]])
    # 0.75 is COCO's strict standard for a match
    assert (box_iou(labels, best).max(dim=1).values >= 0.75).all()
    assert (found.scores > MIN_SCORE).all()


@pytest.mark.weights
@pytest.mark.parametrize("name", ["ssdlite320", "fcos-r50"])
def test_torchvision_results_match_the_librarys_own_steps(name, cats):
    build, weights = {
        "ssdlite320": (
            detection.ssdlite320_mobilenet_v3_large,
            detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,
        ),
        "fcos-r50": (detection.fcos_resnet50_fpn, detection.FCOS_ResNet50_FPN_Weights.COCO_V1),
    }[name]
    image = weights.transforms()(Image.fromarray(cats.numpy()))
    with torch.inference_mode():
        expected = build(weights=weights).eval()([image])[0]
    keep = expected["scores"] > MIN_SCORE

    found = CANDIDATES[name].load("cpu").detect(cats)
    categories = weights.meta["categories"]
    assert found.names == [categories[i] for i in expected["labels"][keep].tolist()]
    torch.testing.assert_close(found.boxes, expected["boxes"][keep])
    torch.testing.assert_close(found.scores, expected["scores"][keep])


@pytest.mark.weights
@pytest.mark.parametrize("name", CANDIDATES)
def test_an_empty_frame_has_no_objects(name):
    found = CANDIDATES[name].load("cpu").detect(torch.full((720, 1280, 3), 114, dtype=torch.uint8))
    assert found.names == []
    assert found.boxes.shape == (0, 4)


@pytest.mark.weights
@pytest.mark.parametrize("name", ["rtdetrv2-s", "dfine-m"])
def test_transformer_boxes_match_the_librarys_own_steps(name, cats):
    from transformers import RTDetrImageProcessor

    detector = CANDIDATES[name].load("cpu")
    processor = RTDetrImageProcessor()
    with torch.inference_mode():
        output = detector._model(**processor(cats.numpy(), return_tensors="pt"))
    expected = processor.post_process_object_detection(
        output, threshold=MIN_SCORE, target_sizes=[cats.shape[:2]]
    )[0]

    found = detector.detect(cats)
    assert found.names == [CLASS_NAMES[i] for i in expected["labels"].tolist()]
    # resizing differs slightly, so allow 2 pixels and 0.02 in score
    torch.testing.assert_close(found.boxes, expected["boxes"], atol=2, rtol=0)
    torch.testing.assert_close(found.scores, expected["scores"], atol=0.02, rtol=0)
