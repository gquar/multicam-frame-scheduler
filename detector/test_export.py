import torch
from export import LARGEST_DIFFERENCE, differences


def make_output() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    scores = torch.randn(1, 300, 80, generator=generator)
    return scores, torch.rand(1, 300, 4, generator=generator)


def test_another_order_is_no_difference():
    scores, boxes = make_output()
    order = torch.randperm(300, generator=torch.Generator().manual_seed(2))
    assert differences((scores, boxes), (scores[:, order], boxes[:, order])).max() == 0


def test_every_changed_candidate_is_found_in_both_directions():
    scores, boxes = make_output()
    moved = boxes.clone()
    moved[0, :5, 0] += 0.05
    found = differences((scores, boxes), (scores, moved))
    assert (found > LARGEST_DIFFERENCE).sum() == 10


def test_scores_that_belong_to_other_boxes_are_a_difference():
    scores, boxes = make_output()
    found = differences((scores, boxes), (scores, boxes.roll(1, dims=1)))
    assert (found > LARGEST_DIFFERENCE).float().mean() > 0.9
