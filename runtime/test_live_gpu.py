import pytest

pytest.importorskip("torch")

from live_gpu import unmatched

CAR = ("car", 0.9, [100.0, 200.0, 300.0, 400.0])


def test_the_same_box_apart_from_rounding_has_a_partner():
    rounded = ("car", 0.901, [100.2, 199.9, 300.1, 400.0])
    assert unmatched([CAR], [rounded]) == 0


@pytest.mark.parametrize(
    "other",
    [
        ("truck", 0.9, [100.0, 200.0, 300.0, 400.0]),
        ("car", 0.8, [100.0, 200.0, 300.0, 400.0]),
        ("car", 0.9, [100.0, 200.0, 310.0, 400.0]),
    ],
)
def test_a_different_class_score_or_place_is_no_partner(other):
    assert unmatched([CAR], [other]) == 1


def test_only_clear_boxes_need_a_partner():
    assert unmatched([("car", 0.31, CAR[2])], []) == 0
    assert unmatched([CAR], []) == 1
