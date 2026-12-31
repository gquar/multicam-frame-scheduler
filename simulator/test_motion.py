from motion import motion_urgency
from policies import UrgentFirst
from scheduler import Frame, Situation


def test_motion_counts_only_while_most_cameras_are_still():
    """tests/runtime_test.cpp has the same cases."""
    assert motion_urgency([0.1, 0.9, 0.3]) == [0.1, 0.9, 0.3]
    assert motion_urgency([0.1, 0.9, 0.5]) == [0, 0, 0]  # 0.5 is not still
    assert motion_urgency([0.1, 0.2, 0.9, 0.9]) == [0, 0, 0, 0]  # half is not most


def choices(moved, turns=6):
    """Which camera goes first in each turn, when every camera always has a new frame."""
    policy = UrgentFirst([1000.0] * 3, [Situation()] * 3, 10, moved=moved)
    chosen = []
    for turn in range(turns):
        for camera in range(3):
            policy.add_frame(Frame(camera, turn * 10.0))
        frame = policy.next_frame(turn * 10.0)
        chosen.append(frame.camera)
        policy.frame_finished(frame, turn * 10.0 + 10)
    return chosen


def test_the_camera_with_the_most_motion_goes_first_from_the_next_choice():
    assert choices(lambda frame: [0.1, 0.2, 0.3][frame.camera]) == [0, 2, 2, 2, 2, 2]


def test_cameras_share_the_time_while_the_car_drives():
    assert choices(lambda frame: [0.7, 0.8, 0.9][frame.camera]) == [0, 1, 2, 0, 1, 2]
