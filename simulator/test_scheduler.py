from scheduler import (
    CameraState,
    Frame,
    Situation,
    SilenceAlarm,
    choose_camera,
    choose_camera_with_urgency,
    choose_most_urgent,
    has_spare_time,
)


def camera(limit_ms, last_result_ms, has_frame=True):
    newest = Frame(camera=0, captured_ms=490) if has_frame else None
    return CameraState(limit_ms, last_result_ms, newest)


def test_picks_the_camera_closest_to_its_limit():
    # Time left at 500 ms: front 80, left 10, back 200. Back has waited longest,
    # but its limit is longer.
    front, left, back = camera(100, 480), camera(100, 410), camera(500, 200)
    assert choose_camera([front, left, back], now_ms=500) == 1


def test_skips_a_camera_with_no_waiting_frame():
    front, left = camera(100, 480), camera(100, 410, has_frame=False)
    assert choose_camera([front, left], now_ms=500) == 0


def test_returns_none_when_nothing_is_waiting():
    assert choose_camera([camera(100, 480, has_frame=False)], now_ms=500) is None
    assert choose_camera([], now_ms=500) is None


def test_a_late_camera_goes_before_one_with_time_left():
    on_time, late = camera(100, 405), camera(100, 350)  # 5 ms left, 50 ms late
    assert choose_camera([on_time, late], now_ms=500) == 1


def test_the_latest_camera_goes_first_when_several_are_late():
    late, later = camera(100, 390), camera(100, 300)  # 10 ms late, 100 ms late
    assert choose_camera([late, later], now_ms=500) == 1


def test_equally_urgent_cameras_go_in_index_order():
    assert choose_camera([camera(100, 450), camera(100, 450)], now_ms=500) == 0


def test_camera_zero_can_win():
    # Index 0 counts as false in Python, so check it is not mistaken for None.
    assert choose_camera([camera(100, 410), camera(100, 480)], now_ms=500) == 0


def camera_with(time_left_ms, situation=Situation(), has_frame=True):
    """A camera with this much time left at 500 ms."""
    state = camera(limit_ms=200, last_result_ms=300 + time_left_ms, has_frame=has_frame)
    state.situation = situation
    return state


AHEAD = Situation(in_travel_direction=True, motion=0.4)
SIGNAL = Situation(signal_on=True, motion=0.1)
BUSY = Situation(motion=0.8)
CALM = Situation(motion=0.1)


def test_urgency_is_direction_then_signal_then_motion():
    cameras = [camera_with(100, s) for s in (CALM, BUSY, SIGNAL, AHEAD)]
    order = []
    while (index := choose_most_urgent(cameras)) is not None:
        order.append(index)
        cameras[index].newest = None
    assert order == [3, 2, 1, 0]


def test_equally_urgent_cameras_share_spare_time():
    # The third is closest to its limit. The last is closer still, but less urgent.
    cameras = [camera_with(ms, SIGNAL) for ms in (100, 90, 80)] + [camera_with(70, CALM)]
    assert choose_most_urgent(cameras) == 2
    assert choose_most_urgent([camera_with(80, SIGNAL), camera_with(80, SIGNAL)]) == 0


def test_spare_time_goes_to_the_most_urgent_camera():
    rear, left = camera_with(100, CALM), camera_with(150, SIGNAL)
    assert choose_camera([rear, left], now_ms=500) == 0
    assert choose_camera_with_urgency([rear, left], now_ms=500, gpu_ms=10) == 1


def test_a_camera_in_danger_goes_before_an_urgent_one():
    # If left ran first, rear would finish in 20 ms.
    for rear_time_left, expected in ((20, 1), (19, 0)):
        cameras = [camera_with(rear_time_left, CALM), camera_with(150, SIGNAL)]
        assert choose_camera_with_urgency(cameras, now_ms=500, gpu_ms=10) == expected


def test_spare_time_counts_every_camera_that_shares_the_gpu():
    # With left first, the others finish at 20, 30 and 40 ms.
    left = camera_with(150, SIGNAL)
    fits = [left, camera_with(50), camera_with(25), camera_with(45)]
    too_tight = [left, camera_with(50), camera_with(25), camera_with(28)]
    assert has_spare_time(fits, 0, now_ms=500, gpu_ms=10)
    assert not has_spare_time(too_tight, 0, now_ms=500, gpu_ms=10)
    assert choose_camera_with_urgency(too_tight, now_ms=500, gpu_ms=10) == 2


def test_the_urgent_camera_needs_a_waiting_frame():
    cameras = [camera_with(150, AHEAD, has_frame=False), camera_with(150, CALM)]
    assert choose_camera_with_urgency(cameras, now_ms=500, gpu_ms=10) == 1
    cameras[1].newest = None
    assert choose_camera_with_urgency(cameras, now_ms=500, gpu_ms=10) is None


def test_a_camera_without_a_frame_still_needs_a_turn():
    cameras = [camera_with(150, SIGNAL), camera_with(15, CALM, has_frame=False)]
    assert not has_spare_time(cameras, 0, now_ms=500, gpu_ms=10)


def test_no_time_is_saved_for_a_camera_that_is_late_without_a_frame():
    urgent = camera_with(150, AHEAD)
    # A frame arriving now would take until 10 ms: on time for one, late for the other.
    assert not has_spare_time([urgent, camera_with(10, has_frame=False)], 0, 500, gpu_ms=10)
    assert has_spare_time([urgent, camera_with(9, has_frame=False)], 0, 500, gpu_ms=10)
    # With a frame waiting, a late camera still stops the urgent one.
    assert not has_spare_time([urgent, camera_with(9)], 0, 500, gpu_ms=10)


def test_the_alarm_waits_for_three_missed_frames_and_ends_when_one_arrives():
    alarm = SilenceAlarm(cameras=2, period_ms=100)
    alarm.frame_arrived(0, 100)
    alarm.frame_arrived(1, 300)
    assert alarm.next_check_ms() == 450
    alarm.check(449)
    assert alarm.alerts == []
    alarm.check(450)
    alarm.check(500)  # still silent, so no second alert
    assert [(a.camera, a.raised_ms, a.ended_ms) for a in alarm.alerts] == [(0, 450, None)]
    assert alarm.next_check_ms() == 650
    alarm.frame_arrived(0, 600)
    assert alarm.alerts[0].ended_ms == 600


def test_a_signal_shortens_the_limit_only_while_it_is_on():
    left = CameraState(limit_ms=200, last_result_ms=300, signal_limit_ms=150)
    assert left.deadline_ms == 500
    left.situation = SIGNAL
    assert left.deadline_ms == 450
    left.signal_limit_ms = 250  # never makes the limit longer
    assert left.deadline_ms == 500


def test_both_scheduling_rules_use_the_shorter_limit():
    # Left has 40 ms left normally, but is 10 ms late while signaling.
    front, left = camera_with(30, AHEAD), camera_with(40, SIGNAL)
    assert choose_camera([front, left], now_ms=500) == 0
    assert has_spare_time([front, left], 0, now_ms=500, gpu_ms=10)

    left.signal_limit_ms = 150
    assert choose_camera([front, left], now_ms=500) == 1
    assert not has_spare_time([front, left], 0, now_ms=500, gpu_ms=10)


def test_the_reserve_is_counted_once():
    # With left first and 5 ms held back, the others finish at 25 and 35 ms.
    left = camera_with(150, SIGNAL)
    for last, expected in ((35, True), (34, False)):
        cameras = [left, camera_with(25), camera_with(last)]
        assert has_spare_time(cameras, 0, now_ms=500, gpu_ms=10, reserve_ms=5) == expected
