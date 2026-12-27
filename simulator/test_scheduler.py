from scheduler import CameraState, Frame, choose_camera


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
