import math

from policies import NewestFrameFirst, SimpleQueue
from simulation import Camera, simulate

PERIOD_MS = 1000 / 30


def eight_cameras():
    # Evenly staggered, so a frame arrives every 4.17 ms (240 per second).
    return [Camera(PERIOD_MS, offset_ms=i * PERIOD_MS / 8) for i in range(8)]


def run_both(gpu_ms, duration_ms):
    queue = simulate(eight_cameras(), SimpleQueue(), gpu_ms, duration_ms)
    newest = simulate(eight_cameras(), NewestFrameFirst([100.0] * 8), gpu_ms, duration_ms)
    return queue, newest


def test_one_camera_worked_out_by_hand():
    # Frames at 0, 10, 20, 30, 40 ms. Each takes 25 ms.
    # Newest first: runs the frame from 0, then at 25 ms the one from 20 (10 is
    # skipped). At 50 ms it starts the one from 50 (30 and 40 are skipped).
    report = simulate([Camera(10)], NewestFrameFirst([100]), gpu_ms=25, duration_ms=50)
    assert [r.frame.captured_ms for r in report.results] == [0, 20]
    assert [r.finished_ms for r in report.results] == [25, 50]
    assert [r.age_ms for r in report.results] == [25, 30]
    assert report.skipped == 3
    assert report.unfinished == 1

    report = simulate([Camera(10)], SimpleQueue(), gpu_ms=25, duration_ms=50)
    assert [r.frame.captured_ms for r in report.results] == [0, 10]
    assert report.skipped == 0


def test_overloaded_queue_falls_further_behind():
    # The 100th result is ready at 1,000 ms and its frame arrived at 412.5 ms.
    report, _ = run_both(gpu_ms=10, duration_ms=2000)
    assert math.isclose(report.results[99].finished_ms, 1000)
    assert math.isclose(report.results[99].age_ms, 587.5)
    assert report.results[-1].age_ms > 1.9 * report.results[99].age_ms


def test_newest_frame_first_stays_fresh_when_overloaded():
    # A frame waits at most one camera period, then takes 10 ms to process.
    _, report = run_both(gpu_ms=10, duration_ms=10_000)
    assert max(r.age_ms for r in report.results) <= PERIOD_MS + 10 + 1e-6
    assert report.skipped > report.produced / 2


def test_equal_limits_give_cameras_equal_turns():
    # 8 cameras x 10 ms each is one turn every 80 ms.
    _, report = run_both(gpu_ms=10, duration_ms=10_000)
    for camera in range(8):
        assert report.longest_gap_ms(camera) <= 90


def test_policies_match_when_the_gpu_keeps_up():
    # The GPU goes idle after every frame, so this also checks that it restarts.
    queue, newest = run_both(gpu_ms=2, duration_ms=1000)
    assert queue.results == newest.results
    assert queue.skipped == newest.skipped == 0
    assert len(queue.results) > 230
    assert all(math.isclose(r.age_ms, 2) for r in queue.results)


def test_a_frame_arriving_as_the_gpu_finishes_is_seen():
    # At 20 ms the GPU finishes and a new frame arrives. The new one must win.
    report = simulate([Camera(10)], NewestFrameFirst([100]), gpu_ms=20, duration_ms=40)
    assert [r.frame.captured_ms for r in report.results] == [0, 20]


def test_every_frame_is_accounted_for():
    for gpu_ms in (2, 5, 10, 40):
        for report in run_both(gpu_ms, duration_ms=1000):
            assert report.produced == len(report.results) + report.skipped + report.unfinished


def test_a_camera_that_never_gets_a_result_has_the_longest_gap():
    late = Camera(period_ms=10, offset_ms=9999)
    report = simulate([Camera(10), late], NewestFrameFirst([100, 100]), 5, duration_ms=500)
    assert report.longest_gap_ms(1) == 500
