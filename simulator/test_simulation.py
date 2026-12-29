import math

import compare
import pytest
from policies import NewestFrameFirst, SimpleQueue, UrgentFirst
from scheduler import Frame, Situation
from simulation import Camera, RecordedCamera, Report, Result, simulate, varying_gpu_ms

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


# Driving forward with the left signal on.
FRONT, LEFT, RIGHT, REAR = range(4)
SITUATIONS = [
    Situation(in_travel_direction=True, motion=0.4),
    Situation(signal_on=True, motion=0.1),
    Situation(motion=0.8),
    Situation(motion=0.1),
]


def run_four_cameras(policy, gpu_ms):
    cameras = [Camera(PERIOD_MS, offset_ms=i * PERIOD_MS / 4) for i in range(4)]
    return simulate(cameras, policy, gpu_ms, duration_ms=10_000)


def results_per_camera(report):
    return [sum(r.frame.camera == camera for r in report.results) for camera in range(4)]


def test_each_camera_keeps_its_own_limit():
    limits = [100.0, 100.0, 200.0, 200.0]
    report = run_four_cameras(NewestFrameFirst(limits), gpu_ms=20)
    for camera, limit in enumerate(limits):
        assert report.longest_gap_ms(camera) <= limit + 1e-6
    front, left, right, rear = results_per_camera(report)
    assert min(front, left) > 2 * max(right, rear)


def test_urgent_cameras_get_more_results_and_no_limit_is_missed():
    limits = [200.0] * 4
    even = run_four_cameras(NewestFrameFirst(limits), gpu_ms=20)
    urgent = run_four_cameras(UrgentFirst(limits, SITUATIONS, planned_gpu_ms=20), gpu_ms=20)

    assert results_per_camera(urgent)[FRONT] > 2 * results_per_camera(even)[FRONT]
    front, left, right, rear = results_per_camera(urgent)
    assert front > left > right >= rear
    for camera in range(4):
        assert urgent.longest_gap_ms(camera) <= 200 + 1e-6


def test_with_no_spare_time_urgency_changes_nothing():
    # Four cameras x 60 ms is 240 ms a round, longer than the limit.
    limits = [200.0] * 4
    even = run_four_cameras(NewestFrameFirst(limits), gpu_ms=60)
    urgent = run_four_cameras(UrgentFirst(limits, SITUATIONS, planned_gpu_ms=60), gpu_ms=60)
    assert urgent.results[4:] == even.results[4:]


def test_gpu_times_that_vary_worked_out_by_hand():
    # The first frame takes 25 ms and the second 5 ms.
    times = iter([25, 5, 100])
    report = simulate(
        [Camera(10)], NewestFrameFirst([100]), gpu_ms=lambda: next(times), duration_ms=40
    )
    assert [(r.started_ms, r.finished_ms) for r in report.results] == [(0, 25), (25, 30)]
    assert report.gaps_ms(0) == [25, 5, 10]
    assert report.missed_limits(0, limit_ms=25) == 0  # exactly on time
    assert report.missed_limits(0, limit_ms=9) == 2


def test_the_same_seed_gives_the_same_gpu_times():
    first, again, other = varying_gpu_ms(1), varying_gpu_ms(1), varying_gpu_ms(2)
    times = [first() for _ in range(1000)]
    assert times == [again() for _ in range(1000)]
    assert times != [other() for _ in range(1000)]
    assert set(times) == {20, 30, 80}


def test_a_reserve_protects_limits_better_than_planning_for_slower_frames():
    # A reserve covers one 80 ms frame. Planning 30 ms per frame does not.
    cameras = [Camera(PERIOD_MS, offset_ms=i * PERIOD_MS / 4) for i in range(4)]
    limits = [200.0] * 4

    def run(policy):
        report = simulate(cameras, policy, varying_gpu_ms(seed=1), duration_ms=60_000)
        misses = sum(report.missed_limits(camera, 200) for camera in range(4))
        return misses, results_per_camera(report)[FRONT]

    typical, _ = run(UrgentFirst(limits, SITUATIONS, planned_gpu_ms=20))
    slower, _ = run(UrgentFirst(limits, SITUATIONS, planned_gpu_ms=30))
    reserve, front = run(UrgentFirst(limits, SITUATIONS, planned_gpu_ms=20, reserve_ms=60))
    _, front_without_urgency = run(NewestFrameFirst(limits))

    assert typical > 2 * slower
    assert slower > 5 * reserve
    assert front > 1.5 * front_without_urgency


def test_motion_is_estimated_for_every_frame_worked_out_by_hand():
    # Frames arrive every 10 ms. Motion takes 1 ms per frame and detection 25 ms.
    # Turn 1 starts at 0 with 1 frame and ends at 26. By then the frames from 10
    # and 20 have arrived, so turn 2 takes 2 + 25 ms and ends at 53.
    report = simulate(
        [Camera(10)], NewestFrameFirst([100]), gpu_ms=25, duration_ms=60, motion_ms=1
    )
    assert [(r.started_ms, r.finished_ms) for r in report.results] == [(0, 26), (26, 53)]
    assert report.skipped > 0


def test_urgency_can_change_during_a_run():
    # The signal moves from left to right halfway through.
    def situations_at(now_ms):
        on_left = now_ms < 5000
        return [Situation(signal_on=on_left), Situation(signal_on=not on_left)]

    cameras = [Camera(PERIOD_MS), Camera(PERIOD_MS, offset_ms=PERIOD_MS / 2)]
    policy = UrgentFirst([500.0] * 2, situations_at, planned_gpu_ms=30)
    report = simulate(cameras, policy, gpu_ms=30, duration_ms=10_000)

    def rates(start_ms, end_ms):
        return [report.results_per_second(camera, start_ms, end_ms) for camera in range(2)]

    left, right = rates(0, 5000)
    assert left > 3 * right
    left, right = rates(5000, 10_000)
    assert right > 3 * left


def test_a_shorter_signal_limit_helps_that_camera_without_starving_front():
    reports = compare.run_trip(seconds=60, seed=1)

    def rates_during_signal(name):
        report = reports[name]
        return [report.results_per_second(camera, 20_000, 40_000) for camera in range(4)]

    even = rates_during_signal("newest first")
    ranked = rates_during_signal("urgent first")
    shorter = rates_during_signal("urgent first, shorter limit while signaling")

    assert shorter[LEFT] > 1.5 * ranked[LEFT]
    assert shorter[LEFT] > even[LEFT]
    assert shorter[FRONT] > even[FRONT]


def test_results_per_second_counts_only_its_own_part_of_the_run():
    # Results at 5, 15, 25 and 35 ms.
    report = simulate([Camera(10)], NewestFrameFirst([100]), gpu_ms=5, duration_ms=39)
    assert report.results_per_second(0, start_ms=5, end_ms=25) == pytest.approx(100)


def test_the_comparison_runs_every_policy_on_the_same_frames(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["compare.py", "--seconds", "6"])
    compare.main()
    printed = capsys.readouterr().out
    reports = compare.run_trip(seconds=6, seed=1)
    assert len(reports) == 4
    assert len({report.produced for report in reports.values()}) == 1
    for name, report in reports.items():
        assert name in printed
        assert len(report.results) + report.skipped + report.unfinished == report.produced


def test_reaction_time_by_hand():
    # Pictures at 0 and 50 give results at 10 and 60; the run ends at 100.
    # Appear in (0, 50]: wait 60 down to 10, 35 on average. After 50: 50 down to 0, 25.
    report = simulate([Camera(50)], NewestFrameFirst([100]), gpu_ms=10, duration_ms=99.999)
    average, worst = report.reaction_ms(0)
    assert average == pytest.approx(30, abs=0.01)
    assert worst == pytest.approx(60)


def test_a_camera_that_is_never_served_has_the_worst_reaction_time():
    report = Report([], produced=9, skipped=9, unfinished=0, camera_count=1, duration_ms=100)
    assert report.reaction_ms(0) == (50, 100)


def test_a_miss_is_avoidable_only_if_the_camera_took_a_picture_in_time():
    def late(*pictures):
        """Results at 10 and 200 ms with a limit of 100, so the second is 90 late."""
        results = [Result(Frame(0, 0), 0, 10), Result(Frame(0, pictures[-1]), 190, 200)]
        report = Report(results, 2, 0, 0, camera_count=1, duration_ms=200)
        assert report.missed_limits(0, 100) == 1
        return report.avoidable_misses_ms(0, 100, [0, *pictures])

    assert late(100) == [90]
    assert late(101) == []
    assert late(60, 180) == [90]  # the picture at 60 would have been in time


def test_an_instant_gpu_has_only_unavoidable_misses():
    pictures = [0, 90, 300, 350, 460]
    report = simulate([RecordedCamera(pictures)], NewestFrameFirst([100]), 0, duration_ms=500)
    assert report.missed_limits(0, 100) == 2
    assert report.avoidable_misses_ms(0, 100, pictures) == []
