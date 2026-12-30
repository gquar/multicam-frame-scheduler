"""The checks must pass as they are, and must catch problems planted on purpose."""

import json

import check_benchmark
import policies
import pytest
import scenarios
import scheduler

BASELINE = json.loads(scenarios.BASELINE.read_text())

BENCHMARK = """\
== round 1
cpu         runs=5  median=296.539 ms  p95=296.765 ms  max=296.780 ms
1280x720    runs=200  median=0.381 ms  p95=0.386 ms  max=0.563 ms
full size   runs=200  median=1.162 ms  p95=1.170 ms  max=1.806 ms
gpu shrink  runs=200  median=0.479 ms  p95=0.484 ms  max=0.497 ms
== round 2
cpu         runs=5  median=296.683 ms  p95=296.820 ms  max=297.474 ms
1280x720    runs=200  median=0.383 ms  p95=0.405 ms  max=0.609 ms
full size   runs=200  median=1.171 ms  p95=1.227 ms  max=1.880 ms
gpu shrink  runs=200  median=0.482 ms  p95=0.508 ms  max=0.554 ms
== round 3
cpu         runs=5  median=296.603 ms  p95=296.639 ms  max=296.861 ms
1280x720    runs=200  median=0.382 ms  p95=0.388 ms  max=0.558 ms
full size   runs=200  median=1.167 ms  p95=1.177 ms  max=1.818 ms
gpu shrink  runs=200  median=0.479 ms  p95=0.484 ms  max=0.615 ms
"""


def test_the_scheduler_passes():
    failures, values = scenarios.check(baseline=BASELINE)
    assert failures == []
    assert values == BASELINE  # if it got better, save that with --update


def test_catches_a_slower_gpu():
    failures, _ = scenarios.check(slowdown=1.2, baseline=BASELINE)
    assert "normal: front results per second" in failures


def test_catches_a_small_change_that_is_within_the_limits():
    generous = scenarios.Measure("reaction", value=50, limit=60)
    assert generous.passes()
    assert not generous.regressed(baseline=48)
    assert generous.regressed(baseline=46)


def test_catches_a_silent_camera_that_stops_urgency(monkeypatch):
    """The bug that decision 3 describes: the time saved for a dead camera."""

    def without_the_exception(cameras, first, now_ms, gpu_ms, reserve_ms=0.0):
        finish_ms = now_ms + reserve_ms + gpu_ms
        for deadline_ms in sorted(c.deadline_ms for i, c in enumerate(cameras) if i != first):
            finish_ms += gpu_ms
            if finish_ms > deadline_ms:
                return False
        return True

    monkeypatch.setattr(scheduler, "has_spare_time", without_the_exception)
    failures, _ = scenarios.check(baseline=BASELINE)
    assert "silent camera: front results per second meanwhile" in failures


def test_catches_urgency_that_ignores_the_limits(monkeypatch):
    """At normal speed the front camera can't use up all the spare time, so nothing is late."""
    monkeypatch.setattr(scheduler, "has_spare_time", lambda *_: True)
    failures, _ = scenarios.check(baseline=BASELINE)
    assert "slow GPU: longest time between results, ms" in failures


def test_catches_stale_frames(monkeypatch):
    """Keeping the oldest waiting frame instead of the newest."""

    def keep_the_oldest(self, frame):
        if self._cameras[frame.camera].newest is None:
            self._cameras[frame.camera].newest = frame

    monkeypatch.setattr(policies.NewestFrameFirst, "add_frame", keep_the_oldest)
    failures, _ = scenarios.check(baseline=BASELINE)
    assert failures


def test_catches_an_alarm_that_never_rings(monkeypatch):
    monkeypatch.setattr(scheduler.SilenceAlarm, "check", lambda *_: None)
    monkeypatch.setattr(scheduler.SilenceAlarm, "next_check_ms", lambda _: float("inf"))
    failures, _ = scenarios.check(baseline=BASELINE)
    assert "silent camera: alert raised after, ms" in failures


@pytest.mark.parametrize(
    ("change", "exit_code"),
    [
        (("", ""), 0),
        (("gpu shrink  runs=200  median=0.4", "gpu shrink  runs=200  median=0.6"), 1),
        (("full size", "renamed  "), 1),
    ],
)
def test_benchmark_check(tmp_path, monkeypatch, capsys, change, exit_code):
    output = tmp_path / "bench.out"
    output.write_text(BENCHMARK.replace(*change))
    monkeypatch.setattr("sys.argv", ["c", str(output), "--benchmark", "mfs_shrink_bench"])
    assert check_benchmark.main() == exit_code
    assert ("FAIL" in capsys.readouterr().out) == bool(exit_code)


def test_one_noisy_round_is_not_a_slowdown():
    noisy = BENCHMARK.replace("median=0.482", "median=0.900")
    assert check_benchmark.read_medians(noisy)["gpu shrink"] == 0.479
