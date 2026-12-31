#include "mfs/runtime.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "mfs/motion.hpp"
#include "mfs/trace.hpp"

namespace mfs {
namespace {

std::vector<CameraState> make_cameras(int count, double limit_ms = 100) {
    std::vector<CameraState> cameras(count);
    for (CameraState& camera : cameras) {
        camera.limit_ms = limit_ms;
    }
    return cameras;
}

std::optional<int> choose(const TracedDecision& traced) {
    const Decision& decision = traced.decision;
    return traced.plan ? choose_camera_with_urgency(decision.cameras, decision.now_ms, *traced.plan)
                       : choose_camera(decision.cameras, decision.now_ms);
}

void work_for_ms(double ms) {
    std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
}

std::vector<double> no_motion(const FrameInfo&, const std::vector<FrameInfo>&) { return {}; }

TEST(Motion, CountsTheBlocksThatMoved) {
    const MotionField field{2, 2, {{0, 0, 9}, {1, 0, 0}, {0, -1, 0}, {0, 0, 0}}};
    EXPECT_EQ(moved_share(field), 0.5);
}

// simulator/test_motion.py has the same cases.
TEST(Motion, CountsOnlyWhileMostCamerasAreStill) {
    using Shares = std::vector<double>;
    EXPECT_EQ(motion_urgency({0.1, 0.9, 0.3}), (Shares{0.1, 0.9, 0.3}));
    EXPECT_EQ(motion_urgency({0.1, 0.9, 0.5}), (Shares{0, 0, 0}));          // 0.5 is not still
    EXPECT_EQ(motion_urgency({0.1, 0.2, 0.9, 0.9}), (Shares{0, 0, 0, 0}));  // half is not most
}

// The file holds what simulator/scheduler.py chose: see runtime/decisions.py.
TEST(Scheduler, MakesTheSameChoicesAsPython) {
    std::ifstream file(MFS_TEST_DATA "/decisions.txt");
    ASSERT_TRUE(file);
    const std::vector<TracedDecision> trace = read_trace(file);
    ASSERT_GE(trace.size(), 1000U);
    for (std::size_t i = 0; i < trace.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "line " << i + 1);
        EXPECT_EQ(choose(trace[i]), trace[i].decision.chosen);
    }
}

TEST(Scheduler, KeepsOnlyTheNewestFrame) {
    Scheduler scheduler(make_cameras(1), std::nullopt);
    EXPECT_FALSE(scheduler.next(0).has_value());
    scheduler.add_frame({0, 10});
    scheduler.add_frame({0, 20});
    EXPECT_EQ(scheduler.skipped(), 1);
    const std::optional<Decision> decision = scheduler.next(25);
    ASSERT_TRUE(decision.has_value());
    EXPECT_EQ(decision->cameras[0].newest_ms, 20);
    EXPECT_FALSE(scheduler.next(30).has_value());
}

TEST(Trace, ReadsBackWhatItWrote) {
    Decision decision{1.0 / 3, make_cameras(2), 1};
    decision.cameras[1].newest_ms = 0.1;
    decision.cameras[1].signal_limit_ms = 75;
    decision.cameras[1].situation = {true, false, 0.7};
    std::stringstream text;
    write_trace(text, {decision}, Plan{14.8, 5.6});

    const TracedDecision read = read_trace(text).at(0);
    EXPECT_EQ(read.decision.now_ms, 1.0 / 3);
    EXPECT_EQ(read.plan->reserve_ms, 5.6);
    EXPECT_FALSE(read.decision.cameras[0].newest_ms.has_value());
    EXPECT_EQ(read.decision.cameras[1].newest_ms, 0.1);
    EXPECT_EQ(read.decision.cameras[1].signal_limit_ms, 75);
    EXPECT_TRUE(read.decision.cameras[1].situation.in_travel_direction);
    EXPECT_EQ(read.decision.cameras[1].situation.motion, 0.7);

    std::istringstream broken("1 2 3");
    EXPECT_THROW(read_trace(broken), std::runtime_error);
}

// Four cameras send 200 frames in about 0.25 s, far more than the detector can process.
TEST(Runtime, AccountsForEveryFrame) {
    std::vector<std::vector<double>> frames_ms(4);
    for (int camera = 0; camera < 4; ++camera) {
        for (int i = 0; i < 50; ++i) {
            frames_ms[camera].push_back(i * 5 + camera);
        }
    }
    int new_frames_seen = 0;
    const LiveReport report =
        run_live(frames_ms, make_cameras(4), Plan{3, 1},
                 [&](const FrameInfo&, const std::vector<FrameInfo>& new_frames) {
                     new_frames_seen += static_cast<int>(new_frames.size());
                     work_for_ms(3);
                     return std::vector<double>{};
                 });
    EXPECT_EQ(report.produced, 200);
    EXPECT_EQ(new_frames_seen, 200);
    EXPECT_GT(report.skipped, 0);
    EXPECT_EQ(static_cast<int>(report.results.size()) + report.skipped, 200);
    ASSERT_EQ(report.decisions.size(), report.results.size());

    std::vector<double> last_captured_ms(4, -1);
    double free_ms = 0;
    for (std::size_t i = 0; i < report.results.size(); ++i) {
        const LiveResult& result = report.results[i];
        EXPECT_GE(result.started_ms, result.frame.captured_ms);
        EXPECT_GE(result.started_ms, free_ms);  // one frame at a time
        EXPECT_GE(result.handover_ms, 0);
        EXPECT_GT(result.frame.captured_ms, last_captured_ms[result.frame.camera]);
        last_captured_ms[result.frame.camera] = result.frame.captured_ms;
        free_ms = result.finished_ms;
        EXPECT_EQ(choose({report.decisions[i], Plan{3, 1}}), result.frame.camera);
    }
}

// Both cameras are still, but camera 1 moves more, so it goes first once that is known.
TEST(Runtime, MotionCountsFromTheNextChoice) {
    std::vector<std::vector<double>> frames_ms(2);
    for (int i = 0; i < 40; ++i) {
        frames_ms[0].push_back(i * 5);
        frames_ms[1].push_back(i * 5);
    }
    const LiveReport report =
        run_live(frames_ms, make_cameras(2, 10000), Plan{8, 1},
                 [](const FrameInfo&, const std::vector<FrameInfo>& new_frames) {
                     work_for_ms(8);
                     std::vector<double> moved;
                     for (const FrameInfo& each : new_frames) {
                         moved.push_back(each.camera == 0 ? 0.1 : 0.4);
                     }
                     return moved;
                 });
    EXPECT_EQ(report.decisions.at(0).cameras[1].situation.motion, 0);  // not known yet
    EXPECT_EQ(report.decisions.back().cameras[1].situation.motion, 0.4);
    int preferred = 0;
    for (const Decision& decision : report.decisions) {
        const CameraState& moving = decision.cameras[1];
        if (moving.situation.motion > 0 && moving.newest_ms.has_value()) {
            EXPECT_EQ(decision.chosen, 1);
            preferred++;
        }
    }
    EXPECT_GT(preferred, 5);
    EXPECT_THROW(run_live({{0}}, make_cameras(1), std::nullopt,
                          [](auto&&...) { return std::vector<double>{0.1, 0.2}; }),
                 std::invalid_argument);
}

TEST(Runtime, HandlesCamerasWithoutFrames) {
    EXPECT_TRUE(run_live({{}, {}}, make_cameras(2), std::nullopt, no_motion).results.empty());
    const LiveReport report = run_live({{}, {5}}, make_cameras(2), std::nullopt, no_motion);
    ASSERT_EQ(report.results.size(), 1U);
    EXPECT_EQ(report.results[0].frame.camera, 1);
    EXPECT_THROW(run_live({{}}, make_cameras(2), std::nullopt, no_motion), std::invalid_argument);
}

// The second frame is a minute away, so this only ends soon if the thread is stopped.
TEST(Runtime, StopsTheCamerasWhenTheDetectorFails) {
    const auto start = std::chrono::steady_clock::now();
    EXPECT_THROW(run_live({{0, 60000}, {0, 60000}}, make_cameras(2), std::nullopt,
                          [](auto&&...) -> std::vector<double> {
                              throw std::runtime_error("the GPU failed");
                          }),
                 std::runtime_error);
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(10));
}

}  // namespace
}  // namespace mfs
