#include "mfs/shrink.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compare_fields.hpp"
#include "synthetic_frames.hpp"

namespace mfs {
namespace {

using testing::expect_same;
using testing::make_noise;
using testing::shift;

TEST(ShrinkCpu, AveragesEachSquareAndRounds) {
    Frame frame(32, 32);
    // the first square: (10 + 20 + 30 + 41) / 4 = 25.25
    frame.at(0, 0) = 10;
    frame.at(1, 0) = 20;
    frame.at(0, 1) = 30;
    frame.at(1, 1) = 41;
    // the one to its right: (0 + 0 + 1 + 1) / 4 = 0.5, and halves round up
    frame.at(2, 1) = 1;
    frame.at(3, 1) = 1;
    // the last one, all white
    frame.at(30, 30) = frame.at(31, 30) = frame.at(30, 31) = frame.at(31, 31) = 255;

    const Frame small = shrink_cpu(frame, 2);
    ASSERT_EQ(small.width, 16);
    ASSERT_EQ(small.height, 16);
    EXPECT_EQ(small.at(0, 0), 25);
    EXPECT_EQ(small.at(1, 0), 1);
    EXPECT_EQ(small.at(0, 1), 0);
    EXPECT_EQ(small.at(15, 15), 255);
}

TEST(ShrinkCpu, DropsWhatDoesNotFillABlock) {
    EXPECT_EQ(shrunken_side(2048, 2), 1024);
    EXPECT_EQ(shrunken_side(1550, 2), 768);

    // 37 / 2 = 18, which leaves one block of 16. The dropped edges are white.
    Frame frame(37, 35, 255);
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            frame.at(x, y) = 7;
        }
    }
    const Frame small = shrink_cpu(frame, 2);
    EXPECT_EQ(small.width, 16);
    EXPECT_EQ(small.height, 16);
    EXPECT_EQ(small.pixels, Frame(16, 16, 7).pixels);
}

TEST(ShrinkCpu, AFactorOfOneChangesNothing) {
    const Frame frame = make_noise(48, 32, 1);
    EXPECT_EQ(shrink_cpu(frame, 1).pixels, frame.pixels);
}

TEST(ShrinkCpu, RejectsBadInput) {
    const Frame frame(64, 64);
    EXPECT_THROW(shrink_cpu(frame, 0), std::invalid_argument);
    EXPECT_THROW(shrink_cpu(frame, -2), std::invalid_argument);
    EXPECT_THROW(shrink_cpu(Frame(1024, 1024), kMaxShrink + 1), std::invalid_argument);
    EXPECT_THROW(shrink_cpu(Frame(), 2), std::invalid_argument);
    EXPECT_THROW(shrink_cpu(Frame(31, 64), 2), std::invalid_argument);  // no whole block left

    Frame broken(64, 64);
    broken.pixels.pop_back();
    EXPECT_THROW(shrink_cpu(broken, 2), std::invalid_argument);
}

// A move of (20, -12) in the full-size frames is (10, -6) after shrinking by 2. The
// first is beyond the search range, so shrinking makes it possible to find.
TEST(ShrinkCpu, LongMotionsComeWithinRange) {
    constexpr int kFactor = 2;
    constexpr int kDx = 10;
    constexpr int kDy = -6;
    static_assert(kDx * kFactor > kMotionMax);
    const Frame previous = make_noise(192, 160, 1);
    const Frame current = shift(previous, kDx * kFactor, kDy * kFactor, 2);
    const MotionField field =
        match_blocks_cpu(shrink_cpu(previous, kFactor), shrink_cpu(current, kFactor));

    int checked = 0;
    for (int row = 0; row < field.blocks_y; ++row) {
        for (int column = 0; column < field.blocks_x; ++column) {
            // skip blocks that came from outside the previous frame
            const int from_x = column * kBlockSize - kDx;
            const int from_y = row * kBlockSize - kDy;
            if (from_x < 0 || from_y + kBlockSize > field.blocks_y * kBlockSize) {
                continue;
            }
            SCOPED_TRACE(::testing::Message() << "block (" << column << ", " << row << ")");
            const MotionVector& motion =
                field.vectors[static_cast<std::size_t>(row) * field.blocks_x + column];
            EXPECT_EQ(motion.dx, kDx);
            EXPECT_EQ(motion.dy, kDy);
            EXPECT_EQ(motion.score, 0U);
            ++checked;
        }
    }
    EXPECT_GT(checked, 0);
}

#if defined(MFS_ENABLE_CUDA)

// Wide, upright, and with edges to drop, shrunk by an even and an odd factor.
TEST(ShrinkCuda, MatchesTheCpuVersionOnEveryFrame) {
    struct Case {
        int width, height, factor;
    };
    for (const auto& [width, height, factor] :
         {Case{96, 80, 1}, Case{197, 133, 2}, Case{133, 197, 2}, Case{200, 150, 3}}) {
        SCOPED_TRACE(::testing::Message() << width << "x" << height << " by " << factor);
        std::vector<Frame> frames = {make_noise(width, height, 1)};
        frames.push_back(shift(frames.back(), 5 * factor, 3 * factor, 2));
        frames.push_back(shift(frames.back(), -7, 2, 3));
        frames.push_back(make_noise(width, height, 4));

        CudaShrunkMotionEstimator estimator(width, height, factor);
        EXPECT_FALSE(estimator.add_frame(frames[0]).has_value());
        for (std::size_t i = 1; i < frames.size(); ++i) {
            SCOPED_TRACE(::testing::Message() << "frame " << i);
            const std::optional<MotionField> field = estimator.add_frame(frames[i]);
            ASSERT_TRUE(field.has_value());
            expect_same(
                match_blocks_cpu(shrink_cpu(frames[i - 1], factor), shrink_cpu(frames[i], factor)),
                *field);
        }
    }
}

TEST(ShrinkCuda, IgnoresARejectedFrame) {
    EXPECT_THROW(CudaShrunkMotionEstimator(0, 0, 2), std::invalid_argument);
    EXPECT_THROW(CudaShrunkMotionEstimator(64, 64, 0), std::invalid_argument);
    EXPECT_THROW(CudaShrunkMotionEstimator(31, 64, 2), std::invalid_argument);

    const Frame previous = make_noise(100, 70, 1);
    const Frame current = shift(previous, 6, 4, 2);
    CudaShrunkMotionEstimator estimator(100, 70, 2);
    estimator.add_frame(previous);
    EXPECT_THROW(estimator.add_frame(Frame(96, 64)), std::invalid_argument);

    const std::optional<MotionField> field = estimator.add_frame(current);
    ASSERT_TRUE(field.has_value());
    expect_same(match_blocks_cpu(shrink_cpu(previous, 2), shrink_cpu(current, 2)), *field);
}

TEST(ShrinkCuda, TimedVersionGivesTheSameAnswer) {
    const Frame previous = make_noise(100, 70, 1);
    const Frame current = shift(previous, 6, 4, 2);
    CudaShrunkMotionEstimator first(100, 70, 2);
    CudaShrunkMotionEstimator estimator = std::move(first);
    estimator.add_frame(previous);

    ShrinkTimings timings;
    const std::optional<MotionField> field = estimator.add_frame_timed(current, timings);
    ASSERT_TRUE(field.has_value());
    expect_same(match_blocks_cpu(shrink_cpu(previous, 2), shrink_cpu(current, 2)), *field);
    EXPECT_GT(timings.shrink_ms, 0);
    EXPECT_GT(timings.motion.copy_in_ms, 0);
    EXPECT_GT(timings.motion.kernel_ms, 0);
}

#endif  // MFS_ENABLE_CUDA

}  // namespace
}  // namespace mfs
