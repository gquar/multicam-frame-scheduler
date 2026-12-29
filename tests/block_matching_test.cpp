#include "mfs/block_matching.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mfs/sad.hpp"
#include "synthetic_frames.hpp"

namespace mfs {
namespace {

using testing::make_noise;
using testing::make_stripes;
using testing::shift;

constexpr int kWidth = 96;
constexpr int kHeight = 80;

// True if a block at (x, y) that moved by (dx, dy) came from inside the frame.
bool source_is_inside(int x, int y, int dx, int dy) {
    const int from_x = x - dx;
    const int from_y = y - dy;
    return from_x >= 0 && from_y >= 0 && from_x + kBlockSize <= kWidth &&
           from_y + kBlockSize <= kHeight;
}

void expect_valid_shape(const MotionField& field) {
    ASSERT_EQ(field.blocks_x, kWidth / kBlockSize);
    ASSERT_EQ(field.blocks_y, kHeight / kBlockSize);
    ASSERT_EQ(field.vectors.size(), static_cast<std::size_t>(field.blocks_x) * field.blocks_y);
}

// Calls check(x, y, vector) for each block, where (x, y) is its top-left pixel.
template <typename Check>
void for_each_block(const MotionField& field, Check check) {
    for (int row = 0; row < field.blocks_y; ++row) {
        for (int column = 0; column < field.blocks_x; ++column) {
            const auto index = static_cast<std::size_t>(row) * field.blocks_x + column;
            check(column * kBlockSize, row * kBlockSize, field.vectors[index]);
        }
    }
}

void expect_no_motion(const MotionField& field) {
    ASSERT_NO_FATAL_FAILURE(expect_valid_shape(field));
    for_each_block(field, [](int x, int y, const MotionVector& motion) {
        SCOPED_TRACE(::testing::Message() << "block at (" << x << ", " << y << ")");
        EXPECT_EQ(motion.dx, 0);
        EXPECT_EQ(motion.dy, 0);
        EXPECT_EQ(motion.score, 0U);
    });
}

TEST(SyntheticFrames, ShiftMovesContentRightAndDown) {
    const Frame before = make_noise(kWidth, kHeight, 1);
    const Frame after = shift(before, 5, 3, 2);
    EXPECT_EQ(after.at(25, 33), before.at(20, 30));
}

TEST(BlockMatchingCpu, RejectsBadFrames) {
    const Frame good(32, 32);
    EXPECT_THROW(match_blocks_cpu(good, Frame(48, 32)), std::invalid_argument);
    EXPECT_THROW(match_blocks_cpu(Frame(), Frame()), std::invalid_argument);
    EXPECT_THROW(match_blocks_cpu(Frame(40, 32), Frame(40, 32)), std::invalid_argument);
}

TEST(Sad, AbsoluteDifference) {
    EXPECT_EQ(absolute_difference(40, 5), 35U);
    EXPECT_EQ(absolute_difference(5, 40), 35U);
    EXPECT_EQ(absolute_difference(7, 7), 0U);
    EXPECT_EQ(absolute_difference(0, 255), 255U);
}

TEST(BlockMatchingCpu, IdenticalFramesHaveNoMotion) {
    const Frame frame = make_noise(kWidth, kHeight, 1);
    expect_no_motion(match_blocks_cpu(frame, frame));
}

TEST(BlockMatchingCpu, FlatFramesHaveNoMotion) {
    const Frame frame(kWidth, kHeight, 128);
    expect_no_motion(match_blocks_cpu(frame, frame));
}

TEST(BlockMatchingCpu, FindsKnownShifts) {
    const std::vector<std::pair<int, int>> shifts = {
        {5, 3},
        {-5, -3},
        {kMotionMin, kMotionMin},
        {kMotionMax, kMotionMax},
        {kMotionMin, kMotionMax},
    };
    for (const auto& [dx, dy] : shifts) {
        SCOPED_TRACE(::testing::Message() << "shift (" << dx << ", " << dy << ")");
        const Frame previous = make_noise(kWidth, kHeight, 1);
        const Frame current = shift(previous, dx, dy, 2);
        const MotionField field = match_blocks_cpu(previous, current);
        ASSERT_NO_FATAL_FAILURE(expect_valid_shape(field));

        int checked = 0;
        for_each_block(field, [&, dx = dx, dy = dy](int x, int y, const MotionVector& motion) {
            if (!source_is_inside(x, y, dx, dy)) {
                return;
            }
            SCOPED_TRACE(::testing::Message() << "block at (" << x << ", " << y << ")");
            EXPECT_EQ(motion.dx, dx);
            EXPECT_EQ(motion.dy, dy);
            EXPECT_EQ(motion.score, 0U);
            ++checked;
        });
        EXPECT_GT(checked, 0);
    }
}

// Stripes that repeat every 8 pixels and move by 4 match equally well at -4 and
// +4. The tie goes to -4, except at the right edge, where -4 is out of bounds.
TEST(BlockMatchingCpu, BreaksTiesByTheDocumentedRule) {
    const Frame previous = make_stripes(kWidth, kHeight, 8, 0);
    const Frame current = make_stripes(kWidth, kHeight, 8, 4);
    const MotionField field = match_blocks_cpu(previous, current);
    ASSERT_NO_FATAL_FAILURE(expect_valid_shape(field));
    for_each_block(field, [](int x, int y, const MotionVector& motion) {
        SCOPED_TRACE(::testing::Message() << "block at (" << x << ", " << y << ")");
        EXPECT_EQ(motion.dx, source_is_inside(x, y, -4, 0) ? -4 : 4);
        EXPECT_EQ(motion.dy, 0);
        EXPECT_EQ(motion.score, 0U);
    });
}

// Motion larger than the search range cannot be found, but the answer must still
// be a legal one.
TEST(BlockMatchingCpu, MotionBeyondTheRangeStaysLegal) {
    const Frame previous = make_noise(kWidth, kHeight, 1);
    const Frame current = shift(previous, kMotionMax + 5, 0, 2);
    const MotionField field = match_blocks_cpu(previous, current);
    ASSERT_NO_FATAL_FAILURE(expect_valid_shape(field));
    for_each_block(field, [](int x, int y, const MotionVector& motion) {
        SCOPED_TRACE(::testing::Message() << "block at (" << x << ", " << y << ")");
        EXPECT_GE(motion.dx, kMotionMin);
        EXPECT_LE(motion.dx, kMotionMax);
        EXPECT_GE(motion.dy, kMotionMin);
        EXPECT_LE(motion.dy, kMotionMax);
        EXPECT_TRUE(source_is_inside(x, y, motion.dx, motion.dy));
    });
}

#if defined(MFS_ENABLE_CUDA)

void expect_same(const MotionField& expected, const MotionField& actual) {
    ASSERT_EQ(actual.blocks_x, expected.blocks_x);
    ASSERT_EQ(actual.blocks_y, expected.blocks_y);
    ASSERT_EQ(actual.vectors.size(), expected.vectors.size());
    for (std::size_t i = 0; i < expected.vectors.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "block " << i);
        EXPECT_EQ(actual.vectors[i].dx, expected.vectors[i].dx);
        EXPECT_EQ(actual.vectors[i].dy, expected.vectors[i].dy);
        EXPECT_EQ(actual.vectors[i].score, expected.vectors[i].score);
    }
}

// Every test below runs once for each CUDA version.
class BlockMatchingCuda : public ::testing::TestWithParam<CudaVersion> {};

INSTANTIATE_TEST_SUITE_P(Versions, BlockMatchingCuda,
                         ::testing::Values(CudaVersion::kGlobalMemory, CudaVersion::kSharedMemory,
                                           CudaVersion::kPackedPixels),
                         [](const auto& info) {
                             switch (info.param) {
                                 case CudaVersion::kGlobalMemory:
                                     return "GlobalMemory";
                                 case CudaVersion::kSharedMemory:
                                     return "SharedMemory";
                                 case CudaVersion::kPackedPixels:
                                     return "PackedPixels";
                             }
                             return "Unknown";
                         });

TEST_P(BlockMatchingCuda, MatchesTheCpuVersion) {
    const Frame noise = make_noise(kWidth, kHeight, 1);
    const Frame flat(kWidth, kHeight, 128);
    const std::vector<std::pair<Frame, Frame>> cases = {
        {noise, noise},
        {flat, flat},
        {noise, shift(noise, 5, 3, 2)},
        {noise, shift(noise, kMotionMin, kMotionMax, 2)},
        {noise, make_noise(kWidth, kHeight, 3)},
        {make_stripes(kWidth, kHeight, 8, 0), make_stripes(kWidth, kHeight, 8, 4)},
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "case " << i);
        const auto& [previous, current] = cases[i];
        expect_same(match_blocks_cpu(previous, current),
                    match_blocks_cuda(previous, current, GetParam()));
    }
}

TEST_P(BlockMatchingCuda, TimedVersionGivesTheSameAnswer) {
    const Frame previous = make_noise(kWidth, kHeight, 1);
    const Frame current = shift(previous, 5, 3, 2);
    CudaTimings timings;
    expect_same(match_blocks_cuda(previous, current, GetParam()),
                match_blocks_cuda_timed(previous, current, timings, GetParam()));
    EXPECT_GT(timings.kernel_ms, 0);
    EXPECT_GT(timings.copy_in_ms, 0);
}

TEST_P(BlockMatchingCuda, RepeatedRunsAreIdentical) {
    const Frame previous = make_noise(kWidth, kHeight, 1);
    const Frame current = make_noise(kWidth, kHeight, 3);
    const MotionField first = match_blocks_cuda(previous, current, GetParam());
    for (int run = 0; run < 100; ++run) {
        SCOPED_TRACE(::testing::Message() << "run " << run);
        ASSERT_NO_FATAL_FAILURE(
            expect_same(first, match_blocks_cuda(previous, current, GetParam())));
    }
}

// Feeds a camera several frames and checks each answer against the CPU version.
TEST_P(BlockMatchingCuda, EstimatorMatchesTheCpuVersionOnEveryFrame) {
    std::vector<Frame> frames = {make_noise(kWidth, kHeight, 1)};
    frames.push_back(shift(frames.back(), 5, 3, 2));
    frames.push_back(shift(frames.back(), -7, 2, 3));
    frames.push_back(frames.back());
    frames.push_back(make_noise(kWidth, kHeight, 4));

    CudaMotionEstimator estimator(kWidth, kHeight, GetParam());
    EXPECT_FALSE(estimator.add_frame(frames[0]).has_value());
    for (std::size_t i = 1; i < frames.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "frame " << i);
        const std::optional<MotionField> field = estimator.add_frame(frames[i]);
        ASSERT_TRUE(field.has_value());
        expect_same(match_blocks_cpu(frames[i - 1], frames[i]), *field);
    }
}

TEST_P(BlockMatchingCuda, EstimatorsKeepTheirCamerasApart) {
    const std::vector<Frame> before = {make_noise(kWidth, kHeight, 1),
                                       make_noise(kWidth, kHeight, 2)};
    const std::vector<Frame> after = {shift(before[0], 4, 0, 3), shift(before[1], 0, -6, 4)};

    std::vector<CudaMotionEstimator> cameras;
    for (std::size_t i = 0; i < before.size(); ++i) {
        // growing the vector also moves the earlier estimators
        cameras.emplace_back(kWidth, kHeight, GetParam());
        cameras[i].add_frame(before[i]);
    }
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "camera " << i);
        const std::optional<MotionField> field = cameras[i].add_frame(after[i]);
        ASSERT_TRUE(field.has_value());
        expect_same(match_blocks_cpu(before[i], after[i]), *field);
    }
}

TEST_P(BlockMatchingCuda, EstimatorIgnoresARejectedFrame) {
    EXPECT_THROW(CudaMotionEstimator(0, 0, GetParam()), std::invalid_argument);
    EXPECT_THROW(CudaMotionEstimator(40, 32, GetParam()), std::invalid_argument);

    const Frame previous = make_noise(kWidth, kHeight, 1);
    const Frame current = shift(previous, 5, 3, 2);
    CudaMotionEstimator estimator(kWidth, kHeight, GetParam());
    estimator.add_frame(previous);
    EXPECT_THROW(estimator.add_frame(Frame(32, 32)), std::invalid_argument);

    const std::optional<MotionField> field = estimator.add_frame(current);
    ASSERT_TRUE(field.has_value());
    expect_same(match_blocks_cpu(previous, current), *field);
}

TEST_P(BlockMatchingCuda, TimedEstimatorGivesTheSameAnswer) {
    const Frame previous = make_noise(kWidth, kHeight, 1);
    const Frame current = shift(previous, 5, 3, 2);
    CudaMotionEstimator estimator(kWidth, kHeight, GetParam());
    estimator.add_frame(previous);

    CudaTimings timings;
    const std::optional<MotionField> field = estimator.add_frame_timed(current, timings);
    ASSERT_TRUE(field.has_value());
    expect_same(match_blocks_cpu(previous, current), *field);
    EXPECT_GT(timings.kernel_ms, 0);
    EXPECT_GT(timings.copy_in_ms, 0);
    EXPECT_EQ(timings.reserve_ms, 0);
    EXPECT_EQ(timings.release_ms, 0);
}

#endif  // MFS_ENABLE_CUDA

}  // namespace
}  // namespace mfs
