#pragma once

#include <memory>
#include <optional>

#include "mfs/block_matching.hpp"
#include "mfs/frame.hpp"

namespace mfs {

inline constexpr int kMaxShrink = 16;

// How long one side of a frame is after shrinking. What is left over at the right
// or bottom edge is dropped, so that block matching accepts the result.
// Example: 1550 / 2 = 775, and 48 whole blocks of 16 fit in that, so 768.
constexpr int shrunken_side(int side, int factor) {
    return side / factor / kBlockSize * kBlockSize;
}

// Makes a frame `factor` times smaller on each side. Each new pixel is the average
// of a square of factor x factor old ones, rounded to the nearest whole number,
// with halves rounded up.
//
// Throws std::invalid_argument if factor is not from 1 to kMaxShrink, or if not
// even one block is left.
Frame shrink_cpu(const Frame& frame, int factor);

// Where the time for one frame went, in milliseconds.
struct ShrinkTimings {
    double shrink_ms = 0;
    CudaTimings motion;  // copy_in_ms is for the full-size frame
};

// Like CudaMotionEstimator, but shrinks each frame on the GPU first. Available only
// when built with MFS_ENABLE_CUDA.
//
// The results are identical to shrinking both frames with shrink_cpu and then
// matching them. They are in shrunken pixels: multiply dx and dy by the factor to
// get full-size ones. So a factor of 2 can find motions twice as long.
class CudaShrunkMotionEstimator {
public:
    // width and height are those of the full-size frames, and can be any size that
    // shrink_cpu accepts. Throws std::invalid_argument otherwise.
    CudaShrunkMotionEstimator(int width, int height, int factor,
                              CudaVersion version = CudaVersion::kPackedPixels);
    ~CudaShrunkMotionEstimator();

    CudaShrunkMotionEstimator(CudaShrunkMotionEstimator&& other) noexcept;
    CudaShrunkMotionEstimator& operator=(CudaShrunkMotionEstimator&& other) noexcept;

    // These follow the same rules as the ones in CudaMotionEstimator.
    std::optional<MotionField> add_frame(const Frame& frame);
    std::optional<MotionField> add_frame_timed(const Frame& frame, ShrinkTimings& timings);

private:
    class State;
    std::unique_ptr<State> state_;
};

}  // namespace mfs
