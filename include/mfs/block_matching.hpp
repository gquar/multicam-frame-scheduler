#pragma once

#include <cstdint>
#include <vector>

#include "mfs/frame.hpp"

namespace mfs {

inline constexpr int kBlockSize = 16;   // pixels per side
inline constexpr int kMotionMin = -16;  // pixels, inclusive
inline constexpr int kMotionMax = 15;   // pixels, inclusive

// How far one block moved from the previous frame to the current one.
// Positive dx is right; positive dy is down.
struct MotionVector {
    std::int16_t dx;
    std::int16_t dy;
    std::uint32_t score;  // sum of absolute differences; 0 is a perfect match
};

// One vector per block, stored row by row from the top-left.
struct MotionField {
    int blocks_x;
    int blocks_y;
    std::vector<MotionVector> vectors;
};

// Finds the best match in `previous` for every block of `current`.
//
// A block at (x, y) in `current` that moved by (dx, dy) came from
// (x - dx, y - dy) in `previous`.
//
// - Frames must be the same size, non-empty, with sides divisible by
//   kBlockSize. Otherwise throws std::invalid_argument.
// - Candidates that fall outside `previous` are skipped.
// - Ties go to the smallest dx*dx + dy*dy, then smallest dy, then dx.
//
// Both versions must return identical results.
MotionField match_blocks_cpu(const Frame& previous, const Frame& current);

// Available only when built with MFS_ENABLE_CUDA. Copies both frames to the GPU
// and the result back on every call.
MotionField match_blocks_cuda(const Frame& previous, const Frame& current);

}  // namespace mfs
