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

// How the CUDA kernel reads and compares pixels. The results are the same; only
// the speed differs.
enum class CudaVersion {
    kGlobalMemory,  // straight from the GPU's main memory
    kSharedMemory,  // from a copy that each thread block makes in shared memory
    kPackedPixels,  // like kSharedMemory, but compares four pixels at a time
};

// Available only when built with MFS_ENABLE_CUDA. Copies both frames to the GPU
// and the result back on every call.
MotionField match_blocks_cuda(const Frame& previous, const Frame& current,
                              CudaVersion version = CudaVersion::kPackedPixels);

// Where the time in one CUDA call went, in milliseconds.
struct CudaTimings {
    double prepare_ms = 0;   // CPU work before the GPU is used
    double reserve_ms = 0;   // reserving GPU memory
    double copy_in_ms = 0;   // frames and tie-rule table to the GPU
    double kernel_ms = 0;    // starting the kernel and waiting for it
    double copy_out_ms = 0;  // results back to the CPU
    double release_ms = 0;   // freeing GPU memory
    double unpack_ms = 0;    // turning packed results into motion vectors
};

// Same result as match_blocks_cuda. Waits for the GPU after every step so that
// each one can be timed, which can make the whole call slightly slower.
MotionField match_blocks_cuda_timed(const Frame& previous, const Frame& current,
                                    CudaTimings& timings,
                                    CudaVersion version = CudaVersion::kPackedPixels);

}  // namespace mfs
