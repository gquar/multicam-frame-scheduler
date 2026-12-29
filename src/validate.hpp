#pragma once

#include <cstddef>
#include <stdexcept>

#include "mfs/block_matching.hpp"

namespace mfs {

// These enforce the input rules documented in block_matching.hpp.

inline void validate_size(int width, int height) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("frames must not be empty");
    }
    if (width % kBlockSize != 0 || height % kBlockSize != 0) {
        throw std::invalid_argument("frame sides must be divisible by the block size");
    }
}

// Checks one frame against an expected size that is already known to be valid.
inline void validate_frame(const Frame& frame, int width, int height) {
    if (frame.width != width || frame.height != height) {
        throw std::invalid_argument("frames must be the same size");
    }
    if (frame.pixels.size() != static_cast<std::size_t>(width) * height) {
        throw std::invalid_argument("pixel count does not match the frame size");
    }
}

inline void validate_frames(const Frame& previous, const Frame& current) {
    validate_size(current.width, current.height);
    validate_frame(previous, current.width, current.height);
    validate_frame(current, current.width, current.height);
}

}  // namespace mfs
