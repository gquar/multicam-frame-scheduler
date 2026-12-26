#pragma once

#include <cstddef>
#include <stdexcept>

#include "mfs/block_matching.hpp"

namespace mfs {

// Enforces the input rules documented in block_matching.hpp.
inline void validate_frames(const Frame& previous, const Frame& current) {
    if (previous.width != current.width || previous.height != current.height) {
        throw std::invalid_argument("frames must be the same size");
    }
    if (current.width <= 0 || current.height <= 0) {
        throw std::invalid_argument("frames must not be empty");
    }
    if (current.width % kBlockSize != 0 || current.height % kBlockSize != 0) {
        throw std::invalid_argument("frame sides must be divisible by the block size");
    }
    const auto expected = static_cast<std::size_t>(current.width) * current.height;
    if (previous.pixels.size() != expected || current.pixels.size() != expected) {
        throw std::invalid_argument("pixel count does not match the frame size");
    }
}

}  // namespace mfs
