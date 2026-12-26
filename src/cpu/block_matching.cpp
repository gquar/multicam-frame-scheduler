#include "mfs/block_matching.hpp"

#include <stdexcept>

#include "../validate.hpp"
#include "mfs/sad.hpp"

namespace mfs {

// The reference version: clarity and correctness matter more than speed.
MotionField match_blocks_cpu(const Frame& previous, const Frame& current) {
    validate_frames(previous, current);

    // STUB: not implemented.
    throw std::runtime_error("match_blocks_cpu is not implemented yet");
}

}  // namespace mfs
