#include <stdexcept>

#include "../validate.hpp"
#include "mfs/block_matching.hpp"
#include "mfs/sad.hpp"

namespace mfs {

MotionField match_blocks_cuda(const Frame& previous, const Frame& current) {
    validate_frames(previous, current);

    // STUB: not implemented.
    throw std::runtime_error("match_blocks_cuda is not implemented yet");
}

}  // namespace mfs
