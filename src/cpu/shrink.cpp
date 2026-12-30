#include "mfs/shrink.hpp"

#include <cstdint>

#include "../validate.hpp"

namespace mfs {

// The reference version: clarity and correctness matter more than speed.
Frame shrink_cpu(const Frame& frame, int factor) {
    validate_shrink(frame.width, frame.height, factor);
    validate_frame(frame, frame.width, frame.height);

    Frame small(shrunken_side(frame.width, factor), shrunken_side(frame.height, factor));
    const std::uint32_t count = factor * factor;
    for (int y = 0; y < small.height; y++) {
        for (int x = 0; x < small.width; x++) {
            std::uint32_t sum = 0;
            for (int row = 0; row < factor; row++) {
                for (int col = 0; col < factor; col++) {
                    sum += frame.at(x * factor + col, y * factor + row);
                }
            }
            // adding half of count first rounds to the nearest
            small.at(x, y) = static_cast<std::uint8_t>((sum + count / 2) / count);
        }
    }
    return small;
}

}  // namespace mfs
