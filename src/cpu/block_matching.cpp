#include "mfs/block_matching.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "../validate.hpp"
#include "mfs/sad.hpp"

namespace mfs {

// Calculate score by comparing the corresponding offset pixels between frames
std::uint32_t block_score(const Frame& current, int current_x, int current_y, const Frame& previous,
                          int previous_x, int previous_y) {
    std::uint32_t total = 0;

    for (int y = 0; y < kBlockSize; y++) {
        for (int x = 0; x < kBlockSize; x++) {
            // pixel values
            std::uint8_t prev_p = previous.at(previous_x + x, previous_y + y);
            std::uint8_t curr_p = current.at(current_x + x, current_y + y);

            // score is derived by total sum within the block
            total += absolute_difference(prev_p, curr_p);
        }
    }

    return total;
}

// Squared length of a motion; enough for comparing which is shorter
int squared_length(int dx, int dy) { return dx * dx + dy * dy; }

// Find the motion whose block in the previous frame best matches this current block
MotionVector find_best_motion(const Frame& previous, const Frame& current, int block_x,
                              int block_y) {
    // start with the worst possible score, so any real score beats it
    MotionVector best{0, 0, std::numeric_limits<std::uint32_t>::max()};
    int bestlen = 0;

    for (int dy = kMotionMin; dy <= kMotionMax; dy++) {
        for (int dx = kMotionMin; dx <= kMotionMax; dx++) {
            // where the block was before it moved by (dx, dy)
            int previous_x = block_x - dx;
            int previous_y = block_y - dy;

            // skip positions outside the previous frame
            if (previous_x + kBlockSize - 1 >= previous.width || previous_x < 0 ||
                previous_y + kBlockSize - 1 >= previous.height || previous_y < 0) {
                continue;
            }

            std::uint32_t score =
                block_score(current, block_x, block_y, previous, previous_x, previous_y);

            if (score < best.score || (score == best.score && squared_length(dx, dy) < bestlen)) {
                best.dx = static_cast<std::int16_t>(dx);
                best.dy = static_cast<std::int16_t>(dy);
                best.score = score;
                bestlen = squared_length(dy, dx);
            }
        }
    }

    return best;
}

// The reference version: clarity and correctness matter more than speed.
MotionField match_blocks_cpu(const Frame& previous, const Frame& current) {
    validate_frames(previous, current);
    int blocks_x = current.width / kBlockSize;
    int blocks_y = current.height / kBlockSize;

    MotionField field;
    field.blocks_x = blocks_x;
    field.blocks_y = blocks_y;

    for (int row = 0; row < blocks_y; row++) {
        for (int col = 0; col < blocks_x; col++) {
            int block_x = col * kBlockSize;
            int block_y = row * kBlockSize;
            field.vectors.push_back(find_best_motion(previous, current, block_x, block_y));
        }
    }

    return field;
}

}  // namespace mfs
