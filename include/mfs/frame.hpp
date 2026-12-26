#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace mfs {

// A grayscale image: one byte per pixel, stored row by row from the top-left.
// 0 is black and 255 is white.
struct Frame {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> pixels;

    Frame() = default;

    Frame(int frame_width, int frame_height, std::uint8_t fill = 0)
        : width(frame_width), height(frame_height) {
        if (frame_width <= 0 || frame_height <= 0) {
            throw std::invalid_argument("frame sides must be positive");
        }
        pixels.assign(static_cast<std::size_t>(frame_width) * frame_height, fill);
    }

    // x counts right from the left edge; y counts down from the top edge.
    std::uint8_t at(int x, int y) const { return pixels[index(x, y)]; }
    std::uint8_t& at(int x, int y) { return pixels[index(x, y)]; }

private:
    std::size_t index(int x, int y) const { return static_cast<std::size_t>(y) * width + x; }
};

}  // namespace mfs
