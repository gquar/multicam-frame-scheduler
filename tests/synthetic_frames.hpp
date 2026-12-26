#pragma once

#include <cstdint>
#include <random>

#include "mfs/frame.hpp"

// Images whose correct motion is known in advance.
namespace mfs::testing {

// Random pixels. The same seed gives the same image on every machine.
inline Frame make_noise(int width, int height, std::uint32_t seed) {
    Frame frame(width, height);
    std::mt19937 random(seed);
    for (auto& pixel : frame.pixels) {
        pixel = static_cast<std::uint8_t>(random() & 0xFFU);
    }
    return frame;
}

// Moves the contents of `source` by (dx, dy). Areas uncovered by the move are
// filled with new noise, as if fresh scenery came into view.
inline Frame shift(const Frame& source, int dx, int dy, std::uint32_t fill_seed) {
    Frame result = make_noise(source.width, source.height, fill_seed);
    for (int y = 0; y < source.height; ++y) {
        for (int x = 0; x < source.width; ++x) {
            const int from_x = x - dx;
            const int from_y = y - dy;
            const bool inside =
                from_x >= 0 && from_x < source.width && from_y >= 0 && from_y < source.height;
            if (inside) {
                result.at(x, y) = source.at(from_x, from_y);
            }
        }
    }
    return result;
}

// Repeating vertical stripes, moved right by `offset` pixels.
inline Frame make_stripes(int width, int height, int period, int offset) {
    Frame frame(width, height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int phase = ((x - offset) % period + period) % period;
            frame.at(x, y) = static_cast<std::uint8_t>(phase * 255 / period);
        }
    }
    return frame;
}

}  // namespace mfs::testing
