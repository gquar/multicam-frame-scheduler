#pragma once

#include <cstdint>
#include <vector>

namespace mfs {

struct ColorPicture {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> rgb;  // 3 bytes per pixel, row by row from the top-left
};

// Available only when built with libjpeg-turbo. Can be used from several threads at once.
// Throws std::runtime_error if this isn't a whole JPEG.
ColorPicture decode_jpeg(const std::vector<std::uint8_t>& jpeg);

}  // namespace mfs
