#include "mfs/jpeg.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <vector>

// clang-format off
#include <cstdio>  // jpeglib.h needs it first
#include <jpeglib.h>
// clang-format on

namespace mfs {
namespace {

using Bytes = std::vector<std::uint8_t>;

// A JPEG of one color.
Bytes make_jpeg(int width, int height, std::uint8_t red, std::uint8_t green, std::uint8_t blue) {
    jpeg_compress_struct info;
    jpeg_error_mgr errors;
    info.err = jpeg_std_error(&errors);
    jpeg_create_compress(&info);
    unsigned char* output = nullptr;
    unsigned long size = 0;
    jpeg_mem_dest(&info, &output, &size);
    info.image_width = static_cast<JDIMENSION>(width);
    info.image_height = static_cast<JDIMENSION>(height);
    info.input_components = 3;
    info.in_color_space = JCS_RGB;
    jpeg_set_defaults(&info);
    jpeg_start_compress(&info, TRUE);
    Bytes row;
    for (int x = 0; x < width; ++x) {
        row.insert(row.end(), {red, green, blue});
    }
    while (info.next_scanline < info.image_height) {
        JSAMPROW rows = row.data();
        jpeg_write_scanlines(&info, &rows, 1);
    }
    jpeg_finish_compress(&info);
    jpeg_destroy_compress(&info);
    const Bytes bytes(output, output + size);
    std::free(output);
    return bytes;
}

TEST(Jpeg, DecodesSizeAndColor) {
    const ColorPicture picture = decode_jpeg(make_jpeg(50, 30, 200, 100, 20));
    EXPECT_EQ(picture.width, 50);
    EXPECT_EQ(picture.height, 30);
    ASSERT_EQ(picture.rgb.size(), 50U * 30 * 3);
    EXPECT_NEAR(picture.rgb[0], 200, 3);
    EXPECT_NEAR(picture.rgb[1], 100, 3);
    EXPECT_NEAR(picture.rgb[2], 20, 3);
}

TEST(Jpeg, RejectsWhatIsNotAWholePicture) {
    const Bytes good = make_jpeg(400, 300, 200, 100, 20);
    EXPECT_THROW(decode_jpeg({}), std::runtime_error);
    EXPECT_THROW(decode_jpeg({1, 2, 3, 4}), std::runtime_error);
    EXPECT_THROW(decode_jpeg(Bytes(good.begin(), good.begin() + 20)), std::runtime_error);
    EXPECT_THROW(decode_jpeg(Bytes(good.begin(), good.end() - 40)), std::runtime_error);
    EXPECT_NO_THROW(decode_jpeg(good));  // an error leaves nothing behind
}

TEST(Jpeg, RejectsASmallFileThatClaimsAHugePicture) {
    Bytes huge = make_jpeg(16, 16, 0, 0, 0);
    for (std::size_t i = 0; i + 8 < huge.size(); ++i) {
        if (huge[i] == 0xFF && huge[i + 1] == 0xC0) {  // the part with height and width
            huge[i + 5] = huge[i + 6] = huge[i + 7] = huge[i + 8] = 0xF0;
        }
    }
    EXPECT_THROW(decode_jpeg(huge), std::runtime_error);
}

}  // namespace
}  // namespace mfs
