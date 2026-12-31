#include "mfs/jpeg.hpp"

#include <csetjmp>
#include <cstddef>
#include <stdexcept>
#include <string>

// clang-format off
#include <cstdio>  // jpeglib.h needs it first
#include <jpeglib.h>
// clang-format on

namespace mfs {

namespace {

constexpr std::size_t kMaxPixels = 64 * 1024 * 1024;  // a small file can claim any size

struct ErrorHandler {
    jpeg_error_mgr base;  // must come first: libjpeg only knows about this part
    std::jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
};

// libjpeg is a C library, so an exception must not pass through it. Instead, this jumps
// straight back to setjmp below.
void stop_decoding(j_common_ptr info) {
    auto* handler = reinterpret_cast<ErrorHandler*>(info->err);
    handler->base.format_message(info, handler->message);
    std::longjmp(handler->jump, 1);
}

void print_nothing(j_common_ptr) {}

// Returns false if this isn't a whole JPEG. A jump doesn't clean up C++ objects, so this
// function must not have any of its own.
bool decode(const std::vector<std::uint8_t>& jpeg, ColorPicture& picture, ErrorHandler& handler) {
    jpeg_decompress_struct info{};
    info.err = jpeg_std_error(&handler.base);
    handler.base.error_exit = stop_decoding;
    handler.base.output_message = print_nothing;
    handler.message[0] = '\0';
    if (setjmp(handler.jump) != 0) {  // an error jumps back to here
        jpeg_destroy_decompress(&info);
        return false;
    }
    jpeg_create_decompress(&info);
    jpeg_mem_src(&info, const_cast<unsigned char*>(jpeg.data()),
                 static_cast<unsigned long>(jpeg.size()));
    jpeg_read_header(&info, TRUE);
    if (std::size_t{info.image_width} * info.image_height > kMaxPixels) {
        std::snprintf(handler.message, sizeof(handler.message), "it is too large");
        jpeg_destroy_decompress(&info);
        return false;
    }
    info.out_color_space = JCS_RGB;
    jpeg_start_decompress(&info);
    picture.width = static_cast<int>(info.output_width);
    picture.height = static_cast<int>(info.output_height);
    const std::size_t row_size = std::size_t{3} * info.output_width;
    picture.rgb.resize(row_size * info.output_height);
    while (info.output_scanline < info.output_height) {
        JSAMPROW row = picture.rgb.data() + row_size * info.output_scanline;
        jpeg_read_scanlines(&info, &row, 1);
    }
    jpeg_finish_decompress(&info);
    // A picture that ends early is only a warning, and the rest would be gray.
    const bool whole = handler.base.num_warnings == 0;
    if (!whole) {
        handler.base.format_message(reinterpret_cast<j_common_ptr>(&info), handler.message);
    }
    jpeg_destroy_decompress(&info);
    return whole;
}

}  // namespace

ColorPicture decode_jpeg(const std::vector<std::uint8_t>& jpeg) {
    ColorPicture picture;
    ErrorHandler handler;
    if (!decode(jpeg, picture, handler)) {
        throw std::runtime_error(std::string("can't decode a picture: ") + handler.message);
    }
    return picture;
}

}  // namespace mfs
