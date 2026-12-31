#include "mfs/jpeg.hpp"

#include <turbojpeg.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace mfs {

ColorPicture decode_jpeg(const std::vector<std::uint8_t>& jpeg) {
    struct Destroy {
        void operator()(void* decoder) const { tjDestroy(decoder); }
    };
    // One per thread, kept for its next picture, because they can't be shared.
    thread_local const std::unique_ptr<void, Destroy> decoder(tjInitDecompress());
    const auto check = [](int result) {
        if (result != 0) {
            throw std::runtime_error(std::string("can't decode a picture: ") +
                                     tjGetErrorStr2(decoder.get()));
        }
    };

    ColorPicture picture;
    const auto size = static_cast<unsigned long>(jpeg.size());
    int color_detail = 0;
    int color_space = 0;
    check(tjDecompressHeader3(decoder.get(), jpeg.data(), size, &picture.width, &picture.height,
                              &color_detail, &color_space));
    picture.rgb.resize(std::size_t{3} * picture.width * picture.height);
    check(tjDecompress2(decoder.get(), jpeg.data(), size, picture.rgb.data(), picture.width, 0,
                        picture.height, TJPF_RGB, TJFLAG_STOPONWARNING));
    return picture;
}

}  // namespace mfs
