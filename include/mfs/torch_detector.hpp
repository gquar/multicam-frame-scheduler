#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mfs {

struct Detection {
    int class_id = 0;  // the position in the model's list of names
    float score = 0;
    float left = 0, top = 0, right = 0, bottom = 0;  // in pixels of the picture
};

// Finds objects with a model that detector/export.py compiled. Gives the same boxes as
// detector/detectors.py, apart from rounding. Available only when built with
// MFS_ENABLE_TORCH. Use it from one thread at a time.
class TorchDetector {
public:
    // Throws an exception if the package can't be loaded on this device.
    TorchDetector(const std::string& package, bool use_cuda);
    ~TorchDetector();

    TorchDetector(const TorchDetector&) = delete;
    TorchDetector& operator=(const TorchDetector&) = delete;

    // rgb has 3 bytes per pixel, row by row from the top-left. Returns when the boxes
    // are in CPU memory, so the GPU is free again.
    std::vector<Detection> detect(const std::uint8_t* rgb, int width, int height);

private:
    class State;  // defined in the source file, so this header needs no PyTorch
    std::unique_ptr<State> state_;
};

}  // namespace mfs
