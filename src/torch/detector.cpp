#include <ATen/ATen.h>
#include <c10/core/GradMode.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <tuple>

#include "mfs/torch_detector.hpp"

namespace mfs {

// The same values as in detector/detectors.py.
constexpr int kInputSize = 640;
constexpr int kMaxObjects = 300;
constexpr float kMinScore = 0.3F;

class TorchDetector::State {
public:
    State(const std::string& package, bool use_cuda)
        : device_(use_cuda ? at::kCUDA : at::kCPU), model_(package) {}

    std::vector<Detection> detect(const std::uint8_t* rgb, int width, int height) {
        const c10::NoGradGuard no_training;

        // from_blob doesn't copy, and to() only reads, so removing const is safe
        const at::Tensor frame =
            at::from_blob(const_cast<std::uint8_t*>(rgb), {height, width, 3}, at::kByte)
                .to(device_);
        const at::Tensor image = frame.permute({2, 0, 1}).unsqueeze(0).to(at::kFloat).div(255);
        // antialiased, like the Python version
        const at::Tensor input =
            at::_upsample_bilinear2d_aa(image, {kInputSize, kInputSize}, false).contiguous();

        const std::vector<at::Tensor> output = model_.run({input});
        const at::Tensor all_scores = output.at(0)[0].sigmoid();
        const std::int64_t class_count = all_scores.size(1);
        const auto [scores, index] = all_scores.flatten().topk(kMaxObjects);
        const at::Tensor boxes = output.at(1)[0].index_select(0, index.div(class_count, "floor"));

        // one copy back to the CPU for everything, which also waits for the GPU
        const at::Tensor rows =
            at::cat({scores.unsqueeze(1), index.remainder(class_count).unsqueeze(1).to(at::kFloat),
                     boxes},
                    1)
                .to(at::kFloat)
                .cpu()
                .contiguous();

        std::vector<Detection> detections;
        const float* row = rows.const_data_ptr<float>();
        for (int i = 0; i < kMaxObjects; i++, row += 6) {
            if (row[0] <= kMinScore) {
                break;  // topk puts the best first
            }
            // boxes are center x, center y, width, height, as shares of the picture
            const float half_width = row[4] / 2;
            const float half_height = row[5] / 2;
            detections.push_back({static_cast<int>(row[1]), row[0], (row[2] - half_width) * width,
                                  (row[3] - half_height) * height, (row[2] + half_width) * width,
                                  (row[3] + half_height) * height});
        }
        return detections;
    }

private:
    at::Device device_;
    torch::inductor::AOTIModelPackageLoader model_;
};

TorchDetector::TorchDetector(const std::string& package, bool use_cuda)
    : state_(std::make_unique<State>(package, use_cuda)) {}

TorchDetector::~TorchDetector() = default;

std::vector<Detection> TorchDetector::detect(const std::uint8_t* rgb, int width, int height) {
    return state_->detect(rgb, width, height);
}

}  // namespace mfs
