#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mfs/motion.hpp"
#include "mfs/scheduler.hpp"
#include "mfs/shrink.hpp"
#include "mfs/torch_detector.hpp"

// Motion estimation and detection for the live programs, and the files about them that
// runtime/live_gpu.py reads.
namespace mfs::apps {

constexpr int kShrink = 2;

inline double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

#if defined(MFS_ENABLE_CUDA)
constexpr bool kUseCuda = true;
using MotionEstimator = CudaShrunkMotionEstimator;
#else
constexpr bool kUseCuda = false;

class MotionEstimator {
public:
    MotionEstimator(int, int, int factor) : factor_(factor) {}

    std::optional<MotionField> add_frame(const Frame& frame) {
        Frame small = shrink_cpu(frame, factor_);
        std::optional<MotionField> field;
        if (previous_.has_value()) {
            field = match_blocks_cpu(*previous_, small);
        }
        previous_ = std::move(small);
        return field;
    }

private:
    int factor_;
    std::optional<Frame> previous_;
};
#endif

struct Picture {
    std::vector<std::uint8_t> rgb;
    Frame gray;
};

struct PictureSize {
    int width = 0;
    int height = 0;
};

struct Turn {
    double motion_ms = 0;
    double detect_ms = 0;
    std::vector<FrameInfo> new_frames;
    std::vector<double> moved;  // for each new frame
    std::vector<Detection> detections;
};

// What happens on the GPU in one run. Starts without any earlier frames.
class GpuWork {
public:
    // Finds a frame's picture and keeps it until the GPU is done with it.
    using FindPicture = std::function<std::shared_ptr<const Picture>(const FrameInfo&)>;

    GpuWork(const std::vector<PictureSize>& sizes, FindPicture find_picture,
            TorchDetector& detector)
        : find_picture_(std::move(find_picture)), detector_(detector) {
        for (const PictureSize& size : sizes) {
            estimators_.emplace_back(size.width, size.height, kShrink);
        }
    }

    const Turn& process(const FrameInfo& frame, const std::vector<FrameInfo>& new_frames) {
        Turn& turn = turns_.emplace_back();
        turn.new_frames = new_frames;
        const auto start = std::chrono::steady_clock::now();
        for (const FrameInfo& each : new_frames) {
            const std::optional<MotionField> field =
                estimators_[each.camera].add_frame(find_picture_(each)->gray);
            // Nothing to compare the first frame with, so it isn't known to be still.
            turn.moved.push_back(field.has_value() ? moved_share(*field) : 1.0);
        }
        turn.motion_ms = ms_since(start);

        const std::shared_ptr<const Picture> picture = find_picture_(frame);
        const auto detect_start = std::chrono::steady_clock::now();
        turn.detections =
            detector_.detect(picture->rgb.data(), picture->gray.width, picture->gray.height);
        turn.detect_ms = ms_since(detect_start);
        return turn;
    }

    const std::vector<Turn>& turns() const { return turns_; }

private:
    FindPicture find_picture_;
    TorchDetector& detector_;
    std::vector<MotionEstimator> estimators_;
    std::vector<Turn> turns_;
};

inline void write_turns(const std::vector<Turn>& turns, const std::string& path) {
    std::ofstream boxes(path + ".boxes");
    boxes << "turn,motion_ms,detect_ms,class_id,score,left,top,right,bottom\n";
    std::ofstream moved(path + ".moved");
    moved << "turn,camera,captured_ms,share\n";
    moved.precision(std::numeric_limits<double>::max_digits10);  // so nothing is rounded
    for (std::size_t i = 0; i < turns.size(); i++) {
        const Turn& turn = turns[i];
        for (std::size_t n = 0; n < turn.new_frames.size(); n++) {
            const FrameInfo& frame = turn.new_frames[n];
            moved << i << ',' << frame.camera << ',' << frame.captured_ms << ',' << turn.moved[n]
                  << '\n';
        }
        const auto start_row = [&]() -> std::ostream& {
            return boxes << i << ',' << turn.motion_ms << ',' << turn.detect_ms << ',';
        };
        for (const Detection& each : turn.detections) {
            start_row() << each.class_id << ',' << each.score << ',' << each.left << ',' << each.top
                        << ',' << each.right << ',' << each.bottom << '\n';
        }
        if (turn.detections.empty()) {
            start_row() << ",,,,,\n";
        }
    }
    boxes.close();
    moved.close();
    if (!boxes || !moved) {
        throw std::runtime_error("can't write to " + path);
    }
}

}  // namespace mfs::apps
