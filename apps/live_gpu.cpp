// Runs the whole system in real time: camera threads, motion estimation, the scheduler
// and the detector. runtime/live_gpu.py prepares the input and checks the output.
//
//   mfs_live_gpu FRAMES SIZES PICTURES MODEL LIMIT_MS USUAL_MS RESERVE_MS RESULTS TRACE BOXES
//
// FRAMES has one line per camera with its frame times, and SIZES one with its pictures'
// width and height. PICTURES has the pictures themselves, camera by camera: first the
// colors (3 bytes per pixel), then the same picture in gray (1 byte per pixel). MODEL
// comes from detector/export.py. USUAL_MS and RESERVE_MS are the plan, or "-" for no
// urgency. The first camera faces the direction of travel.
//
// Without CUDA there is no motion estimation. That is only for trying the program out.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "live_files.hpp"
#include "mfs/runtime.hpp"
#include "mfs/shrink.hpp"
#include "mfs/torch_detector.hpp"

namespace {

constexpr int kWarmups = 30;  // the first runs are slower

struct Picture {
    std::vector<std::uint8_t> rgb;
    mfs::Frame gray;
};

struct CameraPictures {
    std::vector<double> times_ms;
    std::vector<Picture> pictures;

    const Picture& taken_at(double time_ms) const {
        const auto found = std::lower_bound(times_ms.begin(), times_ms.end(), time_ms);
        return pictures.at(found - times_ms.begin());
    }
};

std::vector<CameraPictures> read_pictures(const std::vector<std::vector<double>>& frames_ms,
                                          const std::string& sizes_path,
                                          const std::string& pictures_path) {
    const std::vector<std::vector<double>> sizes = mfs::apps::read_lines(sizes_path);
    std::ifstream file(pictures_path, std::ios::binary);
    std::vector<CameraPictures> cameras(frames_ms.size());
    for (std::size_t i = 0; i < cameras.size(); i++) {
        const int width = static_cast<int>(sizes.at(i).at(0));
        const int height = static_cast<int>(sizes.at(i).at(1));
        cameras[i].times_ms = frames_ms[i];
        for (std::size_t n = 0; n < frames_ms[i].size(); n++) {
            Picture& picture = cameras[i].pictures.emplace_back();
            picture.gray = mfs::Frame(width, height);
            picture.rgb.resize(3 * picture.gray.pixels.size());
            for (std::vector<std::uint8_t>* pixels : {&picture.rgb, &picture.gray.pixels}) {
                file.read(reinterpret_cast<char*>(pixels->data()),
                          static_cast<std::streamsize>(pixels->size()));
            }
        }
    }
    if (!file) {
        throw std::runtime_error("there are too few pictures in " + pictures_path);
    }
    return cameras;
}

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

struct Turn {
    double motion_ms = 0;
    double detect_ms = 0;
    std::vector<mfs::Detection> detections;
};

int run(const std::vector<std::string>& args) {
    const std::vector<std::vector<double>> frames_ms = mfs::apps::read_lines(args[0]);
    const std::vector<CameraPictures> cameras = read_pictures(frames_ms, args[1], args[2]);
    std::optional<mfs::Plan> plan;
    if (args[5] != "-") {
        plan = mfs::Plan{std::stod(args[5]), std::stod(args[6])};
    }
    std::vector<mfs::CameraState> states(cameras.size());
    for (mfs::CameraState& state : states) {
        state.limit_ms = std::stod(args[4]);
    }
    states.at(0).situation.in_travel_direction = true;

#if defined(MFS_ENABLE_CUDA)
    constexpr bool kUseCuda = true;
    constexpr int kShrink = 2;
    std::vector<mfs::CudaShrunkMotionEstimator> estimators;
    for (const CameraPictures& camera : cameras) {
        const mfs::Frame& first = camera.pictures.at(0).gray;
        estimators.emplace_back(first.width, first.height, kShrink);
    }
#else
    constexpr bool kUseCuda = false;
#endif
    mfs::TorchDetector detector(args[3], kUseCuda);

    std::vector<Turn> turns;
    const auto process = [&](const mfs::FrameInfo& frame,
                             const std::vector<mfs::FrameInfo>& new_frames) {
        Turn& turn = turns.emplace_back();
        const auto start = std::chrono::steady_clock::now();
#if defined(MFS_ENABLE_CUDA)
        // The motion is only computed so far. It doesn't change what is urgent yet.
        for (const mfs::FrameInfo& each : new_frames) {
            estimators[each.camera].add_frame(cameras[each.camera].taken_at(each.captured_ms).gray);
        }
#else
        (void)new_frames;
#endif
        turn.motion_ms = ms_since(start);

        const Picture& picture = cameras[frame.camera].taken_at(frame.captured_ms);
        const auto detect_start = std::chrono::steady_clock::now();
        turn.detections =
            detector.detect(picture.rgb.data(), picture.gray.width, picture.gray.height);
        turn.detect_ms = ms_since(detect_start);
    };

    for (int i = 0; i < kWarmups; i++) {
        const int camera = i % static_cast<int>(cameras.size());
        const mfs::FrameInfo frame{camera, cameras[camera].times_ms.at(0)};
        process(frame, {frame});
    }
    turns.clear();

    const mfs::LiveReport report = mfs::run_live(frames_ms, states, plan, process);

    std::ofstream boxes(args[9]);
    boxes << "turn,motion_ms,detect_ms,class_id,score,left,top,right,bottom\n";
    for (std::size_t i = 0; i < turns.size(); i++) {
        const Turn& turn = turns[i];
        const auto start_row = [&]() -> std::ostream& {
            return boxes << i << ',' << turn.motion_ms << ',' << turn.detect_ms << ',';
        };
        for (const mfs::Detection& each : turn.detections) {
            start_row() << each.class_id << ',' << each.score << ',' << each.left << ',' << each.top
                        << ',' << each.right << ',' << each.bottom << '\n';
        }
        if (turn.detections.empty()) {
            start_row() << ",,,,,\n";
        }
    }
    boxes.close();
    if (!boxes) {
        throw std::runtime_error("can't write the boxes");
    }
    mfs::apps::write_report(report, plan, args[7], args[8]);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 11) {
        std::fprintf(stderr, "see the top of apps/live_gpu.cpp for how to use this\n");
        return 2;
    }
    try {
        return run({argv + 1, argv + argc});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "stopped: %s\n", error.what());
        return 1;
    }
}
