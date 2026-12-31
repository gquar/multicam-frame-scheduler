// Runs the whole system in real time: camera threads, motion estimation, the scheduler
// and the detector. runtime/live_gpu.py prepares the input and checks the output.
//
//   mfs_live_gpu FRAMES SIZES MODEL LIMIT_MS USUAL_MS RESERVE_MS REPEATS OUTPUT < PICTURES
//
// FRAMES has one line per camera with its frame times, and SIZES one with its pictures'
// width and height. PICTURES are the pictures themselves, camera by camera: first the
// colors (3 bytes per pixel), then the same picture in gray (1 byte per pixel). MODEL
// comes from detector/export.py. USUAL_MS and RESERVE_MS are the plan. The first camera
// faces the direction of travel.
//
// Runs three policies, REPEATS times each: "newest" has no urgency, "urgent" favors the
// first camera, and "motion" also favors cameras that see motion. All do the same motion
// estimation. The folder OUTPUT gets four files per run, such as motion-0.results,
// .trace, .boxes and .moved.
//
// Without CUDA, motion estimation runs on the CPU. That is far too slow to keep up, and
// only for trying the program out.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "live_files.hpp"
#include "mfs/motion.hpp"
#include "mfs/runtime.hpp"
#include "mfs/shrink.hpp"
#include "mfs/torch_detector.hpp"

namespace {

constexpr int kShrink = 2;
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
                                          const std::string& sizes_path, std::istream& input) {
    const std::vector<std::vector<double>> sizes = mfs::apps::read_lines(sizes_path);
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
                input.read(reinterpret_cast<char*>(pixels->data()),
                           static_cast<std::streamsize>(pixels->size()));
            }
        }
    }
    if (!input) {
        throw std::runtime_error("there are too few pictures");
    }
    return cameras;
}

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

#if defined(MFS_ENABLE_CUDA)
constexpr bool kUseCuda = true;
using MotionEstimator = mfs::CudaShrunkMotionEstimator;
#else
constexpr bool kUseCuda = false;

class MotionEstimator {
public:
    MotionEstimator(int, int, int factor) : factor_(factor) {}

    std::optional<mfs::MotionField> add_frame(const mfs::Frame& frame) {
        mfs::Frame small = mfs::shrink_cpu(frame, factor_);
        std::optional<mfs::MotionField> field;
        if (previous_.has_value()) {
            field = mfs::match_blocks_cpu(*previous_, small);
        }
        previous_ = std::move(small);
        return field;
    }

private:
    int factor_;
    std::optional<mfs::Frame> previous_;
};
#endif

struct Turn {
    double motion_ms = 0;
    double detect_ms = 0;
    std::vector<mfs::FrameInfo> new_frames;
    std::vector<double> moved;  // for each new frame
    std::vector<mfs::Detection> detections;
};

// What happens on the GPU in one run. Starts without any earlier frames.
class GpuWork {
public:
    GpuWork(const std::vector<CameraPictures>& cameras, mfs::TorchDetector& detector)
        : cameras_(cameras), detector_(detector) {
        for (const CameraPictures& camera : cameras) {
            const mfs::Frame& first = camera.pictures.at(0).gray;
            estimators_.emplace_back(first.width, first.height, kShrink);
        }
    }

    const Turn& process(const mfs::FrameInfo& frame,
                        const std::vector<mfs::FrameInfo>& new_frames) {
        Turn& turn = turns_.emplace_back();
        turn.new_frames = new_frames;
        const auto start = std::chrono::steady_clock::now();
        for (const mfs::FrameInfo& each : new_frames) {
            const std::optional<mfs::MotionField> field = estimators_[each.camera].add_frame(
                cameras_[each.camera].taken_at(each.captured_ms).gray);
            // Nothing to compare the first frame with, so it isn't known to be still.
            turn.moved.push_back(field.has_value() ? mfs::moved_share(*field) : 1.0);
        }
        turn.motion_ms = ms_since(start);

        const Picture& picture = cameras_[frame.camera].taken_at(frame.captured_ms);
        const auto detect_start = std::chrono::steady_clock::now();
        turn.detections =
            detector_.detect(picture.rgb.data(), picture.gray.width, picture.gray.height);
        turn.detect_ms = ms_since(detect_start);
        return turn;
    }

    const std::vector<Turn>& turns() const { return turns_; }

private:
    const std::vector<CameraPictures>& cameras_;
    mfs::TorchDetector& detector_;
    std::vector<MotionEstimator> estimators_;
    std::vector<Turn> turns_;
};

void write_turns(const std::vector<Turn>& turns, const std::string& path) {
    std::ofstream boxes(path + ".boxes");
    boxes << "turn,motion_ms,detect_ms,class_id,score,left,top,right,bottom\n";
    std::ofstream moved(path + ".moved");
    moved << "turn,camera,captured_ms,share\n";
    moved.precision(std::numeric_limits<double>::max_digits10);  // so nothing is rounded
    for (std::size_t i = 0; i < turns.size(); i++) {
        const Turn& turn = turns[i];
        for (std::size_t n = 0; n < turn.new_frames.size(); n++) {
            const mfs::FrameInfo& frame = turn.new_frames[n];
            moved << i << ',' << frame.camera << ',' << frame.captured_ms << ',' << turn.moved[n]
                  << '\n';
        }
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
    moved.close();
    if (!boxes || !moved) {
        throw std::runtime_error("can't write to " + path);
    }
}

int run(const std::vector<std::string>& args) {
    const std::vector<std::vector<double>> frames_ms = mfs::apps::read_lines(args[0]);
    std::ios::sync_with_stdio(false);  // reads much faster
    const std::vector<CameraPictures> cameras = read_pictures(frames_ms, args[1], std::cin);
    std::vector<mfs::CameraState> states(cameras.size());
    for (mfs::CameraState& state : states) {
        state.limit_ms = std::stod(args[3]);
    }
    states.at(0).situation.in_travel_direction = true;
    const mfs::Plan plan{std::stod(args[4]), std::stod(args[5])};

    mfs::TorchDetector detector(args[2], kUseCuda);
    GpuWork warmup(cameras, detector);
    for (int i = 0; i < kWarmups; i++) {
        const int camera = i % static_cast<int>(cameras.size());
        const mfs::FrameInfo frame{camera, cameras[camera].times_ms.at(0)};
        warmup.process(frame, {frame});
    }

    const int repeats = std::stoi(args[6]);
    for (int repeat = 0; repeat < repeats; repeat++) {
        for (const std::string policy : {"newest", "urgent", "motion"}) {
            const std::optional<mfs::Plan> used_plan =
                policy == "newest" ? std::nullopt : std::optional(plan);
            GpuWork work(cameras, detector);
            const mfs::LiveReport report = mfs::run_live(
                frames_ms, states, used_plan,
                [&](const mfs::FrameInfo& frame, const std::vector<mfs::FrameInfo>& new_frames) {
                    const Turn& turn = work.process(frame, new_frames);
                    return policy == "motion" ? turn.moved : std::vector<double>{};
                });
            const std::string path = args[7] + "/" + policy + "-" + std::to_string(repeat);
            write_turns(work.turns(), path);
            mfs::apps::write_report(report, used_plan, path + ".results", path + ".trace");
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 9) {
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
