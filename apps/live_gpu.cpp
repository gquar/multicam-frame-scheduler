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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu_work.hpp"
#include "live_files.hpp"
#include "mfs/runtime.hpp"
#include "mfs/torch_detector.hpp"

namespace {

using mfs::apps::GpuWork;
using mfs::apps::Picture;
using mfs::apps::Turn;

constexpr int kWarmups = 30;  // the first runs are slower

struct CameraPictures {
    std::vector<double> times_ms;
    std::vector<std::shared_ptr<const Picture>> pictures;

    std::shared_ptr<const Picture> taken_at(double time_ms) const {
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
            const auto picture = std::make_shared<Picture>();
            picture->gray = mfs::Frame(width, height);
            picture->rgb.resize(3 * picture->gray.pixels.size());
            for (std::vector<std::uint8_t>* pixels : {&picture->rgb, &picture->gray.pixels}) {
                input.read(reinterpret_cast<char*>(pixels->data()),
                           static_cast<std::streamsize>(pixels->size()));
            }
            cameras[i].pictures.push_back(picture);
        }
    }
    if (!input) {
        throw std::runtime_error("there are too few pictures");
    }
    return cameras;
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

    mfs::TorchDetector detector(args[2], mfs::apps::kUseCuda);
    std::vector<mfs::apps::PictureSize> sizes;
    for (const CameraPictures& camera : cameras) {
        const mfs::Frame& first = camera.pictures.at(0)->gray;
        sizes.push_back({first.width, first.height});
    }
    const auto find_picture = [&](const mfs::FrameInfo& frame) {
        return cameras[frame.camera].taken_at(frame.captured_ms);
    };
    GpuWork warmup(sizes, find_picture, detector);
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
            GpuWork work(sizes, find_picture, detector);
            const mfs::LiveReport report = mfs::run_live(
                frames_ms, states, used_plan,
                [&](const mfs::FrameInfo& frame, const std::vector<mfs::FrameInfo>& new_frames) {
                    const Turn& turn = work.process(frame, new_frames);
                    return policy == "motion" ? turn.moved : std::vector<double>{};
                });
            const std::string path = args[7] + "/" + policy + "-" + std::to_string(repeat);
            mfs::apps::write_turns(work.turns(), path);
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
