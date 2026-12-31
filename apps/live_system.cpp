// Runs everything together in real time: cameras that send JPEGs over TCP, decoding,
// motion estimation, the scheduler and the detector. runtime/live_system.py starts this
// and the cameras, and checks the output.
//
//   mfs_live_system SIZES MODEL LIMIT_MS USUAL_MS RESERVE_MS OUTPUT
//
// SIZES has one line per camera with its pictures' width and height. MODEL comes from
// detector/export.py. USUAL_MS and RESERVE_MS are the plan. The first line printed is the
// port that the cameras must connect to, once the GPU has warmed up. The first camera
// faces the direction of travel. The folder OUTPUT gets the files run.results, run.trace,
// run.boxes, run.moved, delays and failures.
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
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpu_work.hpp"
#include "live_files.hpp"
#include "mfs/jpeg.hpp"
#include "mfs/runtime.hpp"
#include "mfs/tcp_feed.hpp"
#include "mfs/torch_detector.hpp"

namespace {

using mfs::apps::Picture;
using mfs::apps::PictureSize;

constexpr int kWarmups = 30;  // the first runs are slower

// The same weights as Pillow uses, so that Python gets the same gray.
mfs::Frame to_gray(const mfs::ColorPicture& color) {
    mfs::Frame gray(color.width, color.height);
    const std::uint8_t* rgb = color.rgb.data();
    for (std::uint8_t& pixel : gray.pixels) {
        pixel = static_cast<std::uint8_t>(
            (rgb[0] * 19595U + rgb[1] * 38470U + rgb[2] * 7471U + 32768U) >> 16);
        rgb += 3;
    }
    return gray;
}

// The decoded pictures that are still needed. Camera threads add them and the GPU's thread
// takes them, so a lock protects the list. The pictures themselves never change.
class PictureStore {
public:
    explicit PictureStore(int cameras) : pictures_(cameras) {}

    void add(const mfs::FrameInfo& frame, std::shared_ptr<const Picture> picture) {
        const std::lock_guard<std::mutex> lock(mutex_);
        pictures_[frame.camera][frame.captured_ms] = std::move(picture);
        most_ = std::max(most_, ++count_);
    }

    std::shared_ptr<const Picture> find(const mfs::FrameInfo& frame) const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return pictures_[frame.camera].at(frame.captured_ms);
    }

    // The scheduler only ever picks a camera's newest frame, so once the motion in a frame
    // is known, nobody needs the older ones.
    void forget_before(const mfs::FrameInfo& frame) {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::map<double, std::shared_ptr<const Picture>>& pictures = pictures_[frame.camera];
        const auto end = pictures.lower_bound(frame.captured_ms);
        count_ -= static_cast<int>(std::distance(pictures.begin(), end));
        pictures.erase(pictures.begin(), end);
    }

    int most() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return most_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<std::map<double, std::shared_ptr<const Picture>>> pictures_;  // by camera, time
    int count_ = 0;
    int most_ = 0;
};

void warm_up(const std::vector<PictureSize>& sizes, mfs::TorchDetector& detector) {
    std::vector<std::shared_ptr<const Picture>> blank;
    for (const PictureSize& size : sizes) {
        const auto picture = std::make_shared<Picture>();
        picture->gray = mfs::Frame(size.width, size.height);
        picture->rgb.resize(3 * picture->gray.pixels.size());
        blank.push_back(picture);
    }
    mfs::apps::GpuWork work(
        sizes, [&](const mfs::FrameInfo& frame) { return blank[frame.camera]; }, detector);
    for (int i = 0; i < kWarmups; i++) {
        const mfs::FrameInfo frame{i % static_cast<int>(sizes.size()), 0};
        work.process(frame, {frame});
    }
}

int run(const std::vector<std::string>& args) {
    std::vector<PictureSize> sizes;
    for (const std::vector<double>& line : mfs::apps::read_lines(args[0])) {
        sizes.push_back({static_cast<int>(line.at(0)), static_cast<int>(line.at(1))});
    }
    const int camera_count = static_cast<int>(sizes.size());
    std::vector<mfs::CameraState> cameras(camera_count);
    for (mfs::CameraState& camera : cameras) {
        camera.limit_ms = std::stod(args[2]);
    }
    cameras.at(0).situation.in_travel_direction = true;
    const mfs::Plan plan{std::stod(args[3]), std::stod(args[4])};
    const std::string output = args[5] + "/";

    mfs::TorchDetector detector(args[1], mfs::apps::kUseCuda);
    warm_up(sizes, detector);
    PictureStore store(camera_count);
    mfs::apps::GpuWork work(
        sizes, [&](const mfs::FrameInfo& frame) { return store.find(frame); }, detector);

    mfs::Listener listener;
    std::printf("%d\n", listener.port());
    std::fflush(stdout);

    // Each camera's thread only uses its own list, so they need no lock.
    std::vector<std::vector<double>> decode_ms(camera_count);
    mfs::TcpFeed feed(listener, camera_count, [&](mfs::PictureMessage&& message) {
        const auto start = std::chrono::steady_clock::now();
        mfs::ColorPicture color = mfs::decode_jpeg(message.jpeg);
        const PictureSize& expected = sizes[message.camera];
        if (color.width != expected.width || color.height != expected.height) {
            throw std::runtime_error("a picture has another size than the camera's others");
        }
        const auto picture = std::make_shared<Picture>();
        picture->gray = to_gray(color);
        picture->rgb = std::move(color.rgb);
        store.add({message.camera, message.captured_ms}, picture);
        decode_ms[message.camera].push_back(mfs::apps::ms_since(start));
    });

    const mfs::LiveReport report = mfs::run_live(
        feed, cameras, plan,
        [&](const mfs::FrameInfo& frame, const std::vector<mfs::FrameInfo>& new_frames) {
            const std::vector<double>& moved = work.process(frame, new_frames).moved;
            for (const mfs::FrameInfo& each : new_frames) {
                store.forget_before(each);
            }
            return moved;
        });

    std::ofstream delays(output + "delays");
    delays << "# the most pictures kept at once\n" << store.most() << "\n# decoding (ms)\n";
    for (const std::vector<double>& camera : decode_ms) {
        for (const double ms : camera) {
            delays << ms << '\n';
        }
    }
    delays << "# from capture to decoded (ms)\n";
    for (const double ms : report.delivery_ms) {
        delays << ms << '\n';
    }
    std::ofstream failures(output + "failures");
    for (const std::string& failure : report.failures) {
        failures << failure << '\n';
    }
    delays.close();
    failures.close();
    if (!delays || !failures) {
        throw std::runtime_error("can't write the output");
    }
    mfs::apps::write_turns(work.turns(), output + "run");
    mfs::apps::write_report(report, plan, output + "run.results", output + "run.trace");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "see the top of apps/live_system.cpp for how to use this\n");
        return 2;
    }
    try {
        return run({argv + 1, argv + argc});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "stopped: %s\n", error.what());
        return 1;
    }
}
