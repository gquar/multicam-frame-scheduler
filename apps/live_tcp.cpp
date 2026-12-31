// Runs the scheduler in real time on pictures that cameras send over TCP. Each camera has
// a thread that receives and decodes its pictures. The detector is a stand-in that takes
// as long as the real one did. runtime/live_tcp.py starts this and the cameras.
//
//   mfs_live_tcp TIMES CAMERAS LIMIT_MS MOTION_MS USUAL_MS RESERVE_MS OUTPUT
//
// TIMES has the time of each detection, in order. The first line printed is the port that
// the cameras must connect to. The first camera faces the direction of travel. The folder
// OUTPUT gets the files results, trace, pictures, delays and failures.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "live_files.hpp"
#include "mfs/jpeg.hpp"
#include "mfs/runtime.hpp"
#include "mfs/tcp_feed.hpp"

namespace {

// Adler-32, a short number that almost surely changes if any byte does. Python has it too.
std::uint32_t checksum(const std::vector<std::uint8_t>& bytes) {
    std::uint32_t a = 1;
    std::uint32_t b = 0;
    for (const std::uint8_t byte : bytes) {
        a = (a + byte) % 65521;
        b = (b + a) % 65521;
    }
    return b << 16 | a;
}

struct Received {
    double captured_ms = 0;
    std::uint32_t checksum = 0;
    int width = 0;
    int height = 0;
    double decode_ms = 0;
};

int run(const std::vector<std::string>& args) {
    const std::vector<double> detect_ms = mfs::apps::read_lines(args[0]).at(0);
    const int camera_count = std::stoi(args[1]);
    std::vector<mfs::CameraState> cameras(camera_count);
    for (mfs::CameraState& camera : cameras) {
        camera.limit_ms = std::stod(args[2]);
    }
    cameras.at(0).situation.in_travel_direction = true;
    const double motion_ms = std::stod(args[3]);
    const mfs::Plan plan{std::stod(args[4]), std::stod(args[5])};
    const std::string output = args[6] + "/";

    mfs::Listener listener;
    std::printf("%d\n", listener.port());
    std::fflush(stdout);

    // Each camera's thread only uses its own list, so they need no lock.
    std::vector<std::vector<Received>> received(camera_count);
    mfs::TcpFeed feed(listener, camera_count, [&](mfs::PictureMessage&& message) {
        const auto start = std::chrono::steady_clock::now();
        const mfs::ColorPicture picture = mfs::decode_jpeg(message.jpeg);
        const std::chrono::duration<double, std::milli> took =
            std::chrono::steady_clock::now() - start;
        received[message.camera].push_back({message.captured_ms, checksum(message.jpeg),
                                            picture.width, picture.height, took.count()});
    });

    std::size_t turn = 0;
    const mfs::LiveReport report = mfs::run_live(
        feed, cameras, plan,
        [&](const mfs::FrameInfo&, const std::vector<mfs::FrameInfo>& new_frames) {
            mfs::apps::wait_exactly(detect_ms.at(turn++) +
                                    static_cast<double>(new_frames.size()) * motion_ms);
            return std::vector<double>{};
        });

    std::ofstream pictures(output + "pictures");
    pictures << "camera,captured_ms,checksum,width,height,decode_ms\n";
    pictures.precision(12);
    for (int camera = 0; camera < camera_count; camera++) {
        for (const Received& each : received[camera]) {
            pictures << camera << ',' << each.captured_ms << ',' << each.checksum << ','
                     << each.width << ',' << each.height << ',' << each.decode_ms << '\n';
        }
    }
    std::ofstream delays(output + "delays");
    for (const double delay_ms : report.delivery_ms) {
        delays << delay_ms << '\n';
    }
    std::ofstream failures(output + "failures");
    for (const std::string& failure : report.failures) {
        failures << failure << '\n';
    }
    pictures.close();
    delays.close();
    failures.close();
    if (!pictures || !delays || !failures) {
        throw std::runtime_error("can't write the output");
    }
    mfs::apps::write_report(report, plan, output + "results", output + "trace");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr, "see the top of apps/live_tcp.cpp for how to use this\n");
        return 2;
    }
    try {
        return run({argv + 1, argv + argc});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "stopped: %s\n", error.what());
        return 1;
    }
}
