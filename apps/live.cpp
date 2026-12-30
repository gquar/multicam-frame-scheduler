// Runs the scheduler in real time on recorded frame times, with a stand-in for the
// detector that takes as long as the real one did. runtime/live.py prepares the input
// and checks the output.
//
//   mfs_live FRAMES TIMES LIMIT_MS MOTION_MS USUAL_MS RESERVE_MS RESULTS TRACE
//
// FRAMES has one line per camera with its frame times. TIMES has the time of each
// detection, in order. USUAL_MS and RESERVE_MS are the plan, or "-" for no urgency.
// The first camera faces the direction of travel.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mfs/runtime.hpp"
#include "mfs/trace.hpp"

namespace {

std::vector<std::vector<double>> read_lines(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("can't read " + path);
    }
    std::vector<std::vector<double>> lines;
    for (std::string line; std::getline(file, line);) {
        std::istringstream words(line);
        std::vector<double>& values = lines.emplace_back();
        for (double value; words >> value;) {
            values.push_back(value);
        }
    }
    return lines;
}

// Sleeping can end several milliseconds late on macOS, so stay awake for the last eight.
// A real detector would keep the thread waiting for the GPU instead.
void wait_exactly(double ms) {
    using Clock = std::chrono::steady_clock;
    const auto end = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                        std::chrono::duration<double, std::milli>(ms));
    std::this_thread::sleep_until(end - std::chrono::milliseconds(8));
    while (Clock::now() < end) {
    }
}

int run(const std::vector<std::string>& args) {
    const std::vector<std::vector<double>> frames_ms = read_lines(args[0]);
    const std::vector<double> detect_ms = read_lines(args[1]).at(0);
    const double limit_ms = std::stod(args[2]);
    const double motion_ms = std::stod(args[3]);
    std::optional<mfs::Plan> plan;
    if (args[4] != "-") {
        plan = mfs::Plan{std::stod(args[4]), std::stod(args[5])};
    }

    std::vector<mfs::CameraState> cameras(frames_ms.size());
    for (mfs::CameraState& camera : cameras) {
        camera.limit_ms = limit_ms;
    }
    cameras.at(0).situation.in_travel_direction = true;

    std::size_t turn = 0;
    const mfs::LiveReport report =
        mfs::run_live(frames_ms, cameras, plan, [&](const mfs::FrameInfo&, int new_frames) {
            wait_exactly(detect_ms.at(turn++) + new_frames * motion_ms);
        });

    std::ofstream results(args[6]);
    results << "camera,captured_ms,started_ms,finished_ms,handover_ms\n";
    results.precision(12);
    for (const mfs::LiveResult& result : report.results) {
        results << result.frame.camera << ',' << result.frame.captured_ms << ','
                << result.started_ms << ',' << result.finished_ms << ',' << result.handover_ms
                << '\n';
    }
    std::ofstream trace(args[7]);
    mfs::write_trace(trace, report.decisions, plan);
    results.close();
    trace.close();
    if (!results || !trace) {
        throw std::runtime_error("can't write the output");
    }
    std::vector<double> delivery_ms = report.delivery_ms;
    std::sort(delivery_ms.begin(), delivery_ms.end());
    const double middle_ms = delivery_ms.empty() ? 0 : delivery_ms[delivery_ms.size() / 2];
    std::printf("%d %d %.3f\n", report.produced, report.skipped, middle_ms);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 9) {
        std::fprintf(stderr, "see the top of apps/live.cpp for how to use this\n");
        return 2;
    }
    try {
        return run({argv + 1, argv + argc});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "stopped: %s\n", error.what());
        return 1;
    }
}
