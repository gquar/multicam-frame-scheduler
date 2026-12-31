#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "mfs/runtime.hpp"
#include "mfs/trace.hpp"

// What the live programs read and write. runtime/live.py is on the other side.
namespace mfs::apps {

inline std::vector<std::vector<double>> read_lines(const std::string& path) {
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
inline void wait_exactly(double ms) {
    using Clock = std::chrono::steady_clock;
    const auto end = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                        std::chrono::duration<double, std::milli>(ms));
    std::this_thread::sleep_until(end - std::chrono::milliseconds(8));
    while (Clock::now() < end) {
    }
}

// Writes the results and the trace, and prints a summary for runtime/live.py.
inline void write_report(const LiveReport& report, const std::optional<Plan>& plan,
                         const std::string& results_path, const std::string& trace_path) {
    std::ofstream results(results_path);
    results << "camera,captured_ms,started_ms,finished_ms,handover_ms\n";
    results.precision(12);
    for (const LiveResult& result : report.results) {
        results << result.frame.camera << ',' << result.frame.captured_ms << ','
                << result.started_ms << ',' << result.finished_ms << ',' << result.handover_ms
                << '\n';
    }
    std::ofstream trace(trace_path);
    write_trace(trace, report.decisions, plan);
    results.close();
    trace.close();
    if (!results || !trace) {
        throw std::runtime_error("can't write the output");
    }
    std::vector<double> delivery_ms = report.delivery_ms;
    std::sort(delivery_ms.begin(), delivery_ms.end());
    const double middle_ms = delivery_ms.empty() ? 0 : delivery_ms[delivery_ms.size() / 2];
    std::printf("%d %d %.3f\n", report.produced, report.skipped, middle_ms);
}

}  // namespace mfs::apps
