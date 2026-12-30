#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "mfs/block_matching.hpp"

namespace mfs::bench {

// Runs match() once and returns how long it took.
template <typename Match>
double time_once_ms(Match match) {
    const auto start = std::chrono::steady_clock::now();
    const MotionField field = match();
    const auto stop = std::chrono::steady_clock::now();
    if (field.vectors.empty()) {
        std::fprintf(stderr, "warning: empty result\n");
    }
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

inline double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) / 2];
}

inline void print_times(const char* name, std::vector<double> times) {
    std::sort(times.begin(), times.end());
    const std::size_t last = times.size() - 1;
    std::printf("%-11s runs=%zu  median=%.3f ms  p95=%.3f ms  max=%.3f ms\n", name, times.size(),
                times[last / 2], times[last * 95 / 100], times[last]);
}

}  // namespace mfs::bench
