// Times block matching on one 1280x720 frame pair.
//
// These are whole-call times. For the CUDA version that includes copying data to
// and from the GPU, so they are not kernel times. The step-by-step lines after it
// show how that time is divided.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

#include "../tests/synthetic_frames.hpp"
#include "mfs/block_matching.hpp"

namespace {

using Matcher = mfs::MotionField (*)(const mfs::Frame&, const mfs::Frame&);

double time_once_ms(Matcher matcher, const mfs::Frame& previous, const mfs::Frame& current) {
    const auto start = std::chrono::steady_clock::now();
    const mfs::MotionField field = matcher(previous, current);
    const auto stop = std::chrono::steady_clock::now();
    if (field.vectors.empty()) {
        std::fprintf(stderr, "warning: empty result\n");
    }
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

void report(const char* name, Matcher matcher, int warmups, int runs) {
    const mfs::Frame previous = mfs::testing::make_noise(1280, 720, 1);
    const mfs::Frame current = mfs::testing::shift(previous, 5, 3, 2);

    for (int i = 0; i < warmups; ++i) {
        time_once_ms(matcher, previous, current);
    }
    std::vector<double> times;
    for (int i = 0; i < runs; ++i) {
        times.push_back(time_once_ms(matcher, previous, current));
    }
    std::sort(times.begin(), times.end());
    const std::size_t last = times.size() - 1;
    std::printf("%-6s runs=%d  median=%.3f ms  p95=%.3f ms  max=%.3f ms\n", name, runs,
                times[last / 2], times[last * 95 / 100], times[last]);
}

#if defined(MFS_ENABLE_CUDA)
double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) / 2];
}

void report_steps(int warmups, int runs) {
    const mfs::Frame previous = mfs::testing::make_noise(1280, 720, 1);
    const mfs::Frame current = mfs::testing::shift(previous, 5, 3, 2);

    std::vector<mfs::CudaTimings> timings(warmups + runs);
    for (mfs::CudaTimings& timing : timings) {
        mfs::match_blocks_cuda_timed(previous, current, timing);
    }
    timings.erase(timings.begin(), timings.begin() + warmups);

    const auto print_step = [&](const char* name, double mfs::CudaTimings::* step) {
        std::vector<double> values;
        for (const mfs::CudaTimings& timing : timings) {
            values.push_back(timing.*step);
        }
        std::printf("  %-10s median=%.3f ms\n", name, median(values));
    };
    std::printf("cuda steps, runs=%d\n", runs);
    print_step("prepare", &mfs::CudaTimings::prepare_ms);
    print_step("reserve", &mfs::CudaTimings::reserve_ms);
    print_step("copy in", &mfs::CudaTimings::copy_in_ms);
    print_step("kernel", &mfs::CudaTimings::kernel_ms);
    print_step("copy out", &mfs::CudaTimings::copy_out_ms);
    print_step("release", &mfs::CudaTimings::release_ms);
    print_step("unpack", &mfs::CudaTimings::unpack_ms);
}
#endif

}  // namespace

int main() {
    try {
        report("cpu", mfs::match_blocks_cpu, 1, 5);
#if defined(MFS_ENABLE_CUDA)
        report("cuda", mfs::match_blocks_cuda, 5, 50);
        report_steps(5, 50);
#endif
    } catch (const std::exception& error) {
        std::fprintf(stderr, "benchmark stopped: %s\n", error.what());
        return 1;
    }
    return 0;
}
