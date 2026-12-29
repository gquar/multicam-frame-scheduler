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

// The frame pair that every version is timed on.
struct FramePair {
    mfs::Frame previous = mfs::testing::make_noise(1280, 720, 1);
    mfs::Frame current = mfs::testing::shift(previous, 5, 3, 2);
};

// Runs match() once and returns how long it took.
template <typename Match>
double time_once_ms(Match match) {
    const auto start = std::chrono::steady_clock::now();
    const mfs::MotionField field = match();
    const auto stop = std::chrono::steady_clock::now();
    if (field.vectors.empty()) {
        std::fprintf(stderr, "warning: empty result\n");
    }
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

void print_times(const char* name, std::vector<double> times) {
    std::sort(times.begin(), times.end());
    const std::size_t last = times.size() - 1;
    std::printf("%-11s runs=%zu  median=%.3f ms  p95=%.3f ms  max=%.3f ms\n", name, times.size(),
                times[last / 2], times[last * 95 / 100], times[last]);
}

void report_cpu(const FramePair& frames, int warmups, int runs) {
    std::vector<double> times;
    for (int i = 0; i < warmups + runs; ++i) {
        const double ms =
            time_once_ms([&] { return mfs::match_blocks_cpu(frames.previous, frames.current); });
        if (i >= warmups) {
            times.push_back(ms);
        }
    }
    print_times("cpu", times);
}

#if defined(MFS_ENABLE_CUDA)
struct CudaRuns {
    const char* name;
    mfs::CudaVersion version;
    std::vector<double> whole_calls;
    std::vector<mfs::CudaTimings> steps;
};

double median_step(const std::vector<mfs::CudaTimings>& timings, double mfs::CudaTimings::* step) {
    std::vector<double> values;
    for (const mfs::CudaTimings& timing : timings) {
        values.push_back(timing.*step);
    }
    std::sort(values.begin(), values.end());
    return values[(values.size() - 1) / 2];
}

// Alternates between the versions, so that a change in the GPU's clock speed
// affects all of them.
void report_cuda(const FramePair& frames, int warmups, int runs) {
    CudaRuns versions[] = {
        {"cuda global", mfs::CudaVersion::kGlobalMemory, {}, {}},
        {"cuda shared", mfs::CudaVersion::kSharedMemory, {}, {}},
        {"cuda packed", mfs::CudaVersion::kPackedPixels, {}, {}},
    };

    // The packed kernel again, but keeping its memory and the previous frame on the
    // GPU. The two frames take turns, so every call compares the same pair.
    CudaRuns reused = {"cuda reused", mfs::CudaVersion::kPackedPixels, {}, {}};
    mfs::CudaMotionEstimator estimator(frames.current.width, frames.current.height, reused.version);
    estimator.add_frame(frames.previous);
    bool current_is_next = true;
    const auto next_frame = [&]() -> const mfs::Frame& {
        const mfs::Frame& frame = current_is_next ? frames.current : frames.previous;
        current_is_next = !current_is_next;
        return frame;
    };

    for (int i = 0; i < warmups + runs; ++i) {
        for (CudaRuns& each : versions) {
            const double ms = time_once_ms([&] {
                return mfs::match_blocks_cuda(frames.previous, frames.current, each.version);
            });
            if (i >= warmups) {
                each.whole_calls.push_back(ms);
            }
        }
        const mfs::Frame& frame = next_frame();
        const double ms = time_once_ms([&] { return estimator.add_frame(frame).value(); });
        if (i >= warmups) {
            reused.whole_calls.push_back(ms);
        }
    }
    for (int i = 0; i < warmups + runs; ++i) {
        for (CudaRuns& each : versions) {
            mfs::CudaTimings timings;
            mfs::match_blocks_cuda_timed(frames.previous, frames.current, timings, each.version);
            if (i >= warmups) {
                each.steps.push_back(timings);
            }
        }
        mfs::CudaTimings timings;
        estimator.add_frame_timed(next_frame(), timings);
        if (i >= warmups) {
            reused.steps.push_back(timings);
        }
    }

    for (const CudaRuns& each : versions) {
        print_times(each.name, each.whole_calls);
    }
    print_times(reused.name, reused.whole_calls);

    const auto print_step = [&](const char* name, double mfs::CudaTimings::* step) {
        std::printf("  %-9s %8.3f %8.3f %8.3f %8.3f\n", name, median_step(versions[0].steps, step),
                    median_step(versions[1].steps, step), median_step(versions[2].steps, step),
                    median_step(reused.steps, step));
    };
    std::printf("cuda step medians in ms, runs=%d\n", runs);
    std::printf("  %-9s %8s %8s %8s %8s\n", "", "global", "shared", "packed", "reused");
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
        const FramePair frames;
        report_cpu(frames, 1, 5);
#if defined(MFS_ENABLE_CUDA)
        report_cuda(frames, 5, 50);
#endif
    } catch (const std::exception& error) {
        std::fprintf(stderr, "benchmark stopped: %s\n", error.what());
        return 1;
    }
    return 0;
}
