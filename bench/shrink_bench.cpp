// Times motion estimation on 2048x1550 frames, with and without shrinking them
// first. That is the size of most Argoverse 2 pictures.
//
// These are whole-call times, from a frame in CPU memory to motion vectors in CPU
// memory. The step-by-step lines show how that time is divided.

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <functional>
#include <vector>

#include "../tests/synthetic_frames.hpp"
#include "mfs/block_matching.hpp"
#include "mfs/shrink.hpp"
#include "timing.hpp"

namespace {

constexpr int kWidth = 2048;
constexpr int kHeight = 1550;
constexpr int kFactor = 2;

struct FramePair {
    mfs::Frame previous;
    mfs::Frame current;

    FramePair(int width, int height)
        : previous(mfs::testing::make_noise(width, height, 1)),
          current(mfs::testing::shift(previous, 10, 6, 2)) {}
};

void report_cpu(const FramePair& frames, int warmups, int runs) {
    std::vector<double> times;
    for (int i = 0; i < warmups + runs; ++i) {
        const double ms = mfs::bench::time_once_ms([&] {
            return mfs::match_blocks_cpu(mfs::shrink_cpu(frames.previous, kFactor),
                                         mfs::shrink_cpu(frames.current, kFactor));
        });
        if (i >= warmups) {
            times.push_back(ms);
        }
    }
    mfs::bench::print_times("cpu", times);
}

#if defined(MFS_ENABLE_CUDA)
struct CudaRuns {
    const char* name;
    std::function<mfs::MotionField(bool)> run;  // true for the current frame
    std::function<mfs::ShrinkTimings(bool)> run_timed;
    std::vector<double> whole_calls;
    std::vector<mfs::ShrinkTimings> steps;
};

// Takes turns between the ways, so that a change in the GPU's clock speed affects
// all of them. The two frames also take turns, so every call compares the same pair.
void report_cuda(const FramePair& frames, int warmups, int runs) {
    // the earlier benchmark's size, for comparison
    const FramePair small(1280, 720);
    mfs::CudaMotionEstimator small_estimator(1280, 720);

    // block matching needs whole blocks, so drop the last 14 rows
    constexpr int kTrimmedHeight = mfs::shrunken_side(kHeight, 1);
    const FramePair trimmed(kWidth, kTrimmedHeight);
    mfs::CudaMotionEstimator full_estimator(kWidth, kTrimmedHeight);

    mfs::CudaMotionEstimator cpu_shrunk_estimator(mfs::shrunken_side(kWidth, kFactor),
                                                  mfs::shrunken_side(kHeight, kFactor));
    mfs::CudaShrunkMotionEstimator gpu_shrunk_estimator(kWidth, kHeight, kFactor);

    const auto pick = [](const FramePair& pair, bool current) -> const mfs::Frame& {
        return current ? pair.current : pair.previous;
    };
    small_estimator.add_frame(small.previous);
    full_estimator.add_frame(trimmed.previous);
    cpu_shrunk_estimator.add_frame(mfs::shrink_cpu(frames.previous, kFactor));
    gpu_shrunk_estimator.add_frame(frames.previous);

    CudaRuns ways[] = {
        {"1280x720",
         [&](bool current) { return small_estimator.add_frame(pick(small, current)).value(); },
         [&](bool current) {
             mfs::ShrinkTimings timings;
             small_estimator.add_frame_timed(pick(small, current), timings.motion);
             return timings;
         },
         {},
         {}},
        {"full size",
         [&](bool current) { return full_estimator.add_frame(pick(trimmed, current)).value(); },
         [&](bool current) {
             mfs::ShrinkTimings timings;
             full_estimator.add_frame_timed(pick(trimmed, current), timings.motion);
             return timings;
         },
         {},
         {}},
        {"cpu shrink",
         [&](bool current) {
             return cpu_shrunk_estimator.add_frame(mfs::shrink_cpu(pick(frames, current), kFactor))
                 .value();
         },
         [&](bool current) {
             mfs::ShrinkTimings timings;
             const auto start = std::chrono::steady_clock::now();
             const mfs::Frame shrunken = mfs::shrink_cpu(pick(frames, current), kFactor);
             const auto stop = std::chrono::steady_clock::now();
             timings.shrink_ms = std::chrono::duration<double, std::milli>(stop - start).count();
             cpu_shrunk_estimator.add_frame_timed(shrunken, timings.motion);
             return timings;
         },
         {},
         {}},
        {"gpu shrink",
         [&](bool current) {
             return gpu_shrunk_estimator.add_frame(pick(frames, current)).value();
         },
         [&](bool current) {
             mfs::ShrinkTimings timings;
             gpu_shrunk_estimator.add_frame_timed(pick(frames, current), timings);
             return timings;
         },
         {},
         {}},
    };

    bool current = true;
    for (int i = 0; i < warmups + runs; ++i) {
        for (CudaRuns& way : ways) {
            const double ms = mfs::bench::time_once_ms([&] { return way.run(current); });
            if (i >= warmups) {
                way.whole_calls.push_back(ms);
            }
        }
        current = !current;
    }
    for (int i = 0; i < warmups + runs; ++i) {
        for (CudaRuns& way : ways) {
            const mfs::ShrinkTimings timings = way.run_timed(current);
            if (i >= warmups) {
                way.steps.push_back(timings);
            }
        }
        current = !current;
    }

    for (const CudaRuns& way : ways) {
        mfs::bench::print_times(way.name, way.whole_calls);
    }
    std::printf("cuda step medians in ms, runs=%d\n  %-9s", runs, "");
    for (const CudaRuns& way : ways) {
        std::printf(" %10s", way.name);
    }
    std::printf("\n");
    const auto print_step = [&](const char* name, auto step) {
        std::printf("  %-9s", name);
        for (const CudaRuns& way : ways) {
            std::vector<double> values;
            for (const mfs::ShrinkTimings& timings : way.steps) {
                values.push_back(step(timings));
            }
            std::printf(" %10.3f", mfs::bench::median(values));
        }
        std::printf("\n");
    };
    using Timings = mfs::ShrinkTimings;
    print_step("shrink", [](const Timings& t) { return t.shrink_ms; });
    print_step("copy in", [](const Timings& t) { return t.motion.copy_in_ms; });
    print_step("kernel", [](const Timings& t) { return t.motion.kernel_ms; });
    print_step("copy out", [](const Timings& t) { return t.motion.copy_out_ms; });
    print_step("unpack", [](const Timings& t) { return t.motion.unpack_ms; });
}
#endif

}  // namespace

int main() {
    try {
        const FramePair frames(kWidth, kHeight);
        report_cpu(frames, 1, 5);
#if defined(MFS_ENABLE_CUDA)
        report_cuda(frames, 10, 200);
#endif
    } catch (const std::exception& error) {
        std::fprintf(stderr, "benchmark stopped: %s\n", error.what());
        return 1;
    }
    return 0;
}
