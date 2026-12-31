#pragma once

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "mfs/scheduler.hpp"

namespace mfs {

struct LiveResult {
    FrameInfo frame;
    double started_ms = 0;
    double finished_ms = 0;
    // From when there was a frame to run and nothing running, until this one started.
    double handover_ms = 0;
};

struct LiveReport {
    std::vector<LiveResult> results;
    std::vector<Decision> decisions;  // one for each result
    std::vector<double> delivery_ms;  // how late each frame reached the scheduler
    int produced = 0;
    int skipped = 0;
    std::vector<std::string> failures;  // cameras that stopped early, and why
};

// Where frames come from: a recording, or cameras on a network.
class FrameFeed {
public:
    virtual ~FrameFeed() = default;

    // Called once, before the first frame is asked for. All times count from start.
    virtual void start(std::chrono::steady_clock::time_point start) = 0;
    // Waits for this camera's next frame and returns when it was captured, or nothing if
    // there are no more. Each camera has its own thread that calls this. If it throws,
    // that camera is done and the others continue.
    virtual std::optional<double> next(int camera) = 0;
    // Makes every next() that is waiting return or throw soon.
    virtual void stop() = 0;
};

// Processes one frame and returns when it is done. new_frames has every frame that
// arrived since the last call, in order, since each needs motion estimation.
//
// Returns how much of each new frame's picture moved, from 0 to 1, in the same order.
// The next choice uses it, see motion_urgency. Returns nothing if motion shouldn't count.
using Detector = std::function<std::vector<double>(const FrameInfo& frame,
                                                   const std::vector<FrameInfo>& new_frames)>;

// Runs in real time: one thread per camera waits for its frames, while the calling thread
// picks the next frame and runs the detector on it. Returns after the last frame has been
// delivered and processed.
//
// cameras and plan are the same as for Scheduler. If the detector throws, every camera
// thread is stopped and the exception is passed on.
LiveReport run_live(FrameFeed& feed, std::vector<CameraState> cameras, std::optional<Plan> plan,
                    const Detector& detector);

// The same for a recording, with the times of each camera's frames.
LiveReport run_live(const std::vector<std::vector<double>>& frames_ms,
                    std::vector<CameraState> cameras, std::optional<Plan> plan,
                    const Detector& detector);

}  // namespace mfs
