#pragma once

#include <optional>
#include <vector>

// Decides which camera's frame the GPU should process next. These are the rules of
// simulator/scheduler.py, and both must make the same choice in the same situation.
// All times are in milliseconds since the run started.
namespace mfs {

// Which picture it is, without the pixels.
struct FrameInfo {
    int camera = 0;
    double captured_ms = 0;
};

// Why a camera might matter more than the others right now.
struct Situation {
    bool in_travel_direction = false;
    bool signal_on = false;  // the turn signal on this camera's side
    double motion = 0;       // share of the picture that moved, or 0 while the car drives
};

struct CameraState {
    double limit_ms = 0;  // longest allowed time between results
    double last_result_ms = 0;
    std::optional<double> newest_ms;  // when the waiting frame was captured, if there is one
    Situation situation;
    std::optional<double> signal_limit_ms;  // replaces limit_ms while signaling, if shorter

    double deadline_ms() const;  // when the next result is due
};

// How long one frame usually takes on the GPU, and the time held back in case one
// is very slow.
struct Plan {
    double usual_ms = 0;
    double reserve_ms = 0;
};

// The camera with a waiting frame that is closest to its limit. The first one wins a tie.
std::optional<int> choose_camera(const std::vector<CameraState>& cameras, double now_ms);

// The most urgent camera with a waiting frame, if every other one could still meet its
// limit after it. Otherwise the same as choose_camera.
std::optional<int> choose_camera_with_urgency(const std::vector<CameraState>& cameras,
                                              double now_ms, const Plan& plan);

// Everything that went into one choice, so that it can be checked later.
struct Decision {
    double now_ms = 0;
    std::vector<CameraState> cameras;
    int chosen = 0;
};

// Keeps each camera's newest frame and picks the next one. Not safe to use from
// several threads at once: see runtime.hpp.
class Scheduler {
public:
    // Without a plan, no camera is urgent and only the limits count.
    Scheduler(std::vector<CameraState> cameras, std::optional<Plan> plan);

    void add_frame(const FrameInfo& frame);  // replaces an older waiting frame
    std::optional<Decision> next(double now_ms);
    void finished(int camera, double now_ms);
    void set_motion(const std::vector<double>& motion);  // one for each camera

    bool has_waiting() const;
    int skipped() const { return skipped_; }

private:
    std::vector<CameraState> cameras_;
    std::optional<Plan> plan_;
    int skipped_ = 0;
};

}  // namespace mfs
