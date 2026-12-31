#include "mfs/scheduler.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <tuple>
#include <utility>

namespace mfs {

double CameraState::deadline_ms() const {
    double limit = limit_ms;
    if (situation.signal_on && signal_limit_ms.has_value()) {
        limit = std::min(limit, *signal_limit_ms);
    }
    return last_result_ms + limit;
}

std::optional<int> choose_camera(const std::vector<CameraState>& cameras, double now_ms) {
    std::optional<int> best;
    double best_time_left = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < cameras.size(); i++) {
        if (!cameras[i].newest_ms.has_value()) {
            continue;
        }
        const double time_left = cameras[i].deadline_ms() - now_ms;  // negative if late
        if (time_left < best_time_left) {
            best = static_cast<int>(i);
            best_time_left = time_left;
        }
    }
    return best;
}

namespace {

// Direction of travel first, then turn signal, then motion. Equal cameras share the
// spare time, because the one closest to its limit wins.
std::optional<int> choose_most_urgent(const std::vector<CameraState>& cameras) {
    const auto rank = [](const CameraState& camera) {
        return std::make_tuple(camera.situation.in_travel_direction, camera.situation.signal_on,
                               camera.situation.motion, -camera.deadline_ms());
    };
    std::optional<int> best;
    for (std::size_t i = 0; i < cameras.size(); i++) {
        if (cameras[i].newest_ms.has_value() &&
            (!best.has_value() || rank(cameras[i]) > rank(cameras[*best]))) {
            best = static_cast<int>(i);
        }
    }
    return best;
}

// Could every other camera still meet its limit if `first` ran now, and then the
// others, closest to its limit first? Leaves out cameras that would be late even if
// their frame arrived now: saving time can't help them.
bool has_spare_time(const std::vector<CameraState>& cameras, int first, double now_ms,
                    const Plan& plan) {
    std::vector<double> deadlines;
    for (std::size_t i = 0; i < cameras.size(); i++) {
        const double deadline = cameras[i].deadline_ms();
        const bool can_be_on_time =
            cameras[i].newest_ms.has_value() || now_ms + plan.usual_ms <= deadline;
        if (static_cast<int>(i) != first && can_be_on_time) {
            deadlines.push_back(deadline);
        }
    }
    std::sort(deadlines.begin(), deadlines.end());

    double finish_ms = now_ms + plan.reserve_ms + plan.usual_ms;  // when `first` is done, at worst
    for (const double deadline : deadlines) {
        finish_ms += plan.usual_ms;
        if (finish_ms > deadline) {
            return false;
        }
    }
    return true;
}

}  // namespace

std::optional<int> choose_camera_with_urgency(const std::vector<CameraState>& cameras,
                                              double now_ms, const Plan& plan) {
    const std::optional<int> urgent = choose_most_urgent(cameras);
    if (urgent.has_value() && has_spare_time(cameras, *urgent, now_ms, plan)) {
        return urgent;
    }
    return choose_camera(cameras, now_ms);
}

Scheduler::Scheduler(std::vector<CameraState> cameras, std::optional<Plan> plan)
    : cameras_(std::move(cameras)), plan_(plan) {}

void Scheduler::add_frame(const FrameInfo& frame) {
    CameraState& camera = cameras_.at(frame.camera);
    if (camera.newest_ms.has_value()) {
        skipped_++;
    }
    camera.newest_ms = frame.captured_ms;
}

std::optional<Decision> Scheduler::next(double now_ms) {
    const std::optional<int> chosen = plan_.has_value()
                                          ? choose_camera_with_urgency(cameras_, now_ms, *plan_)
                                          : choose_camera(cameras_, now_ms);
    if (!chosen.has_value()) {
        return std::nullopt;
    }
    Decision decision{now_ms, cameras_, *chosen};
    cameras_[*chosen].newest_ms.reset();  // so it can't be processed twice
    return decision;
}

void Scheduler::finished(int camera, double now_ms) { cameras_.at(camera).last_result_ms = now_ms; }

void Scheduler::set_motion(const std::vector<double>& motion) {
    for (std::size_t i = 0; i < cameras_.size(); i++) {
        cameras_[i].situation.motion = motion.at(i);
    }
}

bool Scheduler::has_waiting() const {
    return std::any_of(cameras_.begin(), cameras_.end(),
                       [](const CameraState& camera) { return camera.newest_ms.has_value(); });
}

}  // namespace mfs
