#include "mfs/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "mfs/motion.hpp"

namespace mfs {

namespace {

using Clock = std::chrono::steady_clock;  // never jumps, unlike the time of day

// Delivers frames at the times when they were recorded.
class RecordedFeed : public FrameFeed {
public:
    explicit RecordedFeed(const std::vector<std::vector<double>>& frames_ms)
        : frames_ms_(frames_ms), delivered_(frames_ms.size()) {}

    void start(Clock::time_point start) override { start_ = start; }

    std::optional<double> next(int camera) override {
        // Only this camera's thread uses its count, so that needs no lock.
        const std::vector<double>& times = frames_ms_[camera];
        if (delivered_[camera] == times.size()) {
            return std::nullopt;
        }
        const double captured_ms = times[delivered_[camera]++];
        const auto due = start_ + std::chrono::duration_cast<Clock::duration>(
                                      std::chrono::duration<double, std::milli>(captured_ms));
        std::unique_lock<std::mutex> lock(mutex_);
        // Waiting gives up the lock. Returns true if the run was stopped.
        if (stop_.wait_until(lock, due, [this] { return stopping_; })) {
            return std::nullopt;
        }
        return captured_ms;
    }

    void stop() override {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        stop_.notify_all();
    }

private:
    const std::vector<std::vector<double>>& frames_ms_;
    std::vector<std::size_t> delivered_;
    Clock::time_point start_;
    std::mutex mutex_;  // protects stopping_
    std::condition_variable stop_;
    bool stopping_ = false;
};

class LiveRun {
public:
    LiveRun(FrameFeed& feed, std::vector<CameraState> cameras, std::optional<Plan> plan)
        : feed_(feed),
          camera_count_(static_cast<int>(cameras.size())),
          scheduler_(std::move(cameras), plan),
          running_cameras_(camera_count_),
          moved_shares_(camera_count_, 1.0) {}

    LiveRun(const LiveRun&) = delete;
    LiveRun& operator=(const LiveRun&) = delete;

    // Also runs when the detector throws, so no thread is left behind.
    ~LiveRun() {
        feed_.stop();
        for (std::thread& thread : threads_) {
            thread.join();
        }
    }

    LiveReport run(const Detector& detector) {
        feed_.start(start_);
        for (int camera = 0; camera < camera_count_; camera++) {
            threads_.emplace_back([this, camera] { deliver_frames(camera); });
        }

        std::unique_lock<std::mutex> lock(mutex_);
        double free_since_ms = 0;
        while (true) {
            work_.wait(lock, [this] { return scheduler_.has_waiting() || running_cameras_ == 0; });
            const double started_ms = now_ms();
            std::optional<Decision> decision = scheduler_.next(started_ms);
            if (!decision.has_value()) {
                break;  // the cameras are done and nothing is waiting
            }
            LiveResult result;
            result.frame = {decision->chosen, *decision->cameras[decision->chosen].newest_ms};
            result.started_ms = started_ms;
            result.handover_ms = started_ms - std::max(free_since_ms, waiting_since_ms_);
            report_.decisions.push_back(std::move(*decision));
            const std::vector<FrameInfo> new_frames = std::exchange(new_frames_, {});

            // Cameras must be able to deliver frames while the detector is busy.
            lock.unlock();
            const std::vector<double> moved = detector(result.frame, new_frames);
            lock.lock();
            use_motion(new_frames, moved);

            result.finished_ms = free_since_ms = now_ms();
            scheduler_.finished(result.frame.camera, result.finished_ms);
            report_.results.push_back(result);
        }
        report_.skipped = scheduler_.skipped();
        return std::move(report_);
    }

private:
    double now_ms() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    }

    void use_motion(const std::vector<FrameInfo>& new_frames, const std::vector<double>& moved) {
        if (moved.empty()) {
            return;
        }
        if (moved.size() != new_frames.size()) {
            throw std::invalid_argument("every new frame needs its motion");
        }
        for (std::size_t i = 0; i < moved.size(); i++) {
            moved_shares_[new_frames[i].camera] = moved[i];
        }
        scheduler_.set_motion(motion_urgency(moved_shares_));
    }

    void deliver_frames(int camera) {
        std::string failure;
        try {
            while (const std::optional<double> captured_ms = feed_.next(camera)) {
                deliver({camera, *captured_ms});
            }
        } catch (const std::exception& error) {
            // One broken camera must not stop the others.
            failure = "camera " + std::to_string(camera) + ": " + error.what();
        }
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!failure.empty()) {
            report_.failures.push_back(failure);
        }
        running_cameras_--;
        work_.notify_one();
    }

    void deliver(const FrameInfo& frame) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const double arrived_ms = now_ms();
        if (!scheduler_.has_waiting()) {
            waiting_since_ms_ = arrived_ms;
        }
        scheduler_.add_frame(frame);
        report_.produced++;
        report_.delivery_ms.push_back(arrived_ms - frame.captured_ms);
        new_frames_.push_back(frame);
        work_.notify_one();
    }

    FrameFeed& feed_;
    const int camera_count_;
    const Clock::time_point start_ = Clock::now();

    std::mutex mutex_;              // protects everything below
    std::condition_variable work_;  // a frame arrived, or a camera is done
    Scheduler scheduler_;
    LiveReport report_;
    int running_cameras_;
    std::vector<FrameInfo> new_frames_;
    std::vector<double> moved_shares_;  // by camera; 1 until known, so it isn't still
    double waiting_since_ms_ = 0;

    std::vector<std::thread> threads_;
};

}  // namespace

LiveReport run_live(FrameFeed& feed, std::vector<CameraState> cameras, std::optional<Plan> plan,
                    const Detector& detector) {
    LiveRun live(feed, std::move(cameras), plan);
    return live.run(detector);
}

LiveReport run_live(const std::vector<std::vector<double>>& frames_ms,
                    std::vector<CameraState> cameras, std::optional<Plan> plan,
                    const Detector& detector) {
    if (frames_ms.size() != cameras.size()) {
        throw std::invalid_argument("every camera needs its frame times and its state");
    }
    RecordedFeed feed(frames_ms);
    return run_live(feed, std::move(cameras), plan, detector);
}

}  // namespace mfs
