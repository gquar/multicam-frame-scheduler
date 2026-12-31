#pragma once

#include <chrono>
#include <functional>
#include <vector>

#include "mfs/net.hpp"
#include "mfs/runtime.hpp"

namespace mfs {

// Frames from cameras that are connected over TCP. Each camera sends one byte with its
// number, waits for one byte that means "start", and then sends its pictures.
class TcpFeed : public FrameFeed {
public:
    // Gets each picture on its camera's own thread, before the scheduler hears of it.
    // Anything it throws counts as a failure of that camera.
    using Handler = std::function<void(PictureMessage&&)>;

    // Waits until every camera is connected. A camera that then sends nothing for
    // silence_limit counts as failed.
    TcpFeed(Listener& listener, int cameras, Handler handler,
            std::chrono::milliseconds connect_limit = std::chrono::seconds(10),
            std::chrono::milliseconds silence_limit = std::chrono::seconds(2));

    void start(std::chrono::steady_clock::time_point) override;
    std::optional<double> next(int camera) override;
    void stop() override;

private:
    std::vector<Socket> connections_;  // by camera
    Handler handler_;
};

}  // namespace mfs
